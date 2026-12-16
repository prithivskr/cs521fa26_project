"""Target layer: loader data layout, interface and output-ABI checks, isolation, opt-in SDK runs.

The SDK tests need `cslc`/`cs_python` on PATH (inside `nix develop`) and
AGENTIC_SUMMA_JSON naming the extracted 2x2 `summa-baseline.json`
(Summa.baseline_json); it rewrites every FMA node into separate multiply and
add nodes so the kernel implements the job's split-rounding recurrence.
"""
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from agentic import oracle, runner, target
from agentic.proof import digest

WORK = Path(__file__).resolve().parents[1] / ".work"
SHAPE = (2, 3, 2)      # The SDK fixture's shape.
LAYOUT_SHAPE = (3, 4, 2)  # mt != kt != nt, so swapped dimensions cannot cancel out.


def split_fma(value):
    if isinstance(value, list):
        return [split_fma(v) for v in value]
    if not isinstance(value, dict):
        return value
    value = {k: split_fma(v) for k, v in value.items()}
    if value.get("$node") == "MultiplyAccumulateOperator":
        product = {"$node": "Expression", "value": {
            "$node": "BinaryOperator", "left": value["b"], "op": "*", "right": value["c"]}}
        return {"$node": "BinaryOperator", "left": value["a"], "op": "+", "right": product}
    return value


class LoaderLayout(unittest.TestCase):
    """PE (x, y) must hold column-major block (y, x) of A, B and C (verif/Summa.v)."""

    def setUp(self):
        mt, kt, nt = LAYOUT_SHAPE
        P = runner.GRID
        self.a = np.arange(P * mt * P * kt, dtype=np.uint32).reshape(P * mt, P * kt)
        self.b = np.arange(P * kt * P * nt, dtype=np.uint32).reshape(P * kt, P * nt) + 1000

    def tile(self, packed, size, x, y):
        index = y * runner.GRID + x  # memcpy ROW_MAJOR: PE order (y, x)
        return packed[index * size:(index + 1) * size]

    def test_a_and_b_tiles(self):
        mt, kt, nt = LAYOUT_SHAPE
        a, b = runner.pack_a(self.a, mt, kt), runner.pack_b(self.b, kt, nt)
        for y in range(runner.GRID):
            for x in range(runner.GRID):
                block_a = self.a[y * mt:(y + 1) * mt, x * kt:(x + 1) * kt]
                block_b = self.b[y * kt:(y + 1) * kt, x * nt:(x + 1) * nt]
                np.testing.assert_array_equal(self.tile(a, mt * kt, x, y), block_a.ravel(order="F"))
                np.testing.assert_array_equal(self.tile(b, kt * nt, x, y), block_b.ravel(order="F"))

    def test_c_readback(self):
        mt, _, nt = LAYOUT_SHAPE
        P = runner.GRID
        c = np.arange(P * mt * P * nt, dtype=np.uint32).reshape(P * mt, P * nt)
        words = np.concatenate([c[y * mt:(y + 1) * mt, x * nt:(x + 1) * nt].ravel(order="F")
                                for y in range(P) for x in range(P)])
        np.testing.assert_array_equal(runner.unpack_c(words, mt, nt), c)

    def test_bits_survive_packing(self):
        mt, kt, _ = LAYOUT_SHAPE
        special = np.array([0x7F800001, 0x80000000, 0x00000001, 0xFF800000, 0xFFC00001], dtype=np.uint32)
        a = np.resize(special, self.a.shape).astype(np.uint32)
        packed = runner.pack_a(a, mt, kt).view(np.float32).view(np.uint32)
        self.assertEqual(sorted(packed.tolist()), sorted(a.ravel().tolist()))

    def test_timestamps_per_pe(self):
        P = runner.GRID
        starts = [(1 << 48) - 1, 0x0001_0000_FFFF, 5, 0x1234_5678_9ABC]
        lengths = [10, 0x10001, 0, 77]
        def words(values):
            raw = np.array([[(v >> s) & 0xFFFF for s in (0, 16, 32)] for v in values], dtype=np.uint32)
            return runner.u16_words(raw.ravel() | np.uint32(0xABCD0000), 3)  # high halves are junk
        start = runner.timestamp48(words(starts))
        stop = runner.timestamp48(words([(s + n) % (1 << 48) for s, n in zip(starts, lengths)]))
        self.assertEqual(start.ravel().tolist(), starts)
        self.assertEqual(runner.elapsed48(start, stop).ravel().tolist(), lengths)
        self.assertEqual(start.shape, (P, P))


LAYOUT = """
layout {
    @set_rectangle(2, 2);
    @set_tile_code(pe_x, pe_y, "code_0_0.csl", .{ .memcpy_params = memcpy.get_params(pe_x), });
    @export_name("a", [*]f32, true);
    @export_name("b", [*]f32, true);
    @export_name("c", [*]f32, true);
    @export_name("__benchmark_start", [*]u16, true);
    @export_name("__benchmark_stop", [*]u16, true);
    @export_name("k", fn()void);
}"""
DECLARATIONS = ("var a: [12]f32;\nvar b: [8]f32;\nvar c: [6]f32;\n"
                "var __benchmark_start: [3]u16;\nvar __benchmark_stop: [3]u16;\n")
STOP_TASK = """task task_slot_4() void {
    c[0] = (c[0] + a[0] * b[0]);
    timestamp.get_timestamp(&__benchmark_stop);
    timestamp.disable_tsc();
    sys_mod.unblock_cmd_stream();
}
"""
CODE = DECLARATIONS + STOP_TASK + "\nfn k() void {\n    @activate(task_4_id);\n}\n"


class Interface(unittest.TestCase):
    def sources(self, layout=LAYOUT, code=CODE):
        return {"layout.csl": layout, "code_0_0.csl": code}

    def test_accepts_fixed_interface(self):
        self.assertEqual(target.validate_csl(self.sources(), "k", LAYOUT_SHAPE), (2, 2))

    def test_rejects_wrong_rectangle_size_export_or_collision(self):
        cases = [
            (LAYOUT.replace("(2, 2)", "(2, 1)"), CODE, "k"),
            (LAYOUT, CODE.replace("[6]f32", "[4]f32"), "k"),
            (LAYOUT, CODE.replace("var b: [8]f32;\n", ""), "k"),
            (LAYOUT, CODE.replace("var __benchmark_stop: [3]u16;\n", ""), "k"),
            (LAYOUT.replace('@export_name("c", [*]f32, true);', ""), CODE, "k"),
            (LAYOUT.replace('("a", [*]f32, true)', '("a", [*]f32, false)'), CODE, "k"),
            (LAYOUT.replace('@export_name("k", fn()void);', '@export_name("k", fn()void);\n'
                            '    @export_name("c", [*]f32, true);'), CODE, "k"),
            (LAYOUT, CODE, "other"),
            (LAYOUT.replace('"k", fn', '"c", fn'), CODE, "c"),
            (LAYOUT.replace("code_0_0.csl", "code_9_9.csl"), CODE, "k"),
        ]
        for layout, code, kernel in cases:
            with self.subTest(layout=layout[-120:], code=code[:60], kernel=kernel):
                with self.assertRaises(ValueError):
                    target.validate_csl(self.sources(layout, code), kernel, LAYOUT_SHAPE)

    def test_output_abi_inserted_before_stop_mark(self):
        adapted, record = target.adapt_output_abi(self.sources(), LAYOUT_SHAPE)
        self.assertEqual(adapted["layout.csl"], LAYOUT)
        code = adapted["code_0_0.csl"]
        self.assertEqual(code.replace(target.OUTPUT_ABI_TEMPLATE.format(
            indent="    ", version=target.OUTPUT_ABI_VERSION, cells=6, prefix=target.OUTPUT_ABI_PREFIX), ""), CODE)
        self.assertLess(code.index("@range(u16, 6)"), code.index(target.STOP_MARK))
        self.assertLess(code.index("c[0] = (c[0]"), code.index("@range(u16, 6)"))
        self.assertEqual(record["tiles"], ["code_0_0.csl"])
        self.assertEqual(record["version"], target.OUTPUT_ABI_VERSION)

    def test_output_abi_accepts_exit_task_and_recycled_slot(self):
        exit_task = DECLARATIONS + """task exit_task() void {
        timestamp.get_timestamp(&__benchmark_stop);
    timestamp.disable_tsc();

    // On completion, unblock command stream
    sys_mod.unblock_cmd_stream();
}
"""
        adapted, record = target.adapt_output_abi(self.sources(code=exit_task), LAYOUT_SHAPE)
        self.assertIn("@range(u16, 6)", adapted["code_0_0.csl"])
        self.assertLess(adapted["code_0_0.csl"].index("@range(u16, 6)"),
                        adapted["code_0_0.csl"].index(target.STOP_MARK))
        self.assertEqual(record["tiles"], ["code_0_0.csl"])

        recycled = DECLARATIONS + """task task_slot_0() void {
    if (__task_state_0 == 0) {
        @fmovs(out_dsd, a_dsd, .{ .async = true, .ut_id = @get_ut_id(2), .activate = task_1_id });
    }
    else if (__task_state_0 == 1) {
        c[0] = (c[0] + a[0] * b[0]);
        timestamp.get_timestamp(&__benchmark_stop);
        timestamp.disable_tsc();
        sys_mod.unblock_cmd_stream();
    }
}
"""
        adapted_r, _ = target.adapt_output_abi(self.sources(code=recycled), LAYOUT_SHAPE)
        self.assertLess(adapted_r["code_0_0.csl"].index("c[0] = (c[0]"),
                        adapted_r["code_0_0.csl"].index("@range(u16, 6)"))
        self.assertLess(adapted_r["code_0_0.csl"].index("@range(u16, 6)"),
                        adapted_r["code_0_0.csl"].index(target.STOP_MARK))

    def test_output_abi_fails_closed(self):
        two_marks = CODE.replace("    timestamp.disable_tsc();", "    timestamp.get_timestamp(&__benchmark_stop);\n"
                                 "    timestamp.disable_tsc();")
        post_unblock = CODE.replace("    sys_mod.unblock_cmd_stream();",
                                    "    sys_mod.unblock_cmd_stream();\n    c[0] = 0.0;")
        nested_after_async = DECLARATIONS + """task task_slot_4() void {
    @fmovs(c_dsd, x_dsd, .{ .async = true, .ut_id = @get_ut_id(2) });
    if (flag == 1) {
        timestamp.get_timestamp(&__benchmark_stop);
        timestamp.disable_tsc();
        sys_mod.unblock_cmd_stream();
    }
}
"""
        cases = {
            "no stop mark": CODE.replace("    " + target.STOP_MARK + "\n", ""),
            "two stop marks": two_marks,
            "no unblock": CODE.replace("    sys_mod.unblock_cmd_stream();\n", ""),
            "early unblock": CODE.replace("    c[0] = (c[0] + a[0] * b[0]);",
                                          "    sys_mod.unblock_cmd_stream();"),
            "statement after unblock": post_unblock,
            "async in stop task": CODE.replace(
                "    c[0] = (c[0] + a[0] * b[0]);",
                "    @fmovs(c_dsd, x_dsd, .{ .async = true, .ut_id = @get_ut_id(2) });"),
            "nested after async": nested_after_async,
            "not in task": CODE.replace("task task_slot_4() void {", "comptime {"),
            "reserved prefix": CODE + "var __target_abi_i: u16 = 0;\n",
        }
        for label, code in cases.items():
            with self.subTest(label):
                with self.assertRaises(ValueError):
                    target.adapt_output_abi(self.sources(code=code), LAYOUT_SHAPE)
        with self.assertRaises(ValueError):
            target.adapt_output_abi(self.sources(), (256, 1, 256))


def _expr(value):
    return {"$node": "Expression", "value": value}


def _const(value, dtype="i32"):
    return _expr({"$node": "ConstantLiteral", "value": value, "dtype": {"$node": "$scalar", "name": dtype}})


def _ident(name):
    return {"$node": "Identifier", "name": name, "version": 0}


def _tident(name, dtype="i32"):
    return {"$node": "TypedIdentifier", "dtype": {"$node": "$scalar", "name": dtype}, "identifier": _ident(name)}


def _subgrid(x0, x1, y0, y1):
    def rng(lo, hi):
        return {"$node": "RangeExpression", "start": _const(lo),
                "stop": None if hi is None else _const(hi), "step": None}
    return {"$node": "SubgridExpression", "x_range": rng(x0, x1), "y_range": rng(y0, y1)}


def _minimal_kernel(phase):
    def field(name, size):
        return {"$node": "FieldDeclaration", "field_name": _ident(name), "is_extern": True,
                "dtype": {"$node": "ArrayType", "base_type": {"$node": "$scalar", "name": "f32"},
                          "shape": [_const(size)]}}
    place = {"$node": "PlaceBlock", "variables": [_tident("x"), _tident("y")],
             "subgrid": _subgrid(0, 2, 0, 2),
             "statements": [field("a", 6), field("b", 6), field("c", 4)]}
    return {"$node": "Kernel", "name": "k", "parameters": [], "arguments": [], "body": [place, phase]}


class LowerDiagnostics(unittest.TestCase):
    def setUp(self):
        WORK.mkdir(exist_ok=True)
        self.directory = Path(tempfile.mkdtemp(prefix="test-target-lower.", dir=WORK))

    def tearDown(self):
        shutil.rmtree(self.directory, ignore_errors=True)

    def test_lower_error_surfaces_exception_over_trailing_stats(self):
        outcome = {"returncode": 1, "reason": None, "timeout": 300.0}
        # Repro buffered stdout flushing Stats after stderr's ValueError traceback.
        (self.directory / "lower.log").write_text(
            '  File "/home/user/secret/spada/syntax/csl/statements.py", line 231, in emit_assignment\n'
            '    indices = [idx.eval() for idx in statement.destination.indices]\n'
            'ValueError: Cannot evaluate non-constant binary operator.\n'
            'Splitting 12 grids\n'
            'Stats P0,0: 732 bytes/PE, 5 local tasks across 5 local task IDs, 0 data tasks across 0 colors, 4 colors\n')
        # Fallback path without lower_error.json
        msg_fallback = target._lower_error(self.directory, outcome)
        self.assertIn("ValueError: Cannot evaluate non-constant binary operator.", msg_fallback)
        self.assertIn(target.LOWER_GUIDANCE_INDEX, msg_fallback)
        self.assertNotIn("Stats P0,0", msg_fallback)
        self.assertNotIn("/home/user", msg_fallback)

        # Structured lower_error.json path
        (self.directory / "lower_error.json").write_text(json.dumps({
            "type": "ValueError",
            "message": "Cannot evaluate non-constant binary operator.",
            "frames": ["<module>", "emit_for", "emit_assignment", "eval"],
        }))
        msg_structured = target._lower_error(self.directory, outcome)
        self.assertEqual(msg_structured, msg_fallback)

    def test_lower_error_overlap_and_path_sanitization(self):
        outcome = {"returncode": 1, "reason": None, "timeout": 300.0}
        (self.directory / "lower_error.json").write_text(json.dumps({
            "type": "SyntaxError",
            "message": "Overlapping dataflow subgrids in phase 1: PEs x=(0, 1, 1), y=(0, 1, 1) belong to multiple dataflow blocks.",
            "frames": ["canonicalize_subgrids", "_validate_disjoint_phase_subgrids"],
        }))
        msg = target._lower_error(self.directory, outcome)
        self.assertIn("SyntaxError: Overlapping dataflow subgrids in phase 1", msg)
        self.assertIn(target.LOWER_GUIDANCE_OVERLAP, msg)

        # Unrelated error does not get emit_assignment/overlap guidance and strips host paths.
        (self.directory / "lower_error.json").write_text(json.dumps({
            "type": "ValueError",
            "message": "Failed loading /home/adhi/private/token.txt for input/output/stream",
            "frames": ["lower"],
        }))
        other = target._lower_error(self.directory, outcome)
        self.assertNotIn("/home/adhi", other)
        self.assertIn("<path>", other)
        self.assertIn("input/output/stream", other)
        self.assertNotIn(target.LOWER_GUIDANCE_INDEX, other)
        self.assertNotIn(target.LOWER_GUIDANCE_OVERLAP, other)

    def test_real_lowering_dynamic_destination_index_inside_for(self):
        loop = {
            "$node": "ForStatement",
            "variables": [_tident("i")],
            "range_expression": [{"$node": "RangeExpression", "start": _const(0), "stop": _const(2), "step": _const(1)}],
            "body": [{
                "$node": "AssignmentStatement",
                "destination": {
                    "$node": "ArraySlice",
                    "array": _ident("c"),
                    "indices": [_expr({"$node": "BinaryOperator", "left": _expr(_ident("i")), "op": "+", "right": _const(0)})],
                },
                "source": _expr({"$node": "ArraySlice", "array": _ident("a"), "indices": [_const(0)]}),
            }],
        }
        phase = {
            "$node": "Phase", "place": [], "dataflow": [],
            "compute": [{"$node": "ComputeBlock", "variables": [_tident("x"), _tident("y")],
                         "subgrid": _subgrid(0, 2, 0, 2), "statements": [loop]}],
        }
        build_dir = self.directory / "dyn_idx"
        with self.assertRaises(target.TargetError) as ctx:
            target.build(_minimal_kernel(phase), build_dir, SHAPE)
        self.assertEqual(ctx.exception.stage, "lower")
        self.assertIn("ValueError: Cannot evaluate non-constant binary operator.", ctx.exception.message)
        self.assertIn(target.LOWER_GUIDANCE_INDEX, ctx.exception.message)
        self.assertNotIn("Stats P0,0", ctx.exception.message)
        self.assertNotIn(str(self.directory), ctx.exception.message)
        err = json.loads((build_dir / "lower_error.json").read_text())
        self.assertEqual(err["type"], "ValueError")
        self.assertIn("emit_assignment", err["frames"])
        self.assertTrue(all("/" not in f for f in err["frames"]))

    def test_real_lowering_overlapping_dataflow_subgrids(self):
        def df(name):
            return {
                "$node": "DataflowBlock", "variables": [_tident("x"), _tident("y")],
                "subgrid": _subgrid(0, 2, 0, 2),
                "statements": [{
                    "$node": "StreamDeclaration",
                    "stream_name": _ident(name),
                    "dtype": {"$node": "StreamType", "element_type": {"$node": "$scalar", "name": "f32"},
                              "buffer_size": _const(6)},
                    "stream": {"$node": "RelativeStreamDeclaration", "dx": _const(1), "dy": _const(0),
                               "routing": {"$node": "RoutingDeclaration", "hops": "auto", "channel": "auto"}},
                }],
            }
        phase = {"$node": "Phase", "place": [], "dataflow": [df("s1"), df("s2")], "compute": []}
        build_dir = self.directory / "overlap"
        with self.assertRaises(target.TargetError) as ctx:
            target.build(_minimal_kernel(phase), build_dir, SHAPE)
        self.assertEqual(ctx.exception.stage, "lower")
        self.assertIn("SyntaxError: Overlapping dataflow subgrids", ctx.exception.message)
        self.assertIn(target.LOWER_GUIDANCE_OVERLAP, ctx.exception.message)
        self.assertNotIn(str(self.directory), ctx.exception.message)


class Isolation(unittest.TestCase):
    def setUp(self):
        WORK.mkdir(exist_ok=True)
        self.directory = Path(tempfile.mkdtemp(prefix="test-target.", dir=WORK))

    def tearDown(self):
        shutil.rmtree(self.directory, ignore_errors=True)

    def test_environment_drops_credentials(self):
        saved = os.environ.get("OPENAI_API_KEY")
        os.environ["OPENAI_API_KEY"] = "sk-test-secret"
        try:
            env = target._environment(self.directory, {"WSE_ARCH": "wse3"})
        finally:
            if saved is None:
                del os.environ["OPENAI_API_KEY"]
            else:
                os.environ["OPENAI_API_KEY"] = saved
        self.assertNotIn("sk-test-secret", env.values())
        self.assertTrue(set(env) <= set(target.ENVIRONMENT_ALLOWLIST) | {"TMPDIR", "PYTHONDONTWRITEBYTECODE", "WSE_ARCH"})

    def test_no_descendant_survives(self):
        """SIGTERM-ignoring leaders and grandchildren die on timeout and after parent exit."""
        for label, script, timeout in (
                ("leader", "trap '' TERM; sleep 30; touch {m}", 0.5),
                ("timeout", "(trap '' TERM; sleep 3; touch {m}) & sleep 30", 0.5),
                ("exit", "(trap '' TERM; sleep 3; touch {m}) & exit 0", 20)):
            with self.subTest(label):
                marker = self.directory / f"survived-{label}"
                start = time.monotonic()
                outcome = target._run(["sh", "-c", script.format(m=marker)], cwd=self.directory,
                                      env=target._environment(self.directory), timeout=timeout,
                                      log=self.directory / "log", grace=0.3)
                self.assertEqual(outcome["reason"], "timeout" if label != "exit" else None)
                self.assertLess(time.monotonic() - start, 5)
                time.sleep(3.5 if label != "leader" else 0.1)
                self.assertFalse(marker.exists(), "a process outlived _run")

    def test_output_limit_stops_run(self):
        outcome = target._run(["sh", "-c", "yes > big; sleep 30"], cwd=self.directory,
                              env=target._environment(self.directory), timeout=20,
                              log=self.directory / "log", watch=self.directory, max_bytes=1 << 20)
        self.assertEqual(outcome["reason"], "log_limit")

    def test_trace_modes_and_limits(self):
        self.assertIsNone(target._trace_modes(False))
        self.assertEqual(target._trace_modes(True), "inst_trace")
        self.assertEqual(target._trace_modes("inst_trace,landing,router"), "inst_trace,landing,router")
        for bad in ("", "inst_trace,inst_trace", "inst_trace;rm", "verbose"):
            with self.assertRaises(target.TargetError):
                target._trace_modes(bad)
        self.assertEqual(target._positive("timeout", None, 9.0), 9.0)
        for bad in (0, -1, True, float("nan"), float("inf"), "5"):
            with self.assertRaises(target.TargetError):
                target._positive("timeout", bad, 9.0)
        self.assertEqual(target._positive_int("max_log_bytes", None, 9), 9)
        for bad in (0, -1, True, 0.5, 1.0, "5"):
            with self.assertRaises(target.TargetError):
                target._positive_int("max_log_bytes", bad, 9)

    def _fake_build(self, layout: str = LAYOUT) -> Path:
        build_dir = self.directory / "fake_build"
        (build_dir / "out" / "bin").mkdir(parents=True)
        elf = build_dir / "out" / "bin" / "tile_0_0.elf"
        elf.write_bytes(b"ELF")
        (build_dir / "layout.csl").write_text(layout)
        manifest = {
            "version": 1, "status": "built", "kernel": "k", "shape": list(SHAPE),
            "ir_sha256": "0" * 64, "lowered_csl": {}, "adapted_csl": {}, "output_abi": {},
            "csl": {}, "csl_modified": False, "lowering": target.LOWERING, "cslc": target.CSLC_ARGV,
            "sdk": {}, "seconds": {},
            "elf": {"out/bin/tile_0_0.elf": target._file_sha256(elf)},
        }
        target._write_json(build_dir / "build.json", manifest)
        return build_dir

    def test_compile_csl_fails_cleanly_without_cslc(self):
        build_dir = self._fake_build()
        saved_path = os.environ.get("PATH", "")
        os.environ["PATH"] = ""
        try:
            with self.assertRaises(target.TargetError) as ctx:
                target.compile_csl(build_dir)
        finally:
            os.environ["PATH"] = saved_path
        self.assertEqual(ctx.exception.stage, "compile")
        manifest = json.loads((build_dir / "build.json").read_text())
        self.assertEqual(manifest["status"], "failed")
        self.assertNotIn("elf", manifest)

    def test_simulate_rejects_bad_exit_stop_cause_and_timing(self):
        extra_layout = LAYOUT.replace(
            '@export_name("k", fn()void);',
            '@export_name("__marks", [*]u16, true);\n    @export_name("k", fn()void);')
        build_dir = self._fake_build(extra_layout)
        # Reject invalid extra_u16 entries before launching.
        for bad in ({"c": 1}, {"k": 1}, {"missing": 1}, {"__marks": 0}, {"__marks": True}):
            with self.assertRaises(target.TargetError):
                target.simulate(build_dir, SHAPE, extra_u16=bad)

        fake_bin = self.directory / "bin"
        fake_bin.mkdir()
        fake_cs = fake_bin / "cs_python"
        fake_cs.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            "import numpy as np\n"
            "cfg = json.loads(open(sys.argv[-1]).read())\n"
            "rd = cfg['run_dir']\n"
            "mode = os.environ['FAKE_MODE']\n"
            "np.save(os.path.join(rd, 'C_bits.npy'), np.load(os.path.join(rd, 'expected_bits.npy')))\n"
            "cycles = 0 if mode == 'zero_cycles' else 100\n"
            "cause = 'Error' if mode == 'bad_stop' else 'Stopped due to idleness'\n"
            "open(os.path.join(rd, 'sim_stats.json'), 'w').write(json.dumps({'cycle_count': cycles, 'sim_stop_cause': cause}))\n"
            "pe = [10, 10, 10] if mode == 'short_pe' else [10, 10, 10, 10]\n"
            "open(os.path.join(rd, 'runner.json'), 'w').write(json.dumps({\n"
            "  'status': 'ok', 'stage': 'done', 'launches': 1,\n"
            "  'pe_start': [1, 1, 1, 1], 'pe_stop': [11, 11, 11, 11], 'pe_cycles': pe, 'extra': {'__marks': [[0]]*4}}))\n"
            "sys.exit(2 if mode == 'bad_exit' else 0)\n")
        fake_cs.chmod(0o755)

        saved_path = os.environ.get("PATH", "")
        saved_allow = target.ENVIRONMENT_ALLOWLIST
        os.environ["PATH"] = f"{fake_bin}:{saved_path}"
        target.ENVIRONMENT_ALLOWLIST = (*saved_allow, "FAKE_MODE")
        try:
            for mode, want_status in (("bad_exit", "host_exit"), ("bad_stop", "unclean_stop"),
                                      ("zero_cycles", "missing_timing"), ("short_pe", "missing_timing"),
                                      ("ok", "ok")):
                os.environ["FAKE_MODE"] = mode
                with self.subTest(mode=mode):
                    res = target.simulate(build_dir, SHAPE, extra_u16={"__marks": 1})
                    self.assertEqual(res["status"], want_status)
                    self.assertEqual(res["ok"], mode == "ok")
                    if mode == "ok":
                        self.assertTrue(Path(res["run_dir"]).name.endswith("-extra"))
                        self.assertEqual(res["extra_u16"], {"__marks": 1})
        finally:
            os.environ["PATH"] = saved_path
            os.environ.pop("FAKE_MODE", None)
            target.ENVIRONMENT_ALLOWLIST = saved_allow


SDK = bool(shutil.which("cslc") and shutil.which("cs_python") and os.environ.get("AGENTIC_SUMMA_JSON"))


@unittest.skipUnless(SDK, "needs the SDK on PATH and AGENTIC_SUMMA_JSON")
class Simulator(unittest.TestCase):
    """One build of split-rounding 2x2 SUMMA; every final case must match the oracle exactly."""

    @classmethod
    def setUpClass(cls):
        WORK.mkdir(exist_ok=True)
        cls.directory = Path(tempfile.mkdtemp(prefix="test-target-sdk.", dir=WORK))
        cls.ir = split_fma(json.loads(Path(os.environ["AGENTIC_SUMMA_JSON"]).read_text()))
        cls.device = cls.directory / "device"
        target.build(cls.ir, cls.device, SHAPE)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.directory, ignore_errors=True)

    def test_manifest_links_proof_digest_and_adapter(self):
        manifest = json.loads((self.device / "build.json").read_text())
        self.assertEqual(manifest["ir_sha256"], digest(self.ir))
        self.assertEqual(manifest["output_abi"]["version"], target.OUTPUT_ABI_VERSION)
        self.assertEqual(sorted(manifest["output_abi"]["tiles"]),
                         sorted(name for name in manifest["csl"] if name != "layout.csl"))
        self.assertFalse(manifest["csl_modified"])
        for name, raw in manifest["lowered_csl"].items():
            self.assertEqual(target._file_sha256(self.device / "lowered" / name), raw)

    def test_final_cases_exact(self):
        for case in oracle.FINAL_CASES:
            with self.subTest(case=case):
                result = target.simulate(self.device, SHAPE, case=case)
                self.assertTrue(result["ok"], (result["status"], result.get("compare"), result["errors"]))
                self.assertGreater(result["cycles"], 0)
                self.assertEqual(len(result["pe_cycles"]), 4)
                run_dir = Path(result["run_dir"])
                for name in ("sim_stats.json", "sim.log", "C_bits.npy", "result.json", "compare.json"):
                    self.assertTrue((run_dir / name).exists(), name)

    def test_negative_nan_inputs_present(self):
        """The special case feeds negative qNaN and signaling NaNs, and device outputs canonical 0x7fc00000."""
        a, b = oracle.inputs(SHAPE, "special")
        bits = np.concatenate([a.view(np.uint32).ravel(), b.view(np.uint32).ravel()])
        self.assertTrue(((bits & 0xFFC00000) == 0xFFC00000).any())
        self.assertTrue((((bits & 0x7FFFFFFF) > 0x7F800000) & ((bits & 0x00400000) == 0)).any())
        res = target.simulate(self.device, SHAPE, case="special")
        self.assertTrue(res["ok"], (res["status"], res.get("compare"), res["errors"]))
        c_bits = np.load(Path(res["run_dir"]) / "C_bits.npy")
        want_bits = np.load(Path(res["run_dir"]) / "expected_bits.npy")
        nans = (want_bits & 0x7FFFFFFF) > 0x7F800000
        self.assertTrue(nans.any())
        self.assertTrue((c_bits[nans] == oracle.NAN_BITS).all(), [hex(int(x)) for x in c_bits[nans]])
        self.assertTrue((c_bits[~nans] == want_bits[~nans]).all())

    def test_extra_u16_and_csl_modified_workflow(self):
        """Diagnostic copy adding an exported [*]u16 array recompiles with csl_modified=True and reads it back."""
        copy = self.directory / "extra_copy"
        shutil.copytree(self.device, copy, ignore=shutil.ignore_patterns("runs"))
        layout = (copy / "layout.csl").read_text()
        layout = layout.replace('\n    // Kernel\n', '\n    @export_name("__diag", [*]u16, true);\n\n    // Kernel\n')
        (copy / "layout.csl").write_text(layout)
        for path in sorted(copy.glob("code_*.csl")):
            code = path.read_text()
            code = code.replace("var __benchmark_stop: [3]u16;",
                                "var __benchmark_stop: [3]u16;\nvar __diag = [2]u16{ 0x1234, 0x5678 };\n"
                                "var ____diag_ptr: [*]u16 = &__diag;")
            code = code.replace('@export_symbol(____benchmark_stop_ptr, "__benchmark_stop");',
                                '@export_symbol(____benchmark_stop_ptr, "__benchmark_stop");\n'
                                '    @export_symbol(____diag_ptr, "__diag");')
            path.write_text(code)
        target.compile_csl(copy)
        manifest = json.loads((copy / "build.json").read_text())
        self.assertTrue(manifest["csl_modified"])
        res = target.simulate(copy, SHAPE, case="fast", extra_u16={"__diag": 2})
        self.assertTrue(res["ok"], (res["status"], res["errors"]))
        self.assertTrue(res["build"]["csl_modified"])
        self.assertEqual(res["extra"]["__diag"], [[0x1234, 0x5678]] * 4)
        self.assertTrue(Path(res["run_dir"]).name.endswith("-extra"))

    def test_tampered_elf_is_refused(self):
        copy = self.directory / "tampered"
        shutil.copytree(self.device, copy, ignore=shutil.ignore_patterns("runs"))
        elf = next((copy / "out" / "bin").glob("*.elf"))
        elf.write_bytes(elf.read_bytes() + b"\0")
        with self.assertRaises(target.TargetError):
            target.simulate(copy, SHAPE)


if __name__ == "__main__":
    unittest.main()
