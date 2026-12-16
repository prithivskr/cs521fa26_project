"""Target layer: generic loader, ABI/CSL interface checks, isolation, opt-in SDK runs.

The SDK tests need `cslc`/`cs_python` on PATH (inside `nix develop`) and
AGENTIC_SUMMA_JSON naming the extracted 2x2 `summa-baseline.json`
(Summa.baseline_json).
"""
import json
import os
import shutil
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from agentic import runner, target
from agentic.job import FieldSpec, GridABI
from agentic.jobs.matmul import matmul_abi
from agentic.proof import digest

WORK = Path(__file__).resolve().parents[1] / ".work"
SHAPE = (2, 3, 2)         # The SDK fixture's shape.
LAYOUT_SHAPE = (3, 4, 2)  # mt != kt != nt, so swapped dimensions cannot cancel out.
ABI = matmul_abi(SHAPE)
LAYOUT_ABI = matmul_abi(LAYOUT_SHAPE)


def _fake_sdk_modules(runtime_cls):
    """Build a fake cerebras.sdk.runtime.sdkruntimepybind package tree for sys.modules."""
    cerebras = types.ModuleType("cerebras")
    sdk = types.ModuleType("cerebras.sdk")
    rt = types.ModuleType("cerebras.sdk.runtime")
    pybind = types.ModuleType("cerebras.sdk.runtime.sdkruntimepybind")

    class MemcpyDataType:
        MEMCPY_16BIT = "MEMCPY_16BIT"
        MEMCPY_32BIT = "MEMCPY_32BIT"

    class MemcpyOrder:
        ROW_MAJOR = "ROW_MAJOR"

    pybind.SdkRuntime = runtime_cls
    pybind.MemcpyDataType = MemcpyDataType
    pybind.MemcpyOrder = MemcpyOrder
    cerebras.sdk = sdk
    sdk.runtime = rt
    rt.sdkruntimepybind = pybind
    return {
        "cerebras": cerebras,
        "cerebras.sdk": sdk,
        "cerebras.sdk.runtime": rt,
        "cerebras.sdk.runtime.sdkruntimepybind": pybind,
    }


class LoaderLayout(unittest.TestCase):
    """Generic WxH host loader: u16/timestamp unpacking and config-driven runner.main."""

    def test_timestamps_per_pe_2x2(self):
        starts = [(1 << 48) - 1, 0x0001_0000_FFFF, 5, 0x1234_5678_9ABC]
        lengths = [10, 0x10001, 0, 77]

        def words(values):
            raw = np.array([[(v >> s) & 0xFFFF for s in (0, 16, 32)] for v in values], dtype=np.uint32)
            return runner.u16_words(raw.ravel() | np.uint32(0xABCD0000), 2, 2, 3)

        start = runner.timestamp48(words(starts))
        stop = runner.timestamp48(words([(s + n) % (1 << 48) for s, n in zip(starts, lengths)]))
        self.assertEqual(start.shape, (2, 2))
        self.assertEqual(start.ravel().tolist(), starts)
        self.assertEqual(runner.elapsed48(start, stop).ravel().tolist(), lengths)

    def test_u16_words_and_timestamps_nonsquare_2x1(self):
        starts = [(1 << 48) - 3, 0x0002_1234_5678]
        lengths = [12, 0x20005]

        def words(values):
            raw = np.array([[(v >> s) & 0xFFFF for s in (0, 16, 32)] for v in values], dtype=np.uint32)
            return runner.u16_words(raw.ravel() | np.uint32(0xBEEF0000), 2, 1, 3)

        w_start = words(starts)
        self.assertEqual(w_start.shape, (1, 2, 3))
        start = runner.timestamp48(w_start)
        stop = runner.timestamp48(words([(s + n) % (1 << 48) for s, n in zip(starts, lengths)]))
        self.assertEqual(start.shape, (1, 2))
        self.assertEqual(start.ravel().tolist(), starts)
        self.assertEqual(runner.elapsed48(start, stop).ravel().tolist(), lengths)

        # Extra u16 readback shape must preserve (height, width, count) on non-square grids.
        raw_extra = np.array([0xFFFF0011, 0xAAAA0022, 0x55550033, 0x11110044], dtype=np.uint32)
        unpacked = runner.u16_words(raw_extra, 2, 1, 2)
        self.assertEqual(unpacked.shape, (1, 2, 2))
        self.assertEqual(unpacked.tolist(), [[[0x0011, 0x0022], [0x0033, 0x0044]]])

    def test_runner_main_generic_uploads_downloads_and_dedup_get_id(self):
        WORK.mkdir(exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix="test-runner-main.", dir=WORK))
        prev_cwd = os.getcwd()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        self.addCleanup(os.chdir, prev_cwd)

        run_dir = tmp / "run"
        run_dir.mkdir()
        u_bits = np.array([[[0x3F800000, 0x7F800001, 0x80000000, 0x40000000],
                            [0x40400000, 0xFFC00001, 0x00000001, 0x40800000]]], dtype=np.uint32)
        v_in = np.zeros((1, 2, 3), dtype=np.uint32)  # zero_init / inout symbol in both uploads & downloads
        np.save(run_dir / "in_u.npy", u_bits)
        np.save(run_dir / "in_v.npy", v_in)

        v_out = np.arange(10, 16, dtype=np.uint32).reshape(1, 2, 3)
        w_out = np.arange(100, 104, dtype=np.uint32).reshape(1, 2, 2)
        starts = [(1 << 48) - 2, 1000]
        stops = [8, 1250]
        marks = [[0x1234, 0x5678], [0x9ABC, 0xDEF0]]

        def pack_ts(vals):
            return np.array(
                [[((v >> s) & 0xFFFF) | 0xCAFE0000 for s in (0, 16, 32)] for v in vals],
                dtype=np.uint32,
            ).ravel()

        recorded = {"init": None, "get_id": [], "lifecycle": [], "h2d": [], "d2h": []}

        class FakeSdkRuntime:
            def __init__(self, out, simfab_numthreads=1):
                recorded["init"] = (out, simfab_numthreads)
                self._ids = {}

            def get_id(self, name):
                recorded["get_id"].append(name)
                sym_id = len(self._ids) + 1
                self._ids[name] = sym_id
                return sym_id

            def load(self):
                recorded["lifecycle"].append("load")

            def run(self):
                recorded["lifecycle"].append("run")

            def launch(self, kernel, nonblock=False):
                recorded["lifecycle"].append(("launch", kernel, nonblock))

            def stop(self):
                recorded["lifecycle"].append("stop")

            def memcpy_h2d(self, sym_id, data, x, y, w, h, count, *, streaming, data_type, order, nonblock):
                recorded["h2d"].append((sym_id, data.view(np.uint32).copy(), (x, y, w, h, count), data_type, order))

            def memcpy_d2h(self, raw, sym_id, x, y, w, h, count, *, streaming, data_type, order, nonblock):
                recorded["d2h"].append((sym_id, (x, y, w, h, count), data_type, order))
                by_id = {v: k for k, v in self._ids.items()}
                name = by_id[sym_id]
                if name == "v":
                    raw[:] = v_out.ravel()
                elif name == "w":
                    raw[:] = w_out.ravel()
                elif name == "__benchmark_start":
                    raw[:] = pack_ts(starts)
                elif name == "__benchmark_stop":
                    raw[:] = pack_ts(stops)
                elif name == "__marks":
                    raw[:] = np.array(marks, dtype=np.uint32).ravel() | np.uint32(0xDEAD0000)
                else:
                    raise AssertionError(f"unexpected download {name}")

        cfg_path = run_dir / "config.json"
        cfg_path.write_text(json.dumps({
            "out": str(tmp / "out"),
            "run_dir": str(run_dir),
            "kernel": "k",
            "grid": [2, 1],
            "uploads": [
                {"symbol": "u", "file": "in_u.npy", "words": 4},
                {"symbol": "v", "file": "in_v.npy", "words": 3},
            ],
            "downloads": [
                {"symbol": "v", "file": "out_v.npy", "words": 3},
                {"symbol": "w", "file": "out_w.npy", "words": 2},
            ],
            "extra_u16": {"__marks": 2},
            "simfab_numthreads": 5,
        }))

        with mock.patch.dict(sys.modules, _fake_sdk_modules(FakeSdkRuntime)):
            rc = runner.main(["runner.py", str(cfg_path)])

        self.assertEqual(rc, 0)
        self.assertEqual(recorded["init"], (str(tmp / "out"), 5))
        # Deduplicated get_id: "v" appears in both uploads and downloads but is queried once.
        self.assertEqual(
            recorded["get_id"],
            ["u", "v", "w", "__benchmark_start", "__benchmark_stop", "__marks"],
        )
        self.assertEqual(recorded["lifecycle"], ["load", "run", ("launch", "k", False), "stop"])
        self.assertEqual(len(recorded["h2d"]), 2)
        np.testing.assert_array_equal(recorded["h2d"][0][1], u_bits.ravel())
        self.assertEqual(recorded["h2d"][0][2], (0, 0, 2, 1, 4))
        np.testing.assert_array_equal(recorded["h2d"][1][1], v_in.ravel())
        self.assertEqual(recorded["h2d"][1][2], (0, 0, 2, 1, 3))

        saved_v = np.load(run_dir / "out_v.npy")
        saved_w = np.load(run_dir / "out_w.npy")
        self.assertEqual(saved_v.dtype, np.uint32)
        self.assertEqual(saved_v.shape, (1, 2, 3))
        np.testing.assert_array_equal(saved_v, v_out)
        self.assertEqual(saved_w.dtype, np.uint32)
        self.assertEqual(saved_w.shape, (1, 2, 2))
        np.testing.assert_array_equal(saved_w, w_out)

        res = json.loads((run_dir / "runner.json").read_text())
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["stage"], "done")
        self.assertEqual(res["grid"], [2, 1])
        self.assertEqual(res["launches"], 1)
        self.assertEqual(res["pe_start"], starts)
        self.assertEqual(res["pe_stop"], stops)
        self.assertEqual(res["pe_cycles"], [10, 250])
        self.assertEqual(res["extra"], {"__marks": marks})

    def test_runner_main_rejects_wrong_upload_shape_or_dtype(self):
        WORK.mkdir(exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix="test-runner-bad.", dir=WORK))
        prev_cwd = os.getcwd()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        self.addCleanup(os.chdir, prev_cwd)

        created = []

        class ShouldNotInit:
            def __init__(self, *args, **kwargs):
                created.append((args, kwargs))

        cases = (
            ("swapped_hw", np.zeros((2, 1, 4), dtype=np.uint32)),  # (W, H, words) instead of (H, W, words)
            ("wrong_dtype", np.zeros((1, 2, 4), dtype=np.float32)),
        )
        for label, arr in cases:
            with self.subTest(label=label):
                run_dir = tmp / label
                run_dir.mkdir()
                np.save(run_dir / "in_u.npy", arr)
                cfg = run_dir / "config.json"
                cfg.write_text(json.dumps({
                    "out": str(tmp / "out"),
                    "run_dir": str(run_dir),
                    "kernel": "k",
                    "grid": [2, 1],
                    "uploads": [{"symbol": "u", "file": "in_u.npy", "words": 4}],
                    "downloads": [{"symbol": "v", "file": "out_v.npy", "words": 4}],
                    "simfab_numthreads": 1,
                }))
                with mock.patch.dict(sys.modules, _fake_sdk_modules(ShouldNotInit)):
                    rc = runner.main(["runner.py", str(cfg)])
                self.assertEqual(rc, 1)
                self.assertEqual(created, [])
                res = json.loads((run_dir / "runner.json").read_text())
                self.assertEqual(res["status"], "error")
                self.assertIn("ValueError", res["error"])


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
        self.assertEqual(target.validate_csl(self.sources(), "k", LAYOUT_ABI), (2, 2))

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
                    target.validate_csl(self.sources(layout, code), kernel, LAYOUT_ABI)
        with self.assertRaises(ValueError):
            target.validate_csl(self.sources(), "k", LAYOUT_SHAPE)

    def test_nonsquare_2x1_abi_validate_csl_and_cslc_argv(self):
        abi = GridABI(
            width=2,
            height=1,
            fields=(
                FieldSpec("u", 4, "f32", "input", False),
                FieldSpec("v", 4, "f32", "output", False),
            ),
        )
        layout = """
layout {
    @set_rectangle(2, 1);
    @set_tile_code(pe_x, pe_y, "code_0_0.csl", .{ .memcpy_params = memcpy.get_params(pe_x), });
    @export_name("u", [*]f32, true);
    @export_name("v", [*]f32, true);
    @export_name("__benchmark_start", [*]u16, true);
    @export_name("__benchmark_stop", [*]u16, true);
    @export_name("k", fn()void);
}"""
        code = (
            "var u: [4]f32;\nvar v: [4]f32;\n"
            "var __benchmark_start: [3]u16;\nvar __benchmark_stop: [3]u16;\n"
        )
        self.assertEqual(target.validate_csl({"layout.csl": layout, "code_0_0.csl": code}, "k", abi), (2, 1))
        with self.assertRaises(ValueError):
            target.validate_csl({"layout.csl": layout.replace("(2, 1)", "(1, 2)"), "code_0_0.csl": code}, "k", abi)
        with self.assertRaises(ValueError):
            target.validate_csl({"layout.csl": layout, "code_0_0.csl": code.replace("[4]f32", "[3]f32", 1)}, "k", abi)

        self.assertEqual(
            target.cslc_argv(abi),
            [
                "cslc", f"--arch={target.ARCH}", "layout.csl",
                "--fabric-dims=9,3", "--fabric-offsets=4,1",
                "--memcpy", "--channels=1", "-o", "out",
            ],
        )
        custom = GridABI(
            width=2, height=1,
            fields=(FieldSpec("u", 4, "f32", "input", False), FieldSpec("v", 4, "f32", "output", False)),
            fabric_dims=(12, 6), fabric_offsets=(2, 1),
        )
        self.assertIn("--fabric-dims=12,6", target.cslc_argv(custom))
        self.assertIn("--fabric-offsets=2,1", target.cslc_argv(custom))

    def test_removed_output_abi_absent(self):
        self.assertFalse(hasattr(target, "adapt_output_abi"))
        self.assertFalse(hasattr(target, "OUTPUT_ABI_VERSION"))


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
            target.build(_minimal_kernel(phase), build_dir, ABI)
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
            target.build(_minimal_kernel(phase), build_dir, ABI)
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

    def _fake_build(self, layout: str = LAYOUT, abi: GridABI = ABI, name: str = "fake_build") -> Path:
        build_dir = self.directory / name
        (build_dir / "out" / "bin").mkdir(parents=True)
        elf = build_dir / "out" / "bin" / "tile_0_0.elf"
        elf.write_bytes(b"ELF")
        (build_dir / "layout.csl").write_text(layout)
        manifest = {
            "version": 2,
            "status": "built",
            "kernel": "k",
            "abi": abi.to_dict(),
            "grid": list(abi.grid),
            "interface": abi.external_sizes,
            "fabric_dims": list(abi.effective_fabric_dims),
            "fabric_offsets": list(abi.fabric_offsets),
            "ir_sha256": "0" * 64,
            "lowered_csl": {},
            "csl": {},
            "lowering": target.LOWERING,
            "cslc": target.cslc_argv(abi),
            "sdk": {},
            "seconds": {},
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

    def test_simulate_rejects_bad_exit_stop_cause_timing_and_outputs(self):
        extra_layout = LAYOUT.replace(
            '@export_name("k", fn()void);',
            '@export_name("__marks", [*]u16, true);\n    @export_name("k", fn()void);')
        build_dir = self._fake_build(extra_layout, ABI)
        # Reject ABI mismatch and invalid extra_u16 entries before launching.
        with self.assertRaises(target.TargetError):
            target.simulate(build_dir, LAYOUT_ABI)
        for bad in ({"c": 1}, {"k": 1}, {"missing": 1}, {"__marks": 0}, {"__marks": True}):
            with self.assertRaises(target.TargetError):
                target.simulate(build_dir, ABI, extra_u16=bad)

        fake_bin = self.directory / "bin"
        fake_bin.mkdir()
        fake_cs = fake_bin / "cs_python"
        fake_cs.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            "import numpy as np\n"
            "cfg = json.loads(open(sys.argv[-1]).read())\n"
            "rd = cfg['run_dir']\n"
            "w, h = cfg['grid']\n"
            "n_pe = w * h\n"
            "mode = os.environ['FAKE_MODE']\n"
            "for entry in cfg['uploads']:\n"
            "    arr = np.load(os.path.join(rd, entry['file']))\n"
            "    assert arr.dtype == np.uint32 and arr.shape == (h, w, entry['words'])\n"
            "if mode != 'missing_output':\n"
            "    for entry in cfg['downloads']:\n"
            "        if mode == 'invalid_output':\n"
            "            bad = np.zeros((h, w, entry['words']), dtype=np.float32)\n"
            "            np.save(os.path.join(rd, entry['file']), bad)\n"
            "        else:\n"
            "            out = np.full((h, w, entry['words']), 0x3F800000, dtype=np.uint32)\n"
            "            np.save(os.path.join(rd, entry['file']), out)\n"
            "cycles = 0 if mode == 'zero_cycles' else 100\n"
            "cause = 'Error' if mode == 'bad_stop' else 'Stopped due to idleness'\n"
            "open(os.path.join(rd, 'sim_stats.json'), 'w').write(json.dumps({'cycle_count': cycles, 'sim_stop_cause': cause}))\n"
            "pe = [10] * (n_pe - 1) if mode == 'short_pe' else [10] * n_pe\n"
            "extra = {k: [[0] * v] * n_pe for k, v in (cfg.get('extra_u16') or {}).items()}\n"
            "open(os.path.join(rd, 'runner.json'), 'w').write(json.dumps({\n"
            "  'status': 'ok', 'stage': 'done', 'grid': [w, h], 'launches': 1,\n"
            "  'pe_start': [1] * n_pe, 'pe_stop': [11] * n_pe, 'pe_cycles': pe, 'extra': extra}))\n"
            "sys.exit(2 if mode == 'bad_exit' else 0)\n")
        fake_cs.chmod(0o755)

        saved_path = os.environ.get("PATH", "")
        saved_allow = target.ENVIRONMENT_ALLOWLIST
        os.environ["PATH"] = f"{fake_bin}:{saved_path}"
        target.ENVIRONMENT_ALLOWLIST = (*saved_allow, "FAKE_MODE")
        try:
            cases = (
                ("bad_exit", "host_exit"),
                ("bad_stop", "unclean_stop"),
                ("zero_cycles", "missing_timing"),
                ("short_pe", "missing_timing"),
                ("missing_output", "missing_output"),
                ("invalid_output", "invalid_output"),
                ("ok", "ok"),
            )
            for mode, want_status in cases:
                os.environ["FAKE_MODE"] = mode
                with self.subTest(mode=mode):
                    res = target.simulate(build_dir, ABI, extra_u16={"__marks": 1})
                    self.assertEqual(res["status"], want_status)
                    self.assertEqual(res["ok"], mode == "ok")
                    self.assertNotIn("compare", res)
                    self.assertEqual(res["pe_coords"], [[0, 0], [1, 0], [0, 1], [1, 1]])
                    self.assertEqual(set(res["inputs_sha256"]), {"a", "b", "c"})
                    self.assertNotIn("adapted_csl", res["build"])
                    self.assertNotIn("output_abi", res["build"])
                    if mode == "ok":
                        self.assertEqual(res["cycles"], 100)
                        self.assertEqual(res["pe_cycles"], [10, 10, 10, 10])
                        self.assertEqual(set(res["outputs_sha256"]), {"c"})
                        self.assertEqual(len(res["output_sha256"]), 64)
                        self.assertTrue(Path(res["run_dir"]).name.endswith("-run-extra"))
                        self.assertEqual(res["extra_u16"], {"__marks": 1})
        finally:
            os.environ["PATH"] = saved_path
            os.environ.pop("FAKE_MODE", None)
            target.ENVIRONMENT_ALLOWLIST = saved_allow

    def test_simulate_nonsquare_2x1_abi_with_fake_runner(self):
        abi = GridABI(
            width=2,
            height=1,
            fields=(
                FieldSpec("u", 4, "f32", "input", False),
                FieldSpec("v", 4, "f32", "output", False),
            ),
        )
        layout = """
layout {
    @set_rectangle(2, 1);
    @set_tile_code(pe_x, pe_y, "code_0_0.csl", .{ .memcpy_params = memcpy.get_params(pe_x), });
    @export_name("u", [*]f32, true);
    @export_name("v", [*]f32, true);
    @export_name("__benchmark_start", [*]u16, true);
    @export_name("__benchmark_stop", [*]u16, true);
    @export_name("k", fn()void);
}"""
        build_dir = self._fake_build(layout, abi, name="fake_2x1")
        fake_bin = self.directory / "bin_2x1"
        fake_bin.mkdir()
        fake_cs = fake_bin / "cs_python"
        fake_cs.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            "import numpy as np\n"
            "cfg = json.loads(open(sys.argv[-1]).read())\n"
            "rd = cfg['run_dir']\n"
            "assert cfg['grid'] == [2, 1]\n"
            "assert [e['symbol'] for e in cfg['uploads']] == ['u']\n"
            "assert [e['symbol'] for e in cfg['downloads']] == ['v']\n"
            "u = np.load(os.path.join(rd, 'in_u.npy'))\n"
            "assert u.dtype == np.uint32 and u.shape == (1, 2, 4)\n"
            "np.save(os.path.join(rd, 'out_v.npy'), (u + np.uint32(1)).astype(np.uint32))\n"
            "open(os.path.join(rd, 'sim_stats.json'), 'w').write(json.dumps(\n"
            "  {'cycle_count': 42, 'sim_stop_cause': 'Stopped due to idleness'}))\n"
            "open(os.path.join(rd, 'runner.json'), 'w').write(json.dumps({\n"
            "  'status': 'ok', 'stage': 'done', 'grid': [2, 1], 'launches': 1,\n"
            "  'pe_start': [5, 7], 'pe_stop': [17, 22], 'pe_cycles': [12, 15], 'extra': {}}))\n")
        fake_cs.chmod(0o755)

        saved_path = os.environ.get("PATH", "")
        os.environ["PATH"] = f"{fake_bin}:{saved_path}"
        try:
            res = target.simulate(build_dir, abi)
        finally:
            os.environ["PATH"] = saved_path

        self.assertTrue(res["ok"], res.get("errors"))
        self.assertNotIn("compare", res)
        self.assertEqual(res["grid"], [2, 1])
        self.assertEqual(res["pe_coords"], [[0, 0], [1, 0]])
        self.assertEqual(res["pe_cycles"], [12, 15])
        self.assertEqual(res["cycles"], 42)
        self.assertEqual(set(res["inputs_sha256"]), {"u"})
        self.assertEqual(set(res["outputs_sha256"]), {"v"})
        self.assertEqual(len(res["output_sha256"]), 64)
        self.assertTrue(Path(res["run_dir"]).name.endswith("-run"))


SDK = bool(shutil.which("cslc") and shutil.which("cs_python") and os.environ.get("AGENTIC_SUMMA_JSON"))


@unittest.skipUnless(SDK, "needs the SDK on PATH and AGENTIC_SUMMA_JSON")
class Simulator(unittest.TestCase):
    """One build of 2x2 SUMMA exercising the generic ABI build/simulate pipeline."""

    @classmethod
    def setUpClass(cls):
        WORK.mkdir(exist_ok=True)
        cls.directory = Path(tempfile.mkdtemp(prefix="test-target-sdk.", dir=WORK))
        cls.ir = json.loads(Path(os.environ["AGENTIC_SUMMA_JSON"]).read_text())
        cls.device = cls.directory / "device"
        target.build(cls.ir, cls.device, ABI)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.directory, ignore_errors=True)

    def test_manifest_links_proof_digest_and_abi(self):
        manifest = json.loads((self.device / "build.json").read_text())
        self.assertEqual(manifest["version"], 2)
        self.assertEqual(manifest["ir_sha256"], digest(self.ir))
        self.assertEqual(manifest["abi"], ABI.to_dict())
        self.assertEqual(manifest["grid"], [2, 2])
        self.assertEqual(manifest["cslc"], target.cslc_argv(ABI))
        self.assertEqual(manifest["csl"], manifest["lowered_csl"])
        for name, raw in manifest["lowered_csl"].items():
            self.assertEqual(target._file_sha256(self.device / "lowered" / name), raw)

    def test_simulate_records_timing_and_output_digests(self):
        result = target.simulate(self.device, ABI)
        self.assertTrue(result["ok"], (result["status"], result["errors"]))
        self.assertNotIn("compare", result)
        self.assertGreater(result["cycles"], 0)
        self.assertEqual(result["pe_coords"], [[0, 0], [1, 0], [0, 1], [1, 1]])
        self.assertEqual(len(result["pe_cycles"]), 4)
        self.assertEqual(set(result["inputs_sha256"]), {"a", "b", "c"})
        self.assertEqual(set(result["outputs_sha256"]), {"c"})
        self.assertEqual(len(result["output_sha256"]), 64)
        run_dir = Path(result["run_dir"])
        for name in ("sim_stats.json", "sim.log", "in_a.npy", "in_b.npy", "in_c.npy", "out_c.npy", "result.json"):
            self.assertTrue((run_dir / name).exists(), name)

    def test_extra_u16_recompile_workflow(self):
        """Diagnostic copy adding an exported [*]u16 array recompiles and reads it back."""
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
        self.assertNotEqual(manifest["csl"], manifest["lowered_csl"])
        res = target.simulate(copy, ABI, extra_u16={"__diag": 2})
        self.assertTrue(res["ok"], (res["status"], res["errors"]))
        self.assertEqual(res["extra"]["__diag"], [[0x1234, 0x5678]] * 4)
        self.assertTrue(Path(res["run_dir"]).name.endswith("-run-extra"))

    def test_tampered_elf_is_refused(self):
        copy = self.directory / "tampered"
        shutil.copytree(self.device, copy, ignore=shutil.ignore_patterns("runs"))
        elf = next((copy / "out" / "bin").glob("*.elf"))
        elf.write_bytes(elf.read_bytes() + b"\0")
        with self.assertRaises(target.TargetError):
            target.simulate(copy, ABI)


if __name__ == "__main__":
    unittest.main()
