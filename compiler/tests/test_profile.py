"""Profiler: ELF resources, sim.log parsing, CSL instrumentation, region scoping, diagnose protocol.

Trace lines, CSL and mark timestamps below are verbatim excerpts from SDK 2.10.1
WSE-3 simulator runs of the 2x2 SpaDA SUMMA baseline. ELF files are synthesized
with the layout cslc emits (fabric note, rectangle-encoded p_paddr); the paddr
0xd0000100001 decodes to the PE that `cs_readelf -r` reported for it.

The opt-in SDK test needs `cslc`/`cs_python` on PATH (inside `nix develop`) and
AGENTIC_SUMMA_JSON naming an extracted 2x2 `summa-baseline.json`.
"""
import json
import os
import shutil
import struct
import tempfile
import unittest
from pathlib import Path

from agentic import profile
from agentic.jobs.matmul import matmul_abi
from agentic.profile_csl import CslError, TAG_CAL_A, TAG_CAL_B, instrument, lowering_stats, read_program
from agentic.profile_elf import PcMap, decode_rectangle, memory_summary, read_elf, user_symbols
from agentic.profile_trace import idle_runs, op_class, read_trace

WORK = Path(__file__).resolve().parents[1] / ".work"
TEST_ABI = matmul_abi((2, 3, 2))

# ---------------------------------------------------------------------------
# Fixtures

CODE = """
param memcpy_params;
const sys_mod = @import_module("<memcpy/memcpy>", memcpy_params);

// Colors
const arow_0_1_color_out: color = @get_color(0);
const arow_1_0_color_in: color = @get_color(2);

// Benchmarking counters
const timestamp = @import_module("<time>");
// Place block
var a: [6]f32;
var c: [4]f32;
var abuf: [6]f32;
var __benchmark_start: [3]u16;
var __benchmark_stop: [3]u16;
var __a_ptr: [*]f32 = &a;
var __c_ptr: [*]f32 = &c;
var ____benchmark_start_ptr: [*]u16 = &__benchmark_start;
var ____benchmark_stop_ptr: [*]u16 = &__benchmark_stop;

// DSDs
const arow_0_1_out_dsd = @get_dsd(fabout_dsd, .{ .extent = 6, .fabric_color = arow_0_1_color_out, .output_queue = @get_output_queue(2) });
const a_dsd = @get_dsd(mem1d_dsd, .{ .tensor_access = |__index|{6} -> a[__index] });
const arow_1_0_in_dsd = @get_dsd(fabin_dsd, .{ .extent = 6, .fabric_color = arow_1_0_color_in, .input_queue = @get_input_queue(2) });
const abuf_dsd = @get_dsd(mem1d_dsd, .{ .tensor_access = |__index|{6} -> abuf[__index] });

const task_0_id = @get_local_task_id(8);
const task_1_id = @get_local_task_id(9);
const task_2_id = @get_local_task_id(10);
task task_slot_0() void {
    @fmovs(arow_0_1_out_dsd, a_dsd, .{ .async = true, .ut_id = @get_ut_id(2), .activate = task_1_id });
}
task task_slot_1() void {
    c[0] = (c[0] + a[0] * a[1]);
    @fmovs(abuf_dsd, arow_1_0_in_dsd, .{ .async = true, .ut_id = @get_ut_id(2), .activate = task_2_id });
}
task task_slot_2() void {
    c[0] = (c[0] + abuf[0] * abuf[1]);
    timestamp.get_timestamp(&__benchmark_stop);
    timestamp.disable_tsc();
    sys_mod.unblock_cmd_stream();
}

fn summa_baseline() void {
    timestamp.enable_tsc();
    timestamp.get_timestamp(&__benchmark_start);
    @activate(task_0_id);
}

comptime {
    @export_symbol(__a_ptr, "a");
    @export_symbol(__c_ptr, "c");
    @export_symbol(____benchmark_start_ptr, "__benchmark_start");
    @export_symbol(____benchmark_stop_ptr, "__benchmark_stop");
    @bind_local_task(task_slot_0, task_0_id);
    @bind_local_task(task_slot_1, task_1_id);
    @bind_local_task(task_slot_2, task_2_id);

    @export_symbol(summa_baseline, "summa_baseline");
}
"""

LAYOUT = """// Memcpy parameters completed by Rocq SpaDA adapter.
const memcpy = @import_module("<memcpy/get_params>", .{
  .width = 2,
  .height = 1
});
layout {
    // Rectangle and code setup
    @set_rectangle(2, 1);
    for (@range(i16, 0, 1, 1)) |pe_x| {
        for (@range(i16, 0, 1, 1)) |pe_y| {
            @set_tile_code(pe_x, pe_y, "code_0_0.csl", .{ .memcpy_params = memcpy.get_params(pe_x), });
        }
    }

    for (@range(i16, 1, 2, 1)) |pe_x| {
        for (@range(i16, 0, 1, 1)) |pe_y| {
            @set_tile_code(pe_x, pe_y, "code_1_0.csl", .{ .memcpy_params = memcpy.get_params(pe_x), });
        }
    }

    // Extern fields
    @export_name("a", [*]f32, true);

    // Kernel
    @export_name("summa_baseline", fn()void);
}"""

LOWER_LOG = ("Splitting 11 grids\n"
             "Stats P0,0: 124 bytes/PE, 5 local tasks across 5 local task IDs, 0 data tasks across 0 colors, 4 colors\n")

# Verbatim sim.log lines (inst_trace,landing,router replay), physical PE P4.1 = kernel (0,0).
TRACE = """@0 GITREV=8faf87a26e4ea7ca1816636218fe53dd94e4b34a, GITCLEAN=1
@1 P4.1: Id: 13, Msg: [EX OP] IDLE
@1148 P4.1: Id: 13, Instr: 357, Seq: 0, Pipe: 3, Msg: [IS OP] | 0x039a: T29     !CF0?        JMP              Dest:IP                              Src1:imm(0211)                     Imm:0211
@3916 P4.1: Id: 13, Instr: 1782, Seq: 0, Pipe: 3, Msg: [IS OP] v 0x0040: T08.UT2              FMOV32.NF.T      Dest:[DDS2]                          Src1:[S1DS2]
@3917 P4.1: Id: 13, Msg: [EX OP] IDLE
@3918 P4.1: Id: 13, Msg: [EX OP] IDLE
@3919 P4.1: Id: 13, Instr: 1782, Seq: 0, Pipe: 6, Msg: [EX OP] v 0x0040: T08.UT2              FMOV32.NF.T      Dest:3e801907                                  Src1:3e801907                                                      [     ] U0
@3919 P4.1: Id: 13, Instr: 1782, Seq: 1, Pipe: 6, Msg: [EX OP] v 0x0040: T08.UT2              FMOV32.NF.T      Dest:bf7d4dde                                  Src1:bf7d4dde                                                      [     ] U1
@3919 P4.1: Id: 13, Instr: 1782, Seq: 2, Pipe: 6, Msg: [EX OP] v 0x0040: T08.UT2              FMOV32.NF.T      Dest:3f4b5f9b                                  Src1:3f4b5f9b                                                      [     ] U2
@3923 P4.1 (hwtile) landing C0 from link R, ctrl=0, idx=3E80, data=1907 (+1.41c(-09)), half=0, ident=00000D0000000001, lf=0
@3925 P5.1 (hwtile) landing C0 from link W, ctrl=0, idx=3E80, data=1907 (+1.41c(-09)), half=0, ident=00000D0000000001, lf=0
@3940 P4.1: Id: 13, Instr: 1792, Seq: 0, Pipe: 6, Msg: [EX OP] | 0x0050: T10                  FMULS            Dest:bcf15e9f               Src0:bf7d4dde      Src1:3cf3f03d                                                      [  x  ] U0
@4611 P4.2 (hwtile) router: C21 : input switch: 0=/    R/ -> 1=/    R/ (advance) ctrl=1, idx=095F, data=9249 (-1.924(-11)), half=0, ident=0000161500000002
@1316 P4.1 (hwtile) switch self stall cmd=SW_CMD_TEARDOWN lk=E C23: ctrl=1, idx=09DF, data=9249 (-1.924(-11)), half=0, ident=00000C170000000D
"""

# Tagged marks of kernel PE (0,0) in the instrumented SUMMA build, relative to __benchmark_start.
SUMMA_TAGS = {1: ("summa_baseline", "calibration_a"), 2: ("summa_baseline", "calibration_b"),
              3: ("summa_baseline", "end"), 4: ("", "stop"),
              **{16 + 2 * i: (f"task_slot_{i}", "start") for i in range(5)},
              **{17 + 2 * i: (f"task_slot_{i}", "end") for i in range(5)}}
SUMMA_MARKS = [(1, 21), (2, 59), (3, 99), (16, 144), (17, 187), (18, 229), (19, 272), (20, 320),
               (21, 424), (22, 472), (23, 517), (24, 559), (25, 660), (4, 699)]


def elf_bytes(fabric=(9, 4), paddrs=(0xd0000100001,), sections=(), symbols=()):
    """Little ELF64 with a Cerebras fabric note, one PT_LOAD per paddr, sections and symbols.

    sections: (name, flags, addr, size, type); symbols: (name, type, section name, value, size).
    """
    note = struct.pack("<III", 9, 8, 1) + b"Cerebras\0\0\0\0" + struct.pack("<II", *fabric)
    names = [""] + [s[0] for s in sections] + [".symtab", ".strtab", ".shstrtab"]
    shstr = b"".join(n.encode() + b"\0" for n in names)
    strtab = b"\0" + b"".join(s[0].encode() + b"\0" for s in symbols)
    sec_index = {s[0]: i + 1 for i, s in enumerate(sections)}
    symtab = bytes(24)
    off = 1
    for name, typ, sec, value, size in symbols:
        symtab += struct.pack("<IBBHQQ", off, typ, 0, sec_index[sec], value, size)
        off += len(name) + 1
    phnum = 1 + len(paddrs)
    data_off = 64 + 56 * phnum
    blobs = [note, symtab, strtab, shstr]
    offsets = []
    pos = data_off
    for b in blobs:
        offsets.append(pos)
        pos += len(b)
    shoff = pos
    ph = struct.pack("<IIQQQQQQ", 4, 4, offsets[0], 0, 0, len(note), len(note), 1)
    for p in paddrs:
        ph += struct.pack("<IIQQQQQQ", 1, 5, offsets[0], 0, p, 4, 4, 64)
    sh = bytes(64)
    for name, flags, addr, size, typ in sections:
        sh += struct.pack("<IIQQQQIIQQ", shstr.index(name.encode() + b"\0"), typ, flags, addr, offsets[0], size,
                          0, 0, 4, 0)
    n = len(sections)
    sh += struct.pack("<IIQQQQIIQQ", shstr.index(b".symtab\0"), 2, 0, 0, offsets[1], len(symtab), n + 2, 1, 8, 24)
    sh += struct.pack("<IIQQQQIIQQ", shstr.index(b".strtab\0"), 3, 0, 0, offsets[2], len(strtab), 0, 0, 1, 0)
    sh += struct.pack("<IIQQQQIIQQ", shstr.index(b".shstrtab\0"), 3, 0, 0, offsets[3], len(shstr), 0, 0, 1, 0)
    header = (b"\x7fELF" + bytes([2, 1, 1]) + bytes(9)
              + struct.pack("<HHIQQQIHHHHHH", 2, 248, 1, 0, 64, shoff, 2, 64, 56, phnum, 64, n + 4, n + 3))
    return header + ph + b"".join(blobs) + sh


SECTIONS = ((".data.lo", 3, 0x0, 0x78, 1), (".text", 6, 0x78, 0xD4C, 1), (".data", 3, 0xDC4, 0x32, 1),
            (".bss", 3, 0xDF8, 0x180, 8), (".task_table", 6, 0xF80, 0x400, 1), (".fabric_routes", 6, 0xF800, 0x30, 1))
SYMBOLS = (("task_slot_0", 0x12, ".text", 120, 12), ("task_slot_1", 0x12, ".text", 132, 12),
           ("task_slot_2", 0x12, ".text", 144, 208), ("sys_mod.sys_mod.f_rpc", 0x12, ".text", 1100, 144),
           ("c", 0x01, ".bss", 3624, 16), ("$$csl_base_address$$3$$a", 0x11, ".bss", 3576, 24),
           ("sys_mod.sys_mod.memcpyH2D_c", 0x01, ".bss", 3708, 2))


def mirror(code: str) -> str:
    """The x = 1 PE's code: the same tasks with the two streams' roles (and colors) swapped."""
    for a, b in (("arow_0_1", "@A@"), ("arow_1_0", "arow_0_1"), ("@A@", "arow_1_0"),
                 ("get_color(0)", "@C@"), ("get_color(2)", "get_color(0)"), ("@C@", "get_color(2)")):
        code = code.replace(a, b)
    return code


def make_build(root: Path, abi=TEST_ABI) -> Path:
    d = root / "build"
    (d / "out" / "bin").mkdir(parents=True)
    (d / "layout.csl").write_text(LAYOUT)
    (d / "code_0_0.csl").write_text(CODE)
    (d / "code_1_0.csl").write_text(mirror(CODE))
    (d / "lower.log").write_text(LOWER_LOG)
    (d / "build.json").write_text(json.dumps({
        "kernel": "summa_baseline",
        "fabric_offsets": list(abi.fabric_offsets),
        "abi": abi.to_dict(),
        "status": "built",
    }))
    # x = 4 at y = 1 and x = 5 at y = 1 on a 9-wide fabric: origins 13 and 14.
    for i, origin in enumerate((13, 14)):
        (d / "out" / "bin" / f"out_{i}_0.elf").write_bytes(
            elf_bytes(paddrs=(origin << 40 | 1 << 20 | 1,), sections=SECTIONS, symbols=SYMBOLS))
    return d


def ident(name):
    return {"$node": "Identifier", "name": name, "version": 0}


def lit(v):
    return {"$node": "Expression", "value": {"$node": "ConstantLiteral", "value": v, "dtype": {"$node": "$scalar", "name": "i32"}}}


def grid(x0, x1, y0, y1):
    return {"$node": "SubgridExpression",
            "x_range": {"$node": "RangeExpression", "start": lit(x0), "stop": None if x1 is None else lit(x1), "step": None},
            "y_range": {"$node": "RangeExpression", "start": lit(y0), "stop": None if y1 is None else lit(y1), "step": None}}


IR = {"$node": "Kernel", "name": "summa_baseline", "parameters": [], "arguments": [], "body": [
    {"$node": "PlaceBlock", "variables": [], "subgrid": grid(0, 2, 0, 1), "statements": [
        {"$node": "FieldDeclaration", "field_name": ident("a"), "is_extern": True}]},
    {"$node": "Phase", "metaprogramming_blocks": [],
     "dataflow": [{"$node": "DataflowBlock", "variables": [], "subgrid": grid(0, 2, 0, 1), "statements": [
         {"$node": "StreamDeclaration", "stream_name": ident("arow_0_1"), "stream": {"$node": "RelativeStreamDeclaration"}},
         {"$node": "StreamDeclaration", "stream_name": ident("arow_1_0"), "stream": {"$node": "RelativeStreamDeclaration"}}]}],
     "compute": [{"$node": "ComputeBlock", "variables": [{"$node": "TypedIdentifier", "identifier": ident("x")}],
                  "subgrid": grid(1, None, 0, None), "statements": [
         {"$node": "ReceiveStatement", "local_array": ident("abuf"), "stream_name": ident("arow_0_1")},
         {"$node": "AssignmentStatement", "destination": ident("c"), "source": ident("abuf")}]}]}]}


# ---------------------------------------------------------------------------

class Elf(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)

    def test_rectangle_decoding_matches_cs_readelf(self):
        self.assertEqual(decode_rectangle(0xd0000100001, (9, 4)), (4, 1, 1, 1))
        self.assertEqual(decode_rectangle(0x170000100001, (9, 4)), (5, 2, 1, 1))
        # Outside the fabric or zero-sized: undecodable, never clamped.
        self.assertIsNone(decode_rectangle(0xd0000900001, (9, 4)))
        self.assertIsNone(decode_rectangle(0xd0000000001, (9, 4)))
        self.assertIsNone(decode_rectangle(0xd0000100001, None))

    def test_memory_classes_gaps_and_symbols(self):
        path = self.tmp / "pe.elf"
        path.write_bytes(elf_bytes(paddrs=(0xd0000100001, 0xd0000900001), sections=SECTIONS, symbols=SYMBOLS))
        elf = read_elf(path)
        self.assertEqual(elf.fabric, (9, 4))
        self.assertEqual(elf.pes, [(4, 1)])
        self.assertEqual(elf.undecoded_segments, 1)
        m = memory_summary(elf)
        self.assertEqual(m["bytes"], {"bss": 0x180, "code": 0xD4C, "data": 0x78 + 0x32, "task_table": 0x400})
        # .data ends at 0xDF6 / .bss starts at 0xDF8, .bss ends at 0xF78 / .task_table starts at 0xF80
        # (the same 10 bytes as the real SUMMA ELF); .fabric_routes is configuration.
        self.assertEqual(m["gap_bytes"], 10)
        self.assertEqual(m["end_address"], 0x1380)
        self.assertEqual(m["config_bytes"], 0x30)
        syms = user_symbols(elf)
        self.assertEqual([o["name"] for o in syms["objects"]], ["a", "c"])
        self.assertTrue(syms["objects"][0]["dsd_base"])
        self.assertNotIn("sys_mod.sys_mod.f_rpc", [f["name"] for f in syms["functions"]])
        pcs = PcMap(elf)
        # Trace PCs are 16-bit word addresses: 0x0040 lies in task_slot_0 at bytes 120..131.
        self.assertEqual(pcs(0x40), "task_slot_0")
        self.assertEqual(pcs(0x48), "task_slot_2")
        self.assertIsNone(pcs(0x3B))

    def test_rejects_non_elf(self):
        path = self.tmp / "x.elf"
        path.write_bytes(b"not an elf")
        with self.assertRaises(ValueError):
            read_elf(path)


class TraceParsing(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.log = self.tmp / "sim.log"
        self.log.write_text(TRACE)

    def test_genuine_lines_scoped_by_pe(self):
        t = read_trace(self.log, {(4, 1)}, 1 << 20)
        self.assertTrue(t.coverage["complete"])
        self.assertEqual(t.malformed, 0)
        pt = t.pes[(4, 1)]
        self.assertEqual([(i.op, i.task, i.ut, i.pc, i.vector) for i in pt.issues],
                         [("JMP", "T29", None, 0x39A, False), ("FMOV32.NF.T", "T08", 2, 0x40, True)])
        # One issued vector instruction, three executed elements on three SIMD units.
        self.assertEqual([(e.instr, e.seq, e.unit) for e in pt.execs[:3]],
                         [(1782, 0, "U0"), (1782, 1, "U1"), (1782, 2, "U2")])
        self.assertEqual(pt.execs[3].flags, "  x  ")
        self.assertEqual(pt.idle, [1, 3917, 3918])
        self.assertEqual(pt.landings, [(3923, 0, "R", 0, "00000D0000000001")])
        self.assertEqual(pt.stalls, [(1316, 23, "SW_CMD_TEARDOWN", "E")])
        self.assertNotIn((4, 2), t.pes)  # router line of an unrequested PE is skipped

    def test_byte_limit_marks_partial_coverage(self):
        limit = len(TRACE.encode()) // 2
        t = read_trace(self.log, {(4, 1), (5, 1)}, limit)
        self.assertTrue(t.truncated)
        self.assertFalse(t.coverage["complete"])
        self.assertLessEqual(t.bytes_read, limit)
        self.assertEqual(t.pes[(5, 1)].landings, [])

    def test_malformed_record_is_counted_not_guessed(self):
        self.log.write_text("@5 P4.1: Id: 13, Instr: x, Msg: [IS OP] garbage\n")
        t = read_trace(self.log, {(4, 1)}, 1 << 20)
        self.assertEqual(t.malformed, 1)
        self.assertEqual(t.pes[(4, 1)].issues, [])

    def test_op_classes_and_idle_runs(self):
        self.assertEqual([op_class(o) for o in ("FMACS", "FMULS", "FADDS", "FMOV32.NF.T", "LDDWDS", "LD16",
                                                "ST16.T", "JMP", "SLL16.NF", "OQFLUSH")],
                         ["fma", "fmul", "fadd", "fmov", "dsd_setup", "load", "store", "control", "integer", "other"])
        self.assertEqual(idle_runs([9, 3, 4, 5, 7, 20], 4, 10), [(4, 5), (7, 7), (9, 9)])
        self.assertEqual(idle_runs([], 0, 10), [])


class Instrumentation(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.dir = make_build(self.tmp)

    def test_program_parse(self):
        prog = read_program(self.dir)
        self.assertEqual(prog.rectangle, (2, 1))
        self.assertEqual(prog.pe_files, {(0, 0): "code_0_0.csl", (1, 0): "code_1_0.csl"})
        code = prog.files["code_0_0.csl"]
        self.assertEqual(code.colors, {"arow_0_1": {"out": 0}, "arow_1_0": {"in": 2}})
        self.assertEqual(prog.files["code_1_0.csl"].colors, {"arow_1_0": {"out": 2}, "arow_0_1": {"in": 0}})
        self.assertEqual(code.hw_tasks, {8: "task_slot_0", 9: "task_slot_1", 10: "task_slot_2"})
        self.assertEqual(lowering_stats(LOWER_LOG)["code_0_0.csl"]["place_bytes_per_pe"], 124)

    def test_marks_placed_at_task_boundaries(self):
        inst = instrument(read_program(self.dir), "summa_baseline", 16)
        text = inst.files["code_0_0.csl"]
        launch = text[text.index("fn summa_baseline"):]
        self.assertLess(launch.index("get_timestamp(&__benchmark_start)"), launch.index(f"__prof_mark({TAG_CAL_A})"))
        self.assertIn(f"__prof_mark({TAG_CAL_A});\n    __prof_mark({TAG_CAL_B});", launch)
        stop_task = text[text.index("task task_slot_2"):text.index("fn summa_baseline")]
        # The end mark precedes the stop read: the TSC is disabled right after it.
        self.assertLess(stop_task.index("__prof_mark(21)"), stop_task.index("__benchmark_stop"))
        self.assertIn('@export_symbol(____prof_marks_ptr, "__prof_marks");', text)
        self.assertIn('@export_name("__prof_marks", [*]u16, true);', inst.files["layout.csl"])
        self.assertEqual(inst.tags["code_0_0.csl"][16], ("task_slot_0", "start"))

    def test_missing_benchmark_anchor_fails(self):
        (self.dir / "code_0_0.csl").write_text(CODE.replace("timestamp.get_timestamp(&__benchmark_start);\n", ""))
        with self.assertRaises(CslError):
            instrument(read_program(self.dir), "summa_baseline")

    def test_early_return_gets_no_end_mark(self):
        (self.dir / "code_0_0.csl").write_text(CODE.replace(
            "    c[0] = (c[0] + a[0] * a[1]);\n", "    if (c[0] > 1.0) { return; }\n"))
        inst = instrument(read_program(self.dir), "summa_baseline")
        self.assertEqual(inst.no_end_mark, {"code_0_0.csl": ["task_slot_1"]})
        self.assertNotIn(19, inst.tags["code_0_0.csl"])

    def test_exit_task_first_line_stop_order(self):
        code = CODE.replace(
            "task task_slot_2() void {\n"
            "    c[0] = (c[0] + abuf[0] * abuf[1]);\n"
            "    timestamp.get_timestamp(&__benchmark_stop);\n",
            "task exit_task() void {\n"
            "    timestamp.get_timestamp(&__benchmark_stop);\n",
        ).replace("@bind_local_task(task_slot_2, task_2_id);", "@bind_local_task(exit_task, task_2_id);")
        (self.dir / "code_0_0.csl").write_text(code)
        inst = instrument(read_program(self.dir), "summa_baseline", 16)
        text = inst.files["code_0_0.csl"]
        body = text[text.index("task exit_task"):text.index("fn summa_baseline")]
        # start_tag (20) must precede end_tag (21), TAG_STOP (4), and __benchmark_stop.
        self.assertLess(body.index("__prof_mark(20)"), body.index("__prof_mark(21)"))
        self.assertLess(body.index("__prof_mark(21)"), body.index("__prof_mark(4)"))
        self.assertLess(body.index("__prof_mark(4)"), body.index("__benchmark_stop"))
        info = profile._intervals([(1, 10), (2, 40), (3, 70), (20, 100), (21, 130), (4, 160)],
                                  inst.tags["code_0_0.csl"], 200)
        self.assertEqual(info["anomalies"], [])
        self.assertEqual(info["tasks"]["exit_task"]["runs"], 1)

    def test_recycled_stop_task_guards_non_stop_branches(self):
        recycled = CODE.replace(
            "task task_slot_2() void {\n"
            "    c[0] = (c[0] + abuf[0] * abuf[1]);\n"
            "    timestamp.get_timestamp(&__benchmark_stop);\n"
            "    timestamp.disable_tsc();\n"
            "    sys_mod.unblock_cmd_stream();\n"
            "}",
            "var __slot_state: u16 = 0;\n"
            "task task_slot_2() void {\n"
            "    if (__slot_state == 0) {\n"
            "        c[0] = (c[0] + abuf[0] * abuf[1]);\n"
            "    } else if (__slot_state == 1) {\n"
            "        timestamp.get_timestamp(&__benchmark_stop);\n"
            "        timestamp.disable_tsc();\n"
            "        sys_mod.unblock_cmd_stream();\n"
            "    }\n"
            "}",
        )
        (self.dir / "code_0_0.csl").write_text(recycled)
        inst = instrument(read_program(self.dir), "summa_baseline", 16)
        text = inst.files["code_0_0.csl"]
        body = text[text.index("task task_slot_2"):text.index("fn summa_baseline")]
        self.assertLess(body.index("__prof_mark(20)"), body.index("var __prof_stopped: u16 = 0;"))
        self.assertLess(body.index("var __prof_stopped: u16 = 0;"), body.index("if (__slot_state == 0)"))
        self.assertLess(body.index("__prof_mark(21)"), body.index("__prof_stopped = 1;"))
        self.assertLess(body.index("__prof_stopped = 1;"), body.index("__benchmark_stop"))
        self.assertIn("if (__prof_stopped == 0) { __prof_mark(21); }", body)
        # Two calls to task_slot_2: first hits branch 0 (end via guard), second hits branch 1 (end before stop).
        info = profile._intervals([(1, 10), (2, 40), (3, 70),
                                   (20, 100), (21, 150), (20, 200), (21, 240), (4, 270)],
                                  inst.tags["code_0_0.csl"], 300)
        self.assertEqual(info["anomalies"], [])
        self.assertEqual(info["tasks"]["task_slot_2"], {"runs": 2, "raw": 90, "corrected": 30})

    def test_data_task_queue_binding_and_wait_scope(self):
        dtask_code = CODE.replace(
            "    @export_symbol(summa_baseline, \"summa_baseline\");",
            "    @initialize_queue(@get_input_queue(2), .{ .color = arow_1_0_color_in });\n"
            "    @bind_data_task(dtask_slot_0, dtask_0_id);\n"
            "    @export_symbol(summa_baseline, \"summa_baseline\");",
        ).replace(
            "fn summa_baseline()",
            "const dtask_0_id = @get_data_task_id(@get_input_queue(2));\n"
            "task dtask_slot_0(val: f32) void {\n"
            "    abuf[0] = val;\n"
            "}\n\nfn summa_baseline()",
        )
        (self.dir / "code_0_0.csl").write_text(dtask_code)
        prog = read_program(self.dir)
        code = prog.files["code_0_0.csl"]
        self.assertEqual(code.input_queue_colors, {2: 2})
        self.assertEqual(code.data_task_colors, {"dtask_slot_0": 2})
        self.assertEqual(code.hw_tasks[2], "dtask_slot_0")
        self.assertEqual(code.streams_for_task("dtask_slot_0"), {"arow_1_0"})
        self.assertIn("dtask_slot_0", code.tasks_for_stream("arow_1_0"))
        scope = profile._scope("task:dtask_slot_0", IR, prog)
        self.assertEqual(scope.streams, {"arow_1_0"})
        streams = profile._wait_streams(scope, prog)
        self.assertIn("arow_1_0", streams)

    def test_genuine_mark_intervals(self):
        info = profile._intervals(SUMMA_MARKS, SUMMA_TAGS, 728)
        self.assertEqual(info["calibration"], 38)
        self.assertEqual(info["anomalies"], [])
        self.assertEqual(info["tasks"]["task_slot_2"], {"runs": 1, "raw": 104, "corrected": 66})
        # launch end (99) -> task_slot_0 (144), then four inter-task gaps, each minus one mark.
        self.assertEqual(info["gaps_corrected"], (144 - 99) + (229 - 187) + (320 - 272) + (472 - 424)
                         + (559 - 517) - 5 * 38)
        self.assertEqual(info["largest_gap"], {"after": "task_slot_1", "before": "task_slot_2", "corrected": 10})

    def test_mark_anomalies(self):
        info = profile._intervals([(1, 0), (2, 30), (16, 40), (99, 41), (18, 50)], SUMMA_TAGS, 100)
        self.assertIn("unknown tags [99]", info["anomalies"])
        self.assertIn("task_slot_1 started while task_slot_0 was open", info["anomalies"])
        self.assertIn("task_slot_1 has no end mark", info["anomalies"])
        info = profile._intervals([(16, 40)], SUMMA_TAGS, 100)
        self.assertIsNone(info["calibration"])
        # Early-return tasks: the next start closes them without a gap or anomaly.
        info = profile._intervals([(1, 0), (2, 30), (16, 40), (18, 60), (19, 90)], SUMMA_TAGS, 100,
                                  {"task_slot_0"})
        self.assertEqual(info["anomalies"], [])
        self.assertEqual(info["tasks"]["task_slot_0"], {"runs": 1, "raw": 0, "corrected": 0})
        self.assertEqual(info["gaps_corrected"], 10 - 30)


class FastProfile(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.dir = make_build(self.tmp)
        self.result = {"ok": True, "status": "ok", "cycles": 7164, "pe_cycles": [231, 216],
                       "pe_coords": [[0, 0], [1, 0]], "sim_stats": {"sim_stop_cause": "Stopped due to idleness"},
                       "errors": []}

    def test_summary(self):
        p = profile.profile(self.dir, self.result, IR)
        self.assertTrue(p["valid"])
        self.assertEqual(p["pe_cycles"]["spread"], 15)
        self.assertEqual(p["pe_cycles"]["slowest"][0], {"pe": [0, 0], "cycles": 231})
        self.assertEqual(p["memory"]["max_allocated_bytes"], 0x78 + 0xD4C + 0x32 + 0x180 + 0x400)
        self.assertEqual(p["lowering"]["place_bytes_per_pe"], 124)
        self.assertEqual(p["lowering"]["tasks"], 3)
        self.assertEqual(p["lowering"]["csl_files"], 2)
        self.assertEqual(p["notes"], [])
        self.assertTrue((self.dir / p["artifact"]).is_file())
        self.assertNotIn(str(self.tmp), json.dumps(p))

    def test_failed_run_is_not_a_sample(self):
        r = {"ok": False, "status": "stall", "cycles": None, "pe_cycles": [], "pe_coords": [[0, 0], [1, 0]],
             "errors": ["the received length (0 bytes) is not expected (64 bytes)"]}
        p = profile.profile(self.dir, r, IR)
        self.assertFalse(p["valid"])
        self.assertIsNone(p["cycles"])
        self.assertIn("unavailable", p["pe_cycles"])
        self.assertEqual(p["errors"], r["errors"])

    def test_missing_elf_reported(self):
        (self.dir / "out" / "bin" / "out_1_0.elf").unlink()
        p = profile.profile(self.dir, self.result, IR)
        self.assertTrue(any("without a decoded ELF" in n for n in p["notes"]))

    def test_delta(self):
        a = profile.profile(self.dir, self.result, IR)
        b = profile.profile(self.dir, {**self.result, "cycles": 7000, "pe_cycles": [200, 216]}, IR)
        d = profile.delta(b, a)
        self.assertEqual(d["cycles"], -164)
        self.assertEqual(d["pe_cycles.max"], -15)
        self.assertEqual(d["memory.max_allocated_bytes"], 0)
        self.assertIsNone(profile.delta(b, {"cycles": None})["cycles"])


class Regions(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.dir = make_build(self.tmp)

    def test_listing(self):
        ids = {r["id"]: r for r in profile.regions(IR, self.dir)["regions"]}
        for want in ("kernel", "pe:1,0", "stream:arow_1_0", "task:task_slot_2", "body/1"):
            self.assertIn(want, ids)
        # `x_range = 1` with no stop is the single column x = 1.
        self.assertEqual(ids["body/1/compute/0"]["pes"], [[1, 0]])
        self.assertEqual(ids["body/1"]["pes"], [[0, 0], [1, 0]])
        self.assertTrue(profile.regions(IR, None, limit=2)["truncated"])

    def test_scope_attribution(self):
        prog = read_program(self.dir)
        s = profile._scope("body/1/compute/0/statements/0", IR, prog)
        self.assertEqual(s.pes, [(1, 0)])
        self.assertEqual(s.streams, {"arow_0_1"})
        self.assertEqual(s.tasks, {(1, 0): ["task_slot_1"]})
        self.assertEqual(s.attribution, "task")
        # Identifiers shared by several emitted tasks stay at PE level.
        s = profile._scope("body/1/compute/0/statements/1", IR, prog)
        self.assertEqual(s.attribution, "pe")
        for bad in ("pe:5,5", "task:nope", "stream:nope", "body/9", "../x"):
            with self.assertRaises(ValueError):
                profile._scope(bad, IR, prog)

    def test_parse_region(self):
        self.assertEqual(profile.parse_region("time:pe:1,0"), ("time", "pe:1,0"))
        self.assertEqual(profile.parse_region("pe:1,0"), ("exec", "pe:1,0"))
        self.assertEqual(profile.parse_region("kernel"), ("exec", "kernel"))


class DiagnoseProtocol(unittest.TestCase):
    """Launch accounting, private copies and caching with a recording simulator."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.dir = make_build(self.tmp)
        clean = self.dir / "runs" / "000-run"
        clean.mkdir(parents=True)
        (clean / "result.json").write_text(json.dumps({"pe_cycles": [231, 216], "pe_coords": [[0, 0], [1, 0]]}))
        self.calls = []
        self.reserved = 0

    def reserve(self):
        self.reserved += 1

    def simulate(self, directory, abi, *, trace=False, extra_u16=None, max_log_bytes=None):
        self.calls.append((directory, trace, extra_u16))
        self.assertNotEqual(Path(directory).resolve(), self.dir.resolve())
        self.assertEqual(self.reserved, len(self.calls))  # reserved before launching
        run = Path(directory) / "runs" / f"{len(self.calls):03d}-run-trace"
        run.mkdir(parents=True)
        (run / "sim.log").write_text(TRACE)
        return {"ok": True, "status": "ok", "cycles": 7000, "pe_cycles": [231, 216],
                "pe_coords": [[0, 0], [1, 0]], "run_dir": str(run), "errors": []}

    def test_exec_one_launch_then_cached(self):
        out = profile.diagnose(self.dir, "exec:pe:0,0", IR, TEST_ABI, self.reserve, simulate=self.simulate)
        self.assertEqual((out["launches"], self.reserved), (1, 1))
        self.assertEqual(self.calls[0][1], "inst_trace")
        f = out["findings"][0]
        self.assertEqual(f["observed"]["issued_instructions"], 1)
        self.assertEqual(f["observed"]["executed_elements"], 4)
        self.assertEqual(f["observed"]["vector_elements"], 3)
        self.assertEqual(f["observed"]["simd_units"], {"U0": 2, "U1": 1, "U2": 1})
        # Window: first user-code issue (FMOV in task_slot_0, 3916) to the FMULS in task_slot_2 (3940).
        # Cycles with neither an execute nor an IDLE record are unknown, not idle.
        self.assertEqual(f["observed"]["window_cycles"], 3940 - 3916 + 1)
        self.assertEqual(f["observed"]["idle_cycles"], 2)
        self.assertEqual(f["observed"]["busy_cycles"], 2)
        self.assertEqual(f["observed"]["untraced_cycles"], 25 - 4)
        self.assertEqual(f["observed"]["mix_issued"], {"fmov": 1})
        self.assertTrue(out["determinism"]["pe_cycles_equal"])
        self.assertNotIn(str(self.tmp), json.dumps(out))
        again = profile.diagnose(self.dir, "exec:pe:0,0", IR, TEST_ABI, self.reserve, simulate=self.simulate)
        self.assertEqual((again["cached"], again["launches"], self.reserved), (True, 0, 1))

    def test_wait_matches_wavelet_idents(self):
        # Receiver P5.1 (kernel (1,0)): idle until the arow_0_1 wavelet lands at 3925, then task_slot_1.
        receiver = "".join(f"@{c} P5.1: Id: 14, Msg: [EX OP] IDLE\n" for c in range(3921, 3925)) + (
            "@3920 P5.1: Id: 14, Instr: 1700, Seq: 0, Pipe: 6, Msg: [EX OP] | 0x0044: T09"
            "                  MOVRI            Dest:0020                                      Src1:0020"
            "                          Imm:0020                        [     ] U0\n"
            "@3927 P5.1: Id: 14, Instr: 1701, Seq: 0, Pipe: 6, Msg: [EX OP] | 0x0044: T09"
            "                  MOVRI            Dest:0020                                      Src1:0020"
            "                          Imm:0020                        [     ] U0\n")
        simulate = self.simulate

        def with_receiver(directory, abi, **kw):
            result = simulate(directory, abi, **kw)
            with open(Path(result["run_dir"]) / "sim.log", "a") as f:
                f.write(receiver)
            return result
        out = profile.diagnose(self.dir, "wait:stream:arow_0_1", IR, TEST_ABI, self.reserve,
                               simulate=with_receiver)
        self.assertEqual(self.calls[0][1], "inst_trace,landing,router")
        self.assertEqual(len(out["findings"]), 1)
        f = out["findings"][0]
        self.assertEqual(f["region"], "stream:arow_0_1@pe:1,0")
        o = f["observed"]
        self.assertEqual((o["arrivals"], o["matched_injections"]), (1, 1))
        self.assertEqual(o["transit_cycles"], {"min": 2, "median": 2, "max": 2})
        self.assertEqual(o["user_window"], [3920, 3927])
        self.assertEqual((o["idle_runs_ending_near_arrival"], o["idle_cycles_ending_near_arrival"]), (1, 4))
        self.assertIn("does not establish congestion", f["inferred"])
        self.assertEqual(o["senders"][0]["first_injection"], 3923)

    def test_invalid_region_reserves_nothing(self):
        with self.assertRaises(ValueError):
            profile.diagnose(self.dir, "exec:pe:9,9", IR, TEST_ABI, self.reserve, simulate=self.simulate)
        self.assertEqual(self.reserved, 0)

    def test_failed_instrumented_compile_reserves_nothing(self):
        def compile_csl(directory):
            self.assertIn("__prof_mark(", (Path(directory) / "code_0_0.csl").read_text())
            raise RuntimeError("cslc: error")
        out = profile.diagnose(self.dir, "time:kernel", IR, TEST_ABI, self.reserve,
                               simulate=self.simulate, compile_csl=compile_csl)
        self.assertEqual((out["launches"], self.reserved), (0, 0))
        self.assertIn("instrumented build failed", out["error"])
        self.assertNotIn("__prof_mark", (self.dir / "code_0_0.csl").read_text())

    def test_exec_task_scoped_metrics_and_replay_reuse(self):
        # First query runs inst_trace on pe:0,0 (1 launch); second queries task_slot_0 on the same build (0 launches).
        pe_out = profile.diagnose(self.dir, "exec:pe:0,0", IR, TEST_ABI, self.reserve, simulate=self.simulate)
        self.assertEqual((pe_out["launches"], self.reserved), (1, 1))
        task_out = profile.diagnose(self.dir, "exec:task:task_slot_0", IR, TEST_ABI, self.reserve,
                                    simulate=self.simulate)
        self.assertEqual((task_out["launches"], self.reserved), (0, 1))
        self.assertTrue(task_out.get("reused_trace"))
        self.assertEqual(task_out["attribution"], "task")
        # Only PE (0,0) has trace lines in TRACE; PE (1,0) is missing user trace so coverage.complete is False.
        self.assertFalse(task_out["coverage"]["complete"])
        self.assertEqual(task_out["coverage"]["pes_without_trace"], 1)
        f = task_out["findings"][0]
        self.assertEqual(f["attribution"], "task")
        o = f["observed"]
        # Strictly task_slot_0 (FMOV32, 3 elements) — task_slot_2's FMULS at 3940 is excluded.
        self.assertEqual(o["issued_instructions"], 1)
        self.assertEqual(o["executed_elements"], 3)
        self.assertEqual(o["vector_elements"], 3)
        self.assertEqual([fn["name"] for fn in o["functions"]], ["task_slot_0"])
        self.assertNotIn("idle_cycles", o)
        self.assertEqual(o["pe_idle_cycles"], 2)

    def test_exec_task_falls_back_to_pe_when_unidentifiable(self):
        # summa_baseline has no ELF symbol and no hw_tasks binding -> must fall back to PE attribution.
        out = profile.diagnose(self.dir, "exec:task:summa_baseline", IR, TEST_ABI, self.reserve,
                               simulate=self.simulate)
        self.assertEqual(out["attribution"], "pe")
        self.assertEqual(out["findings"][0]["attribution"], "pe")
        self.assertTrue(any("stayed at PE level" in u for u in out["uncertainty"]))

    def test_wait_superset_log_reused_by_exec(self):
        receiver = (
            "@3920 P5.1: Id: 14, Instr: 1700, Seq: 0, Pipe: 6, Msg: [EX OP] | 0x0044: T09"
            "                  MOVRI            Dest:0020                                      Src1:0020"
            "                          Imm:0020                        [     ] U0\n")
        simulate = self.simulate

        def with_receiver(directory, abi, **kw):
            result = simulate(directory, abi, **kw)
            with open(Path(result["run_dir"]) / "sim.log", "a") as f:
                f.write(receiver)
            return result
        w = profile.diagnose(self.dir, "wait:stream:arow_0_1", IR, TEST_ABI, self.reserve, simulate=with_receiver)
        self.assertEqual((w["launches"], self.reserved), (1, 1))
        self.assertTrue(w["coverage"]["complete"])
        # exec:pe:0,0 reuses the superset inst_trace,landing,router log with zero extra launches.
        e = profile.diagnose(self.dir, "exec:pe:0,0", IR, TEST_ABI, self.reserve, simulate=with_receiver)
        self.assertEqual((e["launches"], self.reserved), (0, 1))
        self.assertTrue(e.get("reused_trace"))
        self.assertTrue(e["coverage"]["complete"])

    def test_coverage_false_on_failed_run_malformed_and_missing_window(self):
        # 1. Failed run (ok=False) with intact sim.log must report coverage.complete=False and not be reused.
        def failing_sim(directory, abi, **kw):
            res = self.simulate(directory, abi, **kw)
            return {**res, "ok": False, "status": "timeout", "errors": ["timed out"]}
        out = profile.diagnose(self.dir, "exec:pe:0,0", IR, TEST_ABI, self.reserve, simulate=failing_sim)
        self.assertFalse(out["coverage"]["complete"])
        # Different target must NOT reuse the failed replay log.
        out2 = profile.diagnose(self.dir, "exec:task:task_slot_0", IR, TEST_ABI, self.reserve,
                                simulate=self.simulate)
        self.assertEqual(out2["launches"], 1)
        self.assertFalse(out2.get("reused_trace", False))

        # 2. Malformed trace line makes coverage.complete=False.
        d2 = make_build(self.tmp / "m")

        def malformed_sim(directory, abi, **kw):
            res = self.simulate(directory, abi, **kw)
            with open(Path(res["run_dir"]) / "sim.log", "a") as f:
                f.write("@5 P4.1: Id: 13, Instr: x, Msg: [IS OP] garbage\n")
            return res
        self.calls.clear()
        self.reserved = 0
        m_out = profile.diagnose(d2, "exec:pe:0,0", IR, TEST_ABI, self.reserve, simulate=malformed_sim)
        self.assertFalse(m_out["coverage"]["complete"])
        self.assertEqual(m_out["coverage"]["malformed_lines"], 1)
        self.assertTrue(any("did not parse" in u for u in m_out["uncertainty"]))

        # 3. Missing user_window in wait must report None (not 0) and not claim "no support for a wait".
        d3 = make_build(self.tmp / "w")
        self.calls.clear()
        self.reserved = 0
        w_out = profile.diagnose(d3, "wait:stream:arow_0_1", IR, TEST_ABI, self.reserve, simulate=self.simulate)
        self.assertFalse(w_out["coverage"]["complete"])
        f = w_out["findings"][0]
        self.assertIsNone(f["observed"]["user_window"])
        self.assertIsNone(f["observed"]["idle_runs"])
        self.assertIsNone(f["observed"]["idle_runs_ending_near_arrival"])
        self.assertIn("unavailable", f["inferred"])
        self.assertNotIn("no support for a wait", f["inferred"])

    def test_time_overflow_surfaced_in_observed_coverage_and_uncertainty(self):
        prog = read_program(self.dir)
        inst = profile.instrument(prog, "summa_baseline", 4)
        marks_words = [1, 10, 0, 0, 2, 40, 0, 0, 3, 70, 0, 0, 16, 100, 0, 0]
        res = {"ok": True, "status": "ok", "pe_coords": [[0, 0], [1, 0]], "pe_cycles": [200, 200],
               "pe_timestamps": {"start": [0, 0], "stop": [200, 200]},
               "extra": {"__prof_marks": [marks_words, marks_words], "__prof_count": [[10], [4]]}}
        out = profile._time_analysis(res, inst, prog, profile._scope("kernel", IR, prog), None)
        self.assertFalse(out["coverage"]["complete"])
        self.assertEqual(out["coverage"]["marks_overflow"], 1)
        by_region = {f["region"]: f for f in out["findings"]}
        self.assertTrue(by_region["pe:0,0"]["observed"]["marks_overflow"])
        self.assertEqual(by_region["pe:0,0"]["observed"]["marks_recorded"], 10)
        self.assertTrue(any("mark buffer overflow" in u for u in out["uncertainty"]))

    def test_preflight_no_billing_target_error_caught_and_empty_determinism(self):
        # Empty pe_cycles in both runs must not crash max().
        self.assertFalse(profile._determinism({"pe_cycles": []}, {"pe_cycles": []})["checked"])
        # Unbuilt build.json fails pre-flight before reserving a launch.
        (self.dir / "build.json").write_text(json.dumps({"kernel": "summa_baseline", "fabric_offsets": [4, 1],
                                                          "abi": TEST_ABI.to_dict(), "status": "compiling"}))
        with self.assertRaises(ValueError):
            profile.diagnose(self.dir, "exec:pe:0,0", IR, TEST_ABI, self.reserve, simulate=self.simulate)
        self.assertEqual(self.reserved, 0)
        # Invalid ABI type fails validation before reserving a launch.
        (self.dir / "build.json").write_text(json.dumps({"kernel": "summa_baseline", "fabric_offsets": [4, 1],
                                                          "abi": TEST_ABI.to_dict(), "status": "built"}))
        with self.assertRaises(ValueError):
            profile.diagnose(self.dir, "exec:pe:0,0", IR, (2, 3, 2), self.reserve, simulate=self.simulate)
        self.assertEqual(self.reserved, 0)
        # ABI mismatch fails pre-flight before reserving a launch.
        (self.dir / "build.json").write_text(json.dumps({"kernel": "summa_baseline", "fabric_offsets": [4, 1],
                                                          "status": "built", "abi": matmul_abi((4, 4, 4)).to_dict()}))
        with self.assertRaises(ValueError):
            profile.diagnose(self.dir, "exec:pe:0,0", IR, TEST_ABI, self.reserve, simulate=self.simulate)
        self.assertEqual(self.reserved, 0)
        # TargetError (RuntimeError) / OSError from simulate() is caught and not cached in finding.json.
        (self.dir / "build.json").write_text(json.dumps({"kernel": "summa_baseline", "fabric_offsets": [4, 1],
                                                          "status": "built", "abi": TEST_ABI.to_dict()}))

        def boom(*_a, **_kw):
            self.calls.append(("boom",))
            raise RuntimeError("simulate: container failed")
        err = profile.diagnose(self.dir, "exec:pe:0,0", IR, TEST_ABI, self.reserve, simulate=boom)
        self.assertEqual((err["launches"], self.reserved), (1, 1))
        self.assertIn("diagnostic simulation failed", err["error"])
        self.assertTrue(err["artifact"].endswith("error.json"))
        # Subsequent call retries (not poisoned by error.json) and succeeds.
        ok = profile.diagnose(self.dir, "exec:pe:0,0", IR, TEST_ABI, self.reserve, simulate=self.simulate)
        self.assertEqual((ok["launches"], self.reserved), (1, 2))
        self.assertTrue(ok["coverage"]["complete"])

    def test_wait_shared_color_aliasing_flagged(self):
        # Add a second stream brow_0_1 reusing color 0 on both sender (0,0) and receiver (1,0).
        (self.dir / "code_0_0.csl").write_text(
            CODE.replace("const arow_0_1_color_out: color = @get_color(0);",
                         "const arow_0_1_color_out: color = @get_color(0);\n"
                         "const brow_0_1_color_out: color = @get_color(0);"))
        (self.dir / "code_1_0.csl").write_text(
            mirror(CODE).replace("const arow_0_1_color_in: color = @get_color(0);",
                                 "const arow_0_1_color_in: color = @get_color(0);\n"
                                 "const brow_0_1_color_in: color = @get_color(0);"))
        out = profile.diagnose(self.dir, "wait:stream:arow_0_1", IR, TEST_ABI, self.reserve,
                               simulate=self.simulate)
        f = out["findings"][0]
        self.assertEqual(f["observed"]["shared_color_streams"], ["brow_0_1"])
        self.assertIn("brow_0_1", f["inferred"])
        self.assertTrue(any("shared by streams" in u for u in out["uncertainty"]))


@unittest.skipUnless(os.environ.get("AGENTIC_SUMMA_JSON") and shutil.which("cslc") and shutil.which("cs_python"),
                     "needs AGENTIC_SUMMA_JSON and the Cerebras SDK on PATH")
class SdkDiagnose(unittest.TestCase):
    def test_profile_and_three_questions(self):
        from agentic import target
        ir = json.loads(Path(os.environ["AGENTIC_SUMMA_JSON"]).read_text())
        WORK.mkdir(exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix="profile-sdk.", dir=WORK))
        d = tmp / "build"
        abi = matmul_abi((2, 3, 2))
        target.build(ir, d, abi)
        fast = target.simulate(d, abi)
        self.assertTrue(fast["ok"], fast.get("errors"))
        p = profile.profile(d, fast, ir)
        self.assertTrue(p["valid"])
        self.assertEqual(p["memory"]["limiting_pe"], [0, 0])
        reserved = []
        time_ = profile.diagnose(d, "time:kernel", ir, abi, lambda: reserved.append(1))
        self.assertTrue(time_["coverage"]["complete"], time_)
        self.assertEqual(len(time_["findings"]), 4)
        exec_ = profile.diagnose(d, "exec:pe:1,1", ir, abi, lambda: reserved.append(1))
        self.assertTrue(exec_["determinism"]["pe_cycles_equal"])
        self.assertGreater(exec_["findings"][0]["observed"]["vector_elements"], 0)
        wait = profile.diagnose(d, "wait:pe:1,1", ir, abi, lambda: reserved.append(1))
        self.assertTrue(wait["coverage"]["complete"], wait)
        self.assertTrue(all(f["observed"]["matched_injections"] == f["observed"]["arrivals"]
                            for f in wait["findings"]))
        self.assertEqual(len(reserved), 3)
        # Task-scoped exec reuses the existing replay log (0 extra launches) and reports true task attribution.
        top_task = time_["findings"][0]["observed"]["tasks"][0]["task"]
        exec_task = profile.diagnose(d, f"exec:task:{top_task}", ir, abi, lambda: reserved.append(1))
        self.assertEqual(len(reserved), 3)
        self.assertTrue(exec_task.get("reused_trace"))
        self.assertEqual(exec_task["attribution"], "task")
        self.assertTrue(exec_task["coverage"]["complete"], exec_task)
        self.assertEqual(exec_task["findings"][0]["attribution"], "task")
        self.assertGreater(exec_task["findings"][0]["observed"]["busy_cycles"], 0)
        for res in (p, time_, exec_, wait, exec_task):
            self.assertNotIn(str(tmp), json.dumps(res))
        shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()
