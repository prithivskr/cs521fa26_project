"""Functional FFT harness over the extracted IR; does not simulate CSL task scheduling/hardware."""
from bisect import bisect_left
import contextlib
from collections import Counter, deque
import copy
from fractions import Fraction
from functools import cache
import io
import json
import math
import operator
import os
from pathlib import Path
import random
import re
import struct
import unittest

import numpy as np

os.environ["WSE_ARCH"] = "wse3"
import spada_bridge as bridge
from spada.syntax.spatial_ir import irnodes as ir

ROOT = Path(__file__).resolve().parent
GENERATED = ROOT / "generated-spada"
FLT_MAX = float.fromhex("0x1.fffffep127")
F32 = struct.Struct("<f")
U32 = struct.Struct("<I")

PAIRS = {
    "fft1d-4": ("fft1d-4-baseline", "fft1d-4-fused"),
    "fft1d-8": ("fft1d-8-baseline", "fft1d-8-fused"),
    "fft2d": ("fft2d-baseline", "fft2d-fused"),
    "fft1d-8-batch": ("fft1d-8-batch-baseline", "fft1d-8-batch-fused"),
    "fft2d-batch": ("fft2d-batch-baseline", "fft2d-batch-fused"),
}
SINGLE_OF_BATCH = {"fft1d-8-batch": "fft1d-8", "fft2d-batch": "fft2d"}
KERNEL_NAMES = [name for pair in PAIRS.values() for name in pair]
SCRATCH = ("xaux", "tx", "rx")
SEEDS = range(30)


def f32(v):
    try:
        return F32.unpack(F32.pack(v))[0]
    except OverflowError:
        return math.copysign(math.inf, v)


def bits(v):
    return U32.unpack(F32.pack(v))[0]


def from_bits(u):
    return F32.unpack(U32.pack(u))[0]


def round_rational_f32(q):
    """Round a nonzero Fraction to the nearest binary32 value, ties to even."""
    n, d = abs(q.numerator), q.denominator
    e = n.bit_length() - d.bit_length()
    if (n < d << e) if e >= 0 else (n << -e < d):
        e -= 1
    e = max(e, -126)
    shift = 23 - e
    num, den = (n << shift, d) if shift >= 0 else (n, d << -shift)
    m, r = divmod(num, den)
    if 2 * r > den or (2 * r == den and m & 1):
        m += 1
    v = math.ldexp(m, e - 23)
    if v > FLT_MAX:
        v = math.inf
    return -v if q < 0 else v


def fma32(a, b, c):
    """a + b*c rounded once to binary32 (operands are binary32 values)."""
    if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(c)):
        return f32(a + b * c)
    exact = Fraction(a) + Fraction(b) * Fraction(c)
    if exact == 0:
        return a + b * c
    return round_rational_f32(exact)


def mac_unfused(a, b, c):
    return f32(a + f32(b * c))


MODES = {"fused": fma32, "unfused": mac_unfused}
BINARY = {"+": operator.add, "-": operator.sub, "*": operator.mul}


@cache
def load_json(name):
    return json.loads((GENERATED / f"{name}.json").read_text())


@cache
def load_kernel(name):
    return bridge.decode(load_json(name))


def points(subgrid):
    def axis(r):
        start = r.start.eval()
        if r.stop is None:
            return [start]
        return list(range(start, r.stop.eval(), 1 if r.step is None else r.step.eval()))
    return [(x, y) for x in axis(subgrid.x_range) for y in axis(subgrid.y_range)]


def place_block(kernel):
    (place,) = [b for b in kernel.body if isinstance(b, ir.PlaceBlock)]
    return place


def field_sizes(kernel):
    sizes = {}
    for decl in place_block(kernel).statements:
        (extent,) = decl.dtype.shape
        sizes[decl.field_name.name] = extent.eval()
    return sizes


def grid(kernel):
    return points(place_block(kernel).subgrid)


def phases(kernel):
    return [b for b in kernel.body if isinstance(b, ir.Phase)]


def compile_expr(node, mac, sizes):
    v = node.value
    if isinstance(v, ir.ArraySlice):
        name = v.array.name
        (index,) = v.indices
        i = index.eval()
        if not 0 <= i < sizes[name]:
            raise IndexError(f"{name}[{i}] out of bounds")
        return lambda m: m[name][i]
    if isinstance(v, ir.BinaryOperator):
        left, right, op = compile_expr(v.left, mac, sizes), compile_expr(v.right, mac, sizes), BINARY[v.op]
        return lambda m: f32(op(left(m), right(m)))
    if isinstance(v, ir.UnaryOperator) and v.op == "-":
        inner = compile_expr(v.value, mac, sizes)
        return lambda m: -inner(m)
    if isinstance(v, ir.MultiplyAccumulateOperator):
        a, b, c = (compile_expr(e, mac, sizes) for e in (v.a, v.b, v.c))
        return lambda m: mac(a(m), b(m), c(m))
    raise NotImplementedError(f"unsupported expression {type(v).__name__}")


ASSIGN, SEND, RECV = range(3)


def compile_statement(stmt, mac, sizes):
    if isinstance(stmt, ir.AssignmentStatement):
        dest = stmt.destination
        (index,) = dest.indices
        i = index.eval()
        if not 0 <= i < sizes[dest.array.name]:
            raise IndexError(f"{dest.array.name}[{i}] out of bounds")
        return ASSIGN, dest.array.name, i, compile_expr(stmt.source, mac, sizes)
    if isinstance(stmt, ir.SendStatement):
        return SEND, stmt.local_array.name, stmt.stream_name.name
    if isinstance(stmt, ir.ReceiveStatement):
        return RECV, stmt.local_array.name, stmt.stream_name.name
    raise NotImplementedError(f"unsupported statement {type(stmt).__name__}")


def compile_kernel(kernel, mode):
    sizes = field_sizes(kernel)
    pes = grid(kernel)
    index = {pe: i for i, pe in enumerate(pes)}
    codes, channels = [[] for _ in pes], {}
    for number, phase in enumerate(phases(kernel)):
        streams = {}
        for block in phase.dataflow:
            sources = frozenset(points(block.subgrid))
            for decl in block.statements:
                rel = decl.stream
                if not isinstance(rel, ir.RelativeStreamDeclaration):
                    raise NotImplementedError(f"unsupported stream {type(rel).__name__}")
                streams[decl.stream_name.name] = (rel.dx.eval(), rel.dy.eval(), sources,
                                                  decl.dtype.buffer_size.eval())
        for block in phase.compute:
            statements = [compile_statement(s, MODES[mode], sizes) for s in block.statements]
            for pe in points(block.subgrid):
                if pe not in index:
                    raise ValueError(f"phase {number}: compute block on {pe} outside the grid")
                for stmt in statements:
                    if stmt[0] != ASSIGN:
                        kind, array, stream = stmt
                        dx, dy, sources, extent = streams[stream]
                        if sizes[array] != extent:
                            raise ValueError(f"phase {number}: {array} length differs from {stream} extent")
                        if kind == SEND:
                            src, dst = pe, (pe[0] + dx, pe[1] + dy)
                            if pe not in sources or dst not in index:
                                raise ValueError(f"phase {number}: {pe} cannot send on {stream} to {dst}")
                        else:
                            src, dst = (pe[0] - dx, pe[1] - dy), pe
                        channel = channels.setdefault((number, stream, src, dst), len(channels))
                        stmt = kind, array, channel, extent, index.get(dst if kind == SEND else src)
                    codes[index[pe]].append(stmt)
    return pes, codes, list(channels)


@cache
def compiled(name, mode):
    return compile_kernel(load_kernel(name), mode)


class Deadlock(RuntimeError):
    def __init__(self, stuck):
        super().__init__(f"deadlock: {stuck}")
        self.stuck = stuck


def execute(program, memory, capacity=1, scheduler="round_robin", seed=0):
    pes, codes, channels = program
    mem = {pe: {k: list(v) for k, v in fields.items()} for pe, fields in memory.items()}
    mems, pcs, offsets = [mem[pe] for pe in pes], [0] * len(pes), [0] * len(pes)
    queues = [deque() for _ in channels]

    def ready(i):
        if pcs[i] == len(codes[i]):
            return False
        stmt = codes[i][pcs[i]]
        if stmt[0] == SEND:
            return len(queues[stmt[2]]) < capacity
        return stmt[0] == ASSIGN or bool(queues[stmt[2]])

    def step(i):
        stmt, m = codes[i][pcs[i]], mems[i]
        if stmt[0] == ASSIGN:
            m[stmt[1]][stmt[2]] = stmt[3](m)
        else:
            k = offsets[i]
            if stmt[0] == SEND:
                queues[stmt[2]].append(m[stmt[1]][k])
            else:
                m[stmt[1]][k] = queues[stmt[2]].popleft()
            if k + 1 < stmt[3]:
                offsets[i] = k + 1
                return
            offsets[i] = 0
        pcs[i] += 1

    if scheduler == "round_robin":
        progressed = True
        while progressed:
            progressed = False
            for i in range(len(pes)):
                while ready(i):
                    step(i)
                    progressed = True
    elif scheduler == "random":
        rng = random.Random(seed)
        live = [i for i in range(len(pes)) if ready(i)]
        while live:
            i = rng.choice(live)
            stmt = codes[i][pcs[i]]
            step(i)
            for j in (i,) if stmt[0] == ASSIGN else (i, stmt[4]):
                k = bisect_left(live, j)
                present, enabled = k < len(live) and live[k] == j, ready(j)
                if enabled and not present:
                    live.insert(k, j)
                elif present and not enabled:
                    del live[k]
    else:
        raise ValueError(f"unknown scheduler {scheduler!r}")
    stuck = {}
    for i, pe in enumerate(pes):
        if pcs[i] < len(codes[i]):
            kind, array, channel = codes[i][pcs[i]][:3]
            stuck[pe] = ("send" if kind == SEND else "receive", array, offsets[i], channels[channel])
    if stuck:
        raise Deadlock(stuck)
    leftover = {channels[c]: len(q) for c, q in enumerate(queues) if q}
    if leftover:
        raise RuntimeError(f"unconsumed elements {leftover}")
    return mem


def interpret(name, mode, memory, capacity=1, scheduler="round_robin", seed=0):
    return execute(compiled(name, mode), memory, capacity, scheduler, seed)


def twiddles(n):
    half = n // 2
    e = np.pi * np.arange(half) / half
    f = np.zeros(n, dtype=np.float32)
    f[0::2] = np.cos(e).astype(np.float32)
    f[1::2] = np.sin(e).astype(np.float32)
    return [float(v) for v in f]


def garbage(rng, n):
    return [from_bits(rng.getrandbits(32)) for _ in range(n)]


def initial_memory(name, vectors, rng):
    sizes = field_sizes(load_kernel(name))
    tw = twiddles(sizes["f_twiddle"])
    memory = {}
    for pe in grid(load_kernel(name)):
        memory[pe] = {"x": list(vectors[pe]), "f_twiddle": list(tw)}
        for field in SCRATCH:
            if field in sizes:
                memory[pe][field] = garbage(rng, sizes[field])
        if set(memory[pe]) != set(sizes):
            raise ValueError(f"unexpected fields {sorted(sizes)}")
    return memory


def uniform_vectors(name, rng):
    n = field_sizes(load_kernel(name))["x"]
    return {pe: [float(np.float32(rng.uniform(-1.0, 1.0))) for _ in range(n)] for pe in grid(load_kernel(name))}


def finite_bits_vectors(name, rng):
    n = field_sizes(load_kernel(name))["x"]

    def value():
        while True:
            v = from_bits(rng.getrandbits(32))
            if math.isfinite(v):
                return v
    return {pe: [value() for _ in range(n)] for pe in grid(load_kernel(name))}


SPECIALS = [math.inf, -math.inf, math.nan, -math.nan, -0.0, 0.0, from_bits(1), from_bits(0x80000007),
            from_bits(0x007fffff), FLT_MAX, -FLT_MAX, 1.0, -0.5]


def special_vectors(name, rng):
    n = field_sizes(load_kernel(name))["x"]
    return {pe: [rng.choice(SPECIALS) for _ in range(n)] for pe in grid(load_kernel(name))}


def run_pair(pair, mode, vectors, rng):
    outputs = []
    for name in PAIRS[pair]:
        memory = initial_memory(name, vectors, rng)
        outputs.append((memory, interpret(name, mode, memory)))
    return outputs


def x_bits(mem):
    return {pe: [bits(v) for v in fields["x"]] for pe, fields in mem.items()}


def memory_bits(mem):
    return {pe: {k: [bits(v) for v in values] for k, values in fields.items()} for pe, fields in mem.items()}


def complex_of(values):
    v = np.array(values, dtype=np.float64)
    return v[0::2] + 1j * v[1::2]


def fft2d_reference_error(mem, vectors, y):
    matrix = np.array([complex_of(vectors[r, y]) for r in range(4)])
    gathered = np.array([complex_of(mem[kc, y]["x"]) for kc in range(4)])
    return float(np.max(np.abs(gathered.T - np.fft.fft2(matrix))))


def reference_error(pair, mem, vectors):
    if pair.startswith("fft2d"):
        return max(fft2d_reference_error(mem, vectors, y) for y in sorted({y for _, y in mem}))
    return max(float(np.max(np.abs(complex_of(mem[pe]["x"]) - np.fft.fft(complex_of(vectors[pe])))))
               for pe in mem)


class Fma32Tests(unittest.TestCase):
    def check(self, a, b, c, expected):
        self.assertEqual(bits(fma32(a, b, c)), bits(expected), f"fma32({a!r}, {b!r}, {c!r})")

    def test_double_rounding_counterexamples(self):
        b = c = 1 + 2.0**-12
        self.assertEqual(f32(math.fma(b, c, 2.0**-80)), 1 + 2.0**-11, "f64 detour lands on the f32 midpoint")
        self.check(2.0**-80, b, c, 1 + 2.0**-11 + 2.0**-23)
        self.check(-(2.0**-80), b, c, 1 + 2.0**-11)
        self.assertEqual(mac_unfused(2.0**-80, b, c), 1 + 2.0**-11, "unfused rounds the product to even first")
        self.check(-(2.0**-80), -b, c, -(1 + 2.0**-11 + 2.0**-23))

    def test_overflow_underflow_and_signed_zero(self):
        self.check(FLT_MAX, 2.0**103, 1.0, math.inf)
        self.check(FLT_MAX, 2.0**102, 1.0, FLT_MAX)
        self.check(0.0, 2.0**64, 2.0**64, math.inf)
        self.check(0.0, 2.0**-75, 2.0**-75, 0.0)
        self.check(0.0, 2.0**-75, 2.0**-75 * (1 + 2.0**-23), 2.0**-149)
        self.check(0.0, -(2.0**-75), 3 * 2.0**-75, -(2.0**-148))
        self.check(-0.0, -0.0, 1.0, -0.0)
        self.check(0.0, -0.0, 1.0, 0.0)
        self.check(-0.0, 1.0, 0.0, 0.0)
        self.check(1.0, -1.0, 1.0, 0.0)
        self.check(-1.0, 1.0, 1.0, 0.0)

    def test_non_finite(self):
        self.assertTrue(math.isnan(fma32(1.0, math.inf, 0.0)))
        self.assertTrue(math.isnan(fma32(math.inf, -math.inf, 1.0)))
        self.assertTrue(math.isnan(fma32(math.nan, 0.0, 0.0)))
        self.check(-math.inf, FLT_MAX, FLT_MAX, -math.inf)
        self.check(1.0, math.inf, -2.0, -math.inf)

    def test_agrees_with_numpy_when_f64_sum_is_exact(self):
        rng = random.Random(5)
        checked = 0
        for _ in range(3000):
            a, b, c = (f32(rng.uniform(-1, 1) * 2.0**rng.randrange(-30, 30)) for _ in range(3))
            s = math.fma(b, c, a)
            if Fraction(s) == Fraction(a) + Fraction(b) * Fraction(c):
                checked += 1
                self.assertEqual(bits(fma32(a, b, c)), bits(float(np.float32(s))), (a, b, c))
        self.assertGreater(checked, 300, "too few exactly representable cases sampled")


class BaselineFusedBitwiseTests(unittest.TestCase):
    def assert_pair_equal(self, pair, mode, vectors, rng, context):
        (mem_b, out_b), (mem_f, out_f) = run_pair(pair, mode, vectors, rng)
        self.assertEqual(x_bits(out_b), x_bits(out_f), f"{pair} {mode} {context}: Baseline and Fused x bits differ")
        for memory, out in ((mem_b, out_b), (mem_f, out_f)):
            for pe in out:
                self.assertEqual([bits(v) for v in out[pe]["f_twiddle"]],
                                 [bits(v) for v in memory[pe]["f_twiddle"]], f"{pair} {mode}: f_twiddle written")

    def check_pair(self, pair):
        for mode in MODES:
            for seed in SEEDS:
                rng = random.Random(f"{pair}-{seed}")
                vectors = (uniform_vectors if seed % 2 == 0 else finite_bits_vectors)(PAIRS[pair][0], rng)
                self.assert_pair_equal(pair, mode, vectors, rng, f"seed {seed}")

    def test_fft1d_4(self):
        self.check_pair("fft1d-4")

    def test_fft1d_8(self):
        self.check_pair("fft1d-8")

    def test_fft2d(self):
        self.check_pair("fft2d")

    def test_fft1d_8_batch(self):
        self.check_pair("fft1d-8-batch")

    def test_fft2d_batch(self):
        self.check_pair("fft2d-batch")

    def test_special_inputs(self):
        for pair in ("fft1d-4", "fft1d-8", "fft2d"):
            for mode in MODES:
                for seed in range(20):
                    rng = random.Random(f"special-{pair}-{seed}")
                    self.assert_pair_equal(pair, mode, special_vectors(PAIRS[pair][0], rng), rng, f"special {seed}")


class AccuracyTests(unittest.TestCase):
    def check_pair(self, pair):
        for mode in MODES:
            for seed in SEEDS:
                rng = random.Random(f"accuracy-{pair}-{seed}")
                vectors = uniform_vectors(PAIRS[pair][0], rng)
                for name in PAIRS[pair]:
                    out = interpret(name, mode, initial_memory(name, vectors, rng))
                    self.assertLess(reference_error(pair, out, vectors), 1e-5, f"{name} {mode} seed {seed} vs numpy")

    def test_fft1d_4(self):
        self.check_pair("fft1d-4")

    def test_fft1d_8(self):
        self.check_pair("fft1d-8")

    def test_fft2d(self):
        self.check_pair("fft2d")

    def test_batch_matches_single_kernel_and_numpy(self):
        for pair, single in SINGLE_OF_BATCH.items():
            for batch, one in zip(PAIRS[pair], PAIRS[single]):
                single_grid = grid(load_kernel(one))
                width = max(x for x, _ in single_grid) + 1
                height = max(y for _, y in single_grid) + 1
                for mode in MODES:
                    for seed in range(2):
                        rng = random.Random(f"batch-{pair}-{seed}")
                        vectors = uniform_vectors(batch, rng)
                        out = interpret(batch, mode, initial_memory(batch, vectors, rng))
                        self.assertLess(reference_error(pair, out, vectors), 1e-5, f"{batch} {mode} vs numpy")
                        for ox, oy in sorted({(x - x % width, y - y % height) for x, y in out}):
                            group = {(x, y): (ox + x, oy + y) for x, y in single_grid}
                            local = interpret(one, mode, initial_memory(
                                one, {pe: vectors[g] for pe, g in group.items()}, rng))
                            for pe, g in group.items():
                                self.assertEqual([bits(v) for v in out[g]["x"]], [bits(v) for v in local[pe]["x"]],
                                                 f"{batch} {mode} PE {g} differs from {one} PE {pe}")


RANDOM_SEEDS = range(10)


class ScheduleTests(unittest.TestCase):
    def check_pair(self, pair):
        for name in PAIRS[pair]:
            rng = random.Random(f"schedule-{name}")
            memory = initial_memory(name, finite_bits_vectors(name, rng), rng)
            expected = memory_bits(interpret(name, "unfused", memory))
            runs = [(2, "round_robin", 0), (64, "round_robin", 0)]
            runs += [(capacity, "random", seed) for capacity in (1, 2) for seed in RANDOM_SEEDS]
            for capacity, scheduler, seed in runs:
                with self.subTest(name=name, capacity=capacity, scheduler=scheduler, seed=seed):
                    out = interpret(name, "unfused", memory, capacity, scheduler, seed)
                    self.assertEqual(memory_bits(out), expected)

    def test_fft1d_4(self):
        self.check_pair("fft1d-4")

    def test_fft1d_8(self):
        self.check_pair("fft1d-8")

    def test_fft2d(self):
        self.check_pair("fft2d")

    def test_fft1d_8_batch(self):
        self.check_pair("fft1d-8-batch")

    def test_fft2d_batch(self):
        self.check_pair("fft2d-batch")


def reorder_round_one_pair(first):
    """fft2d-baseline where PEs (0, 0) and (1, 0) run their round-1 `first` transfer before the other one."""
    kernel = copy.deepcopy(load_kernel("fft2d-baseline"))
    for block in phases(kernel)[1].compute:
        if points(block.subgrid) in ([(0, 0)], [(1, 0)]):
            slots = [i for i, s in enumerate(block.statements)
                     if isinstance(s, (ir.SendStatement, ir.ReceiveStatement))]
            moved = sorted((block.statements[i] for i in slots), key=lambda s: not isinstance(s, first))
            for i, s in zip(slots, moved):
                block.statements[i] = s
    return kernel


AHEAD = {(2, 0): ("receive", "rx", 0, (2, "tr_0_2", (0, 0), (2, 0))),
         (3, 0): ("receive", "rx", 0, (2, "tr_1_3", (1, 0), (3, 0)))}
SEND_FIRST_STUCK = {(0, 0): ("send", "tx", 1, (1, "tr_0_1", (0, 0), (1, 0))),
                    (1, 0): ("send", "tx", 1, (1, "tr_1_0", (1, 0), (0, 0))), **AHEAD}
RECEIVE_FIRST_STUCK = {(0, 0): ("receive", "rx", 0, (1, "tr_1_0", (1, 0), (0, 0))),
                       (1, 0): ("receive", "rx", 0, (1, "tr_0_1", (0, 0), (1, 0))), **AHEAD}
SCHEDULES = [("round_robin", 0)] + [("random", seed) for seed in RANDOM_SEEDS]


class ExchangeOrderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = random.Random("exchange-order")
        cls.memory = initial_memory("fft2d-baseline", finite_bits_vectors("fft2d-baseline", rng), rng)

    def assert_deadlocks(self, program, capacity, stuck):
        for scheduler, seed in SCHEDULES:
            with self.subTest(capacity=capacity, scheduler=scheduler, seed=seed):
                with self.assertRaises(Deadlock) as caught:
                    execute(program, self.memory, capacity, scheduler, seed)
                self.assertEqual(caught.exception.stuck, stuck)

    def test_send_first_pair_needs_capacity_two(self):
        program = compile_kernel(reorder_round_one_pair(ir.SendStatement), "unfused")
        self.assert_deadlocks(program, 1, SEND_FIRST_STUCK)
        expected = memory_bits(interpret("fft2d-baseline", "unfused", self.memory))
        for scheduler, seed in SCHEDULES:
            with self.subTest(capacity=2, scheduler=scheduler, seed=seed):
                self.assertEqual(memory_bits(execute(program, self.memory, 2, scheduler, seed)), expected)

    def test_receive_first_pair_deadlocks_at_any_capacity(self):
        program = compile_kernel(reorder_round_one_pair(ir.ReceiveStatement), "unfused")
        for capacity in (1, 2, 64):
            self.assert_deadlocks(program, capacity, RECEIVE_FIRST_STUCK)


def strip(node):
    if isinstance(node, dict):
        return {k: strip(v) for k, v in node.items() if k != "subgrid"}
    if isinstance(node, list):
        return [strip(v) for v in node]
    return node


class StructureTests(unittest.TestCase):
    def test_batch_bodies_equal_verified_kernels(self):
        for pair, single in SINGLE_OF_BATCH.items():
            for batch, one in zip(PAIRS[pair], PAIRS[single]):
                b, s = load_json(batch), load_json(one)
                self.assertEqual(set(b), set(s))
                for key in b:
                    if key != "name":
                        self.assertEqual(strip(b[key]), strip(s[key]), f"{batch}.{key} differs from {one}")

    def test_batch_compute_covers_grid(self):
        for pair in SINGLE_OF_BATCH:
            for name in PAIRS[pair]:
                kernel = load_kernel(name)
                pes = grid(kernel)
                self.assertEqual(len(pes), 128, name)
                for number, phase in enumerate(phases(kernel)):
                    covered = sorted(pe for block in phase.compute for pe in points(block.subgrid))
                    self.assertEqual(covered, sorted(pes), f"{name} phase {number} compute coverage")


def ir_store_counts(kernel):
    counts = {pe: [] for pe in grid(kernel)}
    for phase in phases(kernel):
        per_phase = {pe: Counter() for pe in counts}
        for block in phase.compute:
            stores = Counter(s.destination.array.name for s in block.statements
                             if isinstance(s, ir.AssignmentStatement))
            for pe in points(block.subgrid):
                per_phase[pe] += stores
        for pe in counts:
            counts[pe].append((per_phase[pe]["x"], per_phase[pe]["xaux"]))
    return counts


def totals(per_phase):
    return tuple(map(sum, zip(*per_phase)))


BODY = {4: {"baseline": (24, 20), "fused": (16, 16)}, 8: {"baseline": (80, 64), "fused": (48, 48)}}
TRANSPOSE = (2, 0)


def expected_phase_counts(name):
    variant = name.rsplit("-", 1)[1]
    if name.startswith("fft2d"):
        return [BODY[4][variant], TRANSPOSE, TRANSPOSE, TRANSPOSE, BODY[4][variant]]
    return [BODY[8 if name.startswith("fft1d-8") else 4][variant]]


TILE = re.compile(r'for \(@range\(i16, (\d+), (\d+), 1\)\) \|pe_x\| \{\s*'
                  r'for \(@range\(i16, (\d+), (\d+), 1\)\) \|pe_y\| \{\s*'
                  r'@set_tile_code\(pe_x, pe_y, "([^"]+)"')


def csl_tiles(files):
    layout = next(f.code for f in files if f.filename == "layout.csl")
    tiles = {}
    for x0, x1, y0, y1, filename in TILE.findall(layout):
        for x in range(int(x0), int(x1)):
            for y in range(int(y0), int(y1)):
                if (x, y) in tiles:
                    raise ValueError(f"PE {(x, y)} assigned twice")
                tiles[x, y] = filename
    return tiles


CSL_STORE = re.compile(r"^\s+(\w+)\[\d+\] =", re.M)


def csl_store_counts(code):
    return Counter(CSL_STORE.findall(code))


def ir_total_stores(kernel):
    totals = {pe: Counter() for pe in grid(kernel)}
    for phase in phases(kernel):
        for block in phase.compute:
            stores = Counter(s.destination.array.name for s in block.statements
                             if isinstance(s, ir.AssignmentStatement))
            for pe in points(block.subgrid):
                totals[pe] += stores
    return totals


class StoreCountTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lowered = {}
        with contextlib.redirect_stdout(io.StringIO()):
            for name in KERNEL_NAMES:
                cls.lowered[name] = bridge.lower(load_kernel(name), disable_benchmarking=True)

    def test_ir_counts_match_rocq(self):
        for name in KERNEL_NAMES:
            expected = expected_phase_counts(name)
            for pe, counts in ir_store_counts(load_kernel(name)).items():
                self.assertEqual(counts, expected, f"{name} PE {pe} per-phase (x, xaux) stores")

    def test_fused_reduction_per_pe(self):
        reduction = {"fft1d-4": (8, 4), "fft1d-8": (32, 16), "fft2d": (16, 8),
                     "fft1d-8-batch": (32, 16), "fft2d-batch": (16, 8)}
        for pair, (baseline, fused) in PAIRS.items():
            b, f = ir_store_counts(load_kernel(baseline)), ir_store_counts(load_kernel(fused))
            self.assertEqual(set(b), set(f))
            for pe in b:
                tb, tf = totals(b[pe]), totals(f[pe])
                self.assertEqual((tb[0] - tf[0], tb[1] - tf[1]), reduction[pair], f"{pair} PE {pe} reduction")

    def test_csl_preserves_every_store(self):
        for name in KERNEL_NAMES:
            files = {f.filename: f.code for f in self.lowered[name]}
            tiles = csl_tiles(self.lowered[name])
            ir_counts = ir_total_stores(load_kernel(name))
            self.assertEqual(set(tiles), set(ir_counts), f"{name}: layout tiles differ from the grid")
            self.assertEqual(set(tiles.values()), set(files) - {"layout.csl"}, f"{name}: unused CSL files")
            for pe, filename in tiles.items():
                self.assertEqual(csl_store_counts(files[filename]), ir_counts[pe],
                                 f"{name} PE {pe} ({filename}) CSL stores per array")


if __name__ == "__main__":
    unittest.main()
