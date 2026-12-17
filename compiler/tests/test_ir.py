"""Tests for agentic.ir: decoding, Gallina reification, validation and schedules."""
from __future__ import annotations

import copy
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from agentic import ir
from agentic import ir_syntax as S
from agentic.job import FieldSpec, GridABI
from agentic.jobs.matmul import matmul_abi

COMPILER = Path(__file__).resolve().parents[1]
VERIF = COMPILER.parent / "verif"
SHAPE = (2, 3, 2)
# sha256 of Rocq's `Spada.export Summa.baseline` / `Summa.optimized`.
SUMMA_EXPORT_SHA = {
    "baseline": "df0977bd7e80ede30c535949810e462d6ba7b7d8892fd897f22891a703a4a403",
    "cached": "5b6e89a7d99e8ba5a1dd8acde6cb570a4a0acd8aa39847f5221965858fbd5cd9",
}


# ---------------------------------------------------------------- builders

def nm(s, v=0):
    return S.Id(s, v)


def var(s):
    return S.EVar(nm(s))


def i32(z):
    return S.Constant("I32", S.Integer(z))


def f32(bits):
    return S.Constant("F32", S.FloatBits(bits))


def rng(lo, hi, step=None):
    return S.Range(i32(lo), i32(hi), step)


def point(v):
    return S.Range(i32(v), None, None)


def cell(a, e):
    return S.Slice(nm(a), (e,))


def plus(a, b):
    return S.Binary(a, "Plus", b)


def times(a, b):
    return S.Binary(a, "Times", b)


def coord(s, ty="I32"):
    return S.Typed(S.Scalar(ty), nm(s))


COORDS = (coord("x"), coord("y"))
GRID = S.Grid(rng(0, 2), rng(0, 2))
AUTO = S.Route(S.AutoHops(), S.AutoChannel())


def at(x, y):
    return S.Grid(point(x), point(y))


def buf(n, length, external=False):
    return S.Field(S.Array(S.Scalar("F32"), (i32(length),)), nm(n), external)


def scalar(n):
    return S.Field(S.Scalar("F32"), nm(n), False)


def stream(n, dx, dy, bound=None, route=AUTO):
    return S.StreamDecl(S.Stream("F32", None if bound is None else i32(bound)), nm(n),
                        S.Relative(i32(dx), i32(dy), route))


def io(shape=SHAPE):
    mt, kt, nt = shape
    return (buf("a", mt * kt, True), buf("b", kt * nt, True), buf("c", mt * nt, True))


def loop(cls, k, lo, hi, body):
    return cls((coord(k),), (rng(lo, hi),), tuple(body)) if cls is S.For else \
        cls((coord(k),), (rng(lo, hi),), tuple(body), None)


def kernel(fields, phases, top=(), name="k"):
    return S.Kernel(name, (), (), (S.Place(COORDS, GRID, tuple(fields)),) + tuple(top)
                    + tuple(S.Phase(tuple(p)) for p in phases))


def compute(x, y, body):
    return S.Compute(COORDS, at(x, y), tuple(body))


def dataflow(*streams):
    return S.Dataflow(COORDS, GRID, tuple(streams))


def js(k):
    return S.encode(k)


def summa(order, p=2, mt=2, kt=3, nt=2):
    """Python transcription of verif/Summa.v's ``Summa.lower``."""
    ccell = lambda i, j: cell("c", i32(i + j * mt))
    acell = lambda a, i, k: cell(a, i32(i + k * mt))
    bcell = lambda b, k, j: cell(b, i32(k + j * kt))

    def local(a, b):
        if order == "baseline":
            return [S.Assign(ccell(i, j), S.FusedMultiplyAdd(ccell(i, j), acell(a, i, k), bcell(b, k, j)))
                    for k in range(kt) for j in range(nt) for i in range(mt)]
        out = []
        for j in range(nt):
            for i in range(mt):
                out.append(S.Assign(var("acc"), ccell(i, j)))
                out += [S.Assign(var("acc"), S.FusedMultiplyAdd(var("acc"), acell(a, i, k), bcell(b, k, j)))
                        for k in range(kt)]
                out.append(S.Assign(ccell(i, j), var("acc")))
        return out

    def phase(s):
        targets = [t for t in range(p) if t != s]
        streams = []
        for t in targets:
            streams += [stream(f"arow_{s}_{t}", t - s, 0, mt * kt), stream(f"bcol_{s}_{t}", 0, t - s, kt * nt)]
        blocks = [S.Dataflow(COORDS, S.Grid(rng(0, p), rng(0, p)), tuple(streams))]
        for y in range(p):
            for x in range(p):
                comm = ([S.Send(var("a"), var(f"arow_{s}_{t}"), None) for t in targets] if x == s
                        else [S.Receive(var("abuf"), var(f"arow_{s}_{x}"), None)])
                comm += ([S.Send(var("b"), var(f"bcol_{s}_{t}"), None) for t in targets] if y == s
                         else [S.Receive(var("bbuf"), var(f"bcol_{s}_{y}"), None)])
                blocks.append(compute(x, y, comm + local("a" if x == s else "abuf", "b" if y == s else "bbuf")))
        return blocks

    fields = (buf("a", mt * kt, True), buf("b", kt * nt, True), buf("c", mt * nt, True),
              buf("abuf", mt * kt), buf("bbuf", kt * nt), scalar("acc"))
    return kernel(fields, [phase(s) for s in range(p)], name=f"summa_{order}")


def split_summa(shape=SHAPE, fused=False):
    """SUMMA-style candidate with loops and separately rounded Times then Plus."""
    mt, kt, nt = shape

    def local(a, b):
        t = var("t")
        i = S.Binary(t, "Modulo", i32(mt))
        j = S.Binary(t, "Divide", i32(mt))
        ai = cell(a, plus(i, times(var("kk"), i32(mt))))
        bi = cell(b, plus(var("kk"), times(j, i32(kt))))
        ci = cell("c", t)
        step = (S.FusedMultiplyAdd(var("acc"), ai, bi) if fused else plus(var("acc"), times(ai, bi)))
        return [loop(S.For, "t", 0, mt * nt, [
            S.Assign(var("acc"), ci),
            loop(S.For, "kk", 0, kt, [S.Assign(var("acc"), step)]),
            S.Assign(ci, var("acc"))])]

    phases = []
    for s in range(2):
        t = 1 - s
        blocks = [dataflow(stream("arow", t - s, 0, mt * kt), stream("bcol", 0, t - s, kt * nt))]
        for y in range(2):
            for x in range(2):
                comm = ([S.Send(var("a"), var("arow"), None)] if x == s
                        else [S.Receive(var("abuf"), var("arow"), None)])
                comm += ([S.Send(var("b"), var("bcol"), None)] if y == s
                         else [S.Receive(var("bbuf"), var("bcol"), None)])
                blocks.append(compute(x, y, comm + local("a" if x == s else "abuf", "b" if y == s else "bbuf")))
        phases.append(blocks)
    return kernel(io(shape) + (buf("abuf", mt * kt), buf("bbuf", kt * nt), scalar("acc")), phases)


def chain():
    """(0,0) -> (1,0) -> (1,1) -> (0,1) in one phase; PE order alone cannot run it."""
    return kernel(io() + (buf("t", 6),), [[
        dataflow(stream("e", 1, 0), stream("n", 0, 1), stream("w", -1, 0)),
        compute(0, 0, [S.Send(var("a"), var("e"), None)]),
        compute(1, 0, [S.Receive(var("t"), var("e"), None), S.Send(var("t"), var("n"), None)]),
        compute(1, 1, [S.Receive(var("t"), var("n"), None), S.Send(var("t"), var("w"), None)]),
        compute(0, 1, [S.Receive(var("t"), var("w"), None)]),
    ]])


def clobber():
    """Overwrites both inputs: (1,0) receives into its own a, then reuses b as scratch."""
    return kernel(io(), [
        [dataflow(stream("e", 1, 0)),
         compute(0, 0, [S.Send(var("a"), var("e"), None)]),
         compute(1, 0, [S.Assign(cell("c", i32(0)), times(cell("a", i32(0)), cell("b", i32(0)))),
                        S.Receive(var("a"), var("e"), None),
                        S.Assign(cell("b", i32(5)), cell("a", i32(5)))])],
        [compute(1, 0, [S.Assign(cell("c", i32(1)), plus(cell("b", i32(5)), cell("a", i32(0))))])],
    ])


def foreach_kernel(map_src=None, extra=()):
    body0 = [S.Send(var("a"), var("e"), nm("d")), S.Await(nm("d"))]
    body1 = [
        S.Foreach((coord("k"),), (rng(0, 6),), coord("v", "F32"), var("e"),
                  (S.Assign(cell("t", var("k")), times(var("v"), f32(0x3F800000))),), nm("f")),
        S.Await(nm("f")),
        S.Map((coord("k"),), (rng(0, 4),),
              (S.Assign(cell("c", var("k")), map_src or plus(cell("t", var("k")), f32(0))),), None),
        S.Assign(var("s"), S.Select(cell("t", i32(5)), S.Binary(var("x"), "Less", i32(1)), f32(0))),
        S.AwaitAll(),
        *extra,
    ]
    return kernel(io() + (buf("t", 6), scalar("s")), [[dataflow(stream("e", 1, 0)),
                                                       compute(0, 0, body0), compute(1, 0, body1)]])


def deadlock_negative():
    """Runs under run_phased (tasks are atomic, FIFOs unbounded) but needs buffering."""
    return kernel(io() + (buf("t", 6), buf("u", 6)), [[
        dataflow(stream("e", 1, 0), stream("f", 1, 0)),
        compute(0, 0, [S.Send(var("a"), var("e"), None), S.Send(var("a"), var("f"), None)]),
        compute(1, 0, [S.Receive(var("u"), var("f"), None), S.Receive(var("t"), var("e"), None)])]])


def race_negative():
    """Drains fine under kernel_check but uses async, which race_free rejects."""
    return kernel(io() + (buf("t", 6),), [[
        dataflow(stream("e", 1, 0)),
        compute(0, 0, [S.Async((S.Send(var("a"), var("e"), None),), None)]),
        compute(1, 0, [S.Receive(var("t"), var("e"), None)])]])


def single(body, fields=(), streams=(), pe=(0, 0)):
    return kernel(io() + tuple(fields), [[dataflow(*streams), compute(*pe, body)] if streams
                                         else [compute(*pe, body)]])


def kitchen_sink():
    """Every constructor of the grammar (not a valid candidate)."""
    e = S.Select(S.Unary("Negative", i32(-3)), S.Binary(S.EParam("p", 4), "ShiftLeft", S.EParam("q", None)),
                 S.Unary("BitNot", S.Constant("Bool", S.BooleanValue(True))))
    body = (
        S.Assign(S.Slice(nm("m", 2), (i32(0), i32(1))),
                 S.FusedMultiplyAdd(f32(0x80000000), S.Constant("F64", S.FloatBits(-1)), e)),
        S.Send(var("a"), var("s"), nm("d1")), S.Await(nm("d1")),
        S.Receive(S.Range(i32(0), None, i32(2)), var("s"), None),
        S.Close(var("s"), nm("d2")),
        S.Foreach((coord("i"),), (rng(0, 4, i32(2)),), coord("v", "F32"), var("s"),
                  (S.Assign(var("acc"), var("v")),), None),
        S.Map((coord("i"), coord("j")), (rng(0, 2), rng(0, 3)), (S.AwaitAll(),), nm("d3")),
        S.For((), (), ()), S.Async((S.AwaitAll(),), None),
    )
    blocks = (
        S.Place(COORDS, GRID, (S.Field(S.Array(S.Array(S.Scalar("U8"), (i32(2),)), (i32(3),)), nm("m", 2), False),)),
        S.Dataflow(COORDS, GRID, (
            S.StreamDecl(S.Stream("I16", None), nm("s"),
                         S.Multicast(i32(1), i32(0), S.Route(S.Hops(((1, 0), (0, -1))), S.Channel(i32(3))))),
            S.StreamDecl(S.Stream("F16", i32(1)), nm("u"), S.ExternalInput(AUTO)),
            S.StreamDecl(S.Stream("F32", i32(1)), nm("o"), S.ExternalOutput(AUTO)),
            S.StreamDecl(S.Stream("F32", i32(1)), nm("r"), S.Relative(i32(0), i32(-1), AUTO)))),
        S.Phase((S.Compute(COORDS, at(0, 0), body), S.Dataflow(COORDS, GRID, ()),
                 S.MetaFor((coord("z"),), (rng(0, 1),), (S.Compute(COORDS, GRID, ()),)),
                 S.Place(COORDS, GRID, ()))),
        S.MetaFor((), (), (S.Phase(()),)),
    )
    args = (S.Argument(S.Array(S.Scalar("F32"), (i32(4),)), nm("arg"), True, False, False),
            S.Argument(S.Scalar("I32"), nm("n"), False, False, True))
    return S.Kernel("sink", (("p", 4), ("q", None)), args, blocks)


def canonical(k):
    """Rebuild a kernel with each Phase in export order."""
    def block(b):
        match b:
            case S.Phase(bs):
                order = (S.Place, S.Dataflow, S.Compute, S.MetaFor)
                return S.Phase(tuple(block(x) for cls in order for x in bs if isinstance(x, cls)))
            case S.MetaFor(ids, rs, bs):
                return S.MetaFor(ids, rs, tuple(block(x) for x in bs))
        return b
    return S.Kernel(k.kernel_name, k.parameters, k.arguments, tuple(block(b) for b in k.blocks))


# ---------------------------------------------------------------- tests

class DecodeTest(unittest.TestCase):
    def test_summa_transcription_matches_rocq_export(self):
        for order, digest in SUMMA_EXPORT_SHA.items():
            text = ir.canonical_json(js(summa(order)))
            self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), digest, order)

    def test_decode_is_inverse_of_export(self):
        for k in (summa("baseline"), summa("cached"), split_summa(), chain()):
            self.assertEqual(S.decode(js(k)), k)
        sink = kitchen_sink()
        self.assertEqual(S.decode(js(sink)), canonical(sink))
        self.assertEqual(S.decode(json.loads(ir.canonical_json(js(sink)))), canonical(sink))

    def test_reify_is_closed_constructor_term(self):
        term = ir.reify(js(kitchen_sink()))
        self.assertTrue(term.startswith("(SpatialCSL.SpadaIR.Spada.Kernel "))
        strings = re.findall(r'"([^"]*)"%string', term)
        self.assertEqual(term.count('"'), 2 * len(strings))
        self.assertTrue(all(S.NAME.fullmatch(s) for s in strings))
        rest = re.sub(r'"[^"]*"%string|\(?-?\d+\)?%(Z|nat)', " ", term)
        heads = set(re.findall(r"[A-Za-z_][A-Za-z0-9_.]*", rest))
        allowed = re.compile(r"SpatialCSL\.SpadaIR\.Spada\.[A-Z]\w*|Corelib\.Init\.Datatypes\.(cons|nil|Some|None|pair|true|false)")
        self.assertEqual({h for h in heads if not allowed.fullmatch(h)}, set())

    def test_fma_and_split_arithmetic_are_preserved(self):
        split, fused = ir.reify(js(split_summa())), ir.reify(js(split_summa(fused=True)))
        acc = '(SpatialCSL.SpadaIR.Spada.EVar (SpatialCSL.SpadaIR.Spada.Id "acc"%string 0%nat))'
        plus_times = (f"(SpatialCSL.SpadaIR.Spada.Binary {acc} SpatialCSL.SpadaIR.Spada.Plus "
                      "(SpatialCSL.SpadaIR.Spada.Binary (SpatialCSL.SpadaIR.Spada.Slice")
        self.assertIn(plus_times, split)
        self.assertNotIn("FusedMultiplyAdd", split)
        self.assertIn(f"(SpatialCSL.SpadaIR.Spada.FusedMultiplyAdd {acc} (SpatialCSL.SpadaIR.Spada.Slice", fused)
        self.assertNotIn(plus_times, fused)

    def assertRejected(self, value, kind):
        with self.assertRaises(ir.IRError) as cm:
            ir.reify(value)
        self.assertEqual(cm.exception.kind, kind, str(cm.exception))
        self.assertIsInstance(cm.exception, ValueError)

    def test_injection_and_unsafe_names(self):
        for bad in ('a"%string) (evil', "a b", "é", "", "1a", "_x", "x" * 65, "fn", "f32", "Admitted."):
            data = js(single([], fields=(buf("t", 1),)))
            data["body"][0]["statements"][3]["field_name"]["name"] = bad
            self.assertRejected(data, "unsafe")
        data = js(single([]))
        data["name"] = "k\nAxiom bad : False."
        self.assertRejected(data, "unsafe")

    def test_malformed_trees(self):
        base = js(single([], fields=(buf("t", 1),)))
        field = lambda d: d["body"][0]["statements"][3]
        cases = []
        d = copy.deepcopy(base); field(d)["extra"] = 1; cases.append(d)
        d = copy.deepcopy(base); del field(d)["is_extern"]; cases.append(d)
        d = copy.deepcopy(base); field(d)["is_extern"] = 0; cases.append(d)
        d = copy.deepcopy(base); field(d)["field_name"]["version"] = True; cases.append(d)
        d = copy.deepcopy(base); field(d)["field_name"]["version"] = 10 ** 6; cases.append(d)
        d = copy.deepcopy(base); field(d)["dtype"]["base_type"]["name"] = "f128"; cases.append(d)
        d = copy.deepcopy(base); field(d)["dtype"]["shape"][0]["value"]["value"] = 1.0; cases.append(d)
        d = copy.deepcopy(base); field(d)["$node"] = "StreamDeclaration"; cases.append(d)
        d = copy.deepcopy(base); d["body"].append({"$node": "$invalid_nested_phase"}); cases.append(d)
        d = copy.deepcopy(base); d["body"][1]["compute"].append(d["body"][0]); cases.append(d)
        d = copy.deepcopy(base); d["body"] = {"0": d["body"][0]}; cases.append(d)
        d = js(single([S.Assign(cell("c", i32(0)), f32(0))]))
        d["body"][1]["compute"][0]["statements"][0]["source"]["value"]["value"]["type"] = "f64"
        cases.append(d)
        for value in cases + [None, [], "Kernel", 3]:
            self.assertRejected(value, "malformed")

    def test_resource_bounds(self):
        e = i32(1)
        for _ in range(S.MAX_DEPTH + 5):
            e = S.Unary("Negative", e)
        self.assertRejected(js(single([S.Assign(cell("c", e), f32(0))])), "resource")
        self.assertRejected(js(single([S.Assign(cell("c", i32(1 << 70)), f32(0))])), "resource")
        body = [S.Assign(cell("c", i32(0)), f32(0))]
        for n in range(S.MAX_DEPTH + 5):
            body = [loop(S.For, f"q{n}", 0, 1, body)]
        self.assertRejected(js(single(body)), "resource")
        deep = [S.Assign(cell("c", i32(0)), f32(0))]
        for n in range(20):
            deep = [loop(S.For, f"q{n}", 0, 1, deep)]
        abi = matmul_abi(SHAPE)
        self.assertEqual(ir.validate(js(single(deep)), abi), [(0, 0)])
        # Grid ranges are bounded before materialisation.
        huge = kernel(io(), [[S.Compute(COORDS, S.Grid(rng(0, 2_000_000_000), rng(0, 2)), [])]])
        with self.assertRaises(ir.IRError) as cm:
            ir.validate(js(huge), abi)
        self.assertEqual(cm.exception.kind, "invalid")
        # Field lengths must be I32 literals, as Matmul.cells requires.
        for dim in (S.Binary(i32(2), "Times", i32(3)), S.Constant("Bool", S.BooleanValue(True))):
            bad = single([], fields=(S.Field(S.Array(S.Scalar("F32"), (dim,)), nm("t"), False),))
            with self.assertRaises(ir.IRError) as cm:
                ir.validate(js(bad), abi)
            self.assertEqual(cm.exception.kind, "invalid")


class ValidateTest(unittest.TestCase):
    def assertInvalid(self, k, kind, abi=None, *, shape=SHAPE):
        target = matmul_abi(shape) if abi is None else abi
        with self.assertRaises(ir.IRError) as cm:
            ir.validate(js(k) if isinstance(k, S.Kernel) else k, target)
        self.assertEqual(cm.exception.kind, kind, str(cm.exception))

    def assertSchedule(self, schedule, tasks):
        """``tasks`` maps PE -> number of compute blocks it runs."""
        self.assertEqual({pe: schedule.count(pe) for pe in tasks}, tasks)
        self.assertEqual(len(schedule), sum(tasks.values()))

    def test_real_domain_rejects_nonfinite_literals(self):
        for bits in (0x7f800000, 0xff800000, 0x7fc00001):
            self.assertInvalid(single([S.Assign(cell("c", i32(0)), f32(bits))]), "unsupported")

    def test_summa_schedules(self):
        abi = matmul_abi(SHAPE)
        for order in ("baseline", "cached"):
            s = ir.validate(js(summa(order)), abi)
            self.assertSchedule(s, {pe: 2 for pe in abi.pes})
            # Phase 2 is driven by stage-1 senders, not by PE order.
            self.assertEqual(s[4], (1, 1))

    def test_split_and_fused_loops_validate(self):
        for shape in (SHAPE, (1, 1, 1), (3, 2, 4)):
            abi = matmul_abi(shape)
            for fused in (False, True):
                self.assertSchedule(ir.validate(js(split_summa(shape, fused)), abi), {pe: 2 for pe in abi.pes})

    def test_chain_order_follows_communication(self):
        self.assertEqual(ir.validate(js(chain()), matmul_abi(SHAPE)), [(0, 0), (1, 0), (1, 1), (0, 1)])

    def test_foreach_map_and_completions(self):
        self.assertEqual(ir.validate(js(foreach_kernel()), matmul_abi(SHAPE)), [(0, 0), (1, 0)])

    def test_completion_scope(self):
        inner = lambda: S.Map((coord("k"),), (rng(0, 1),), (S.Assign(cell("c", var("k")), f32(0)),), nm("e"))
        looped = S.For((coord("j"),), (rng(0, 1),), (inner(), S.Await(nm("e"))))
        ok = single([looped, looped])
        self.assertEqual(ir.validate(js(ok), matmul_abi(SHAPE)), [(0, 0)])
        leak = single([looped, S.Await(nm("e"))])
        self.assertInvalid(leak, "invalid")

    def test_race_checker_subset(self):
        for src in (cell("t", plus(var("k"), i32(2))), var("s"), cell("t", var("x"))):
            self.assertInvalid(foreach_kernel(map_src=src), "unsupported")
        self.assertInvalid(foreach_kernel(extra=[S.Async((), None)]), "unsupported")
        late_await = [S.Send(var("a"), var("e"), nm("d")), S.AwaitAll(), S.Await(nm("d"))]
        self.assertInvalid(single(late_await, streams=(stream("e", 1, 0),)), "unsupported")
        self.assertInvalid(single([S.Map((coord("k"),), (rng(0, 1),), (S.Send(var("a"), var("e"), None),), None)],
                                  streams=(stream("e", 1, 0),)), "unsupported")
        self.assertInvalid(race_negative(), "unsupported")

    def test_rendezvous_deadlock(self):
        self.assertInvalid(deadlock_negative(), "deadlock")
        # Same transfers in matching order pass.
        fixed = kernel(io() + (buf("t", 6), buf("u", 6)), [[
            dataflow(stream("e", 1, 0), stream("f", 1, 0)),
            compute(0, 0, [S.Send(var("a"), var("e"), None), S.Send(var("a"), var("f"), None)]),
            compute(1, 0, [S.Receive(var("t"), var("e"), None), S.Receive(var("u"), var("f"), None)])]])
        self.assertEqual(ir.validate(js(fixed), matmul_abi(SHAPE)), [(0, 0), (1, 0)])

    def test_store_index_lowering(self):
        abi = matmul_abi(SHAPE)
        ok = single([loop(S.For, "i", 0, 4, [S.Assign(cell("c", var("i")), f32(0))])])
        self.assertEqual(ir.validate(js(ok), abi), [(0, 0)])
        const = single([S.Assign(cell("c", S.Binary(i32(2), "Times", i32(1))), f32(0))])
        self.assertEqual(ir.validate(js(const), abi), [(0, 0)])
        self.assertInvalid(single([loop(S.For, "i", 0, 4, [
            S.Assign(cell("c", plus(var("i"), i32(1))), f32(0))])]), "unsupported")
        for idx in (var("x"), var("y"), S.Binary(var("x"), "Times", i32(1)),
                    S.Binary(i32(4), "Divide", i32(2)), S.Binary(i32(1), "Less", i32(2)),
                    S.Constant("Bool", S.BooleanValue(True))):
            self.assertInvalid(single([S.Assign(cell("c", idx), f32(0))]), "unsupported")

    def test_loop_bound_lowering(self):
        ok = single([S.For((coord("i"),), (S.Range(i32(0), S.Binary(i32(1), "Plus", i32(2)), None),),
                           (S.Assign(cell("c", i32(0)), f32(0)),))])
        self.assertEqual(ir.validate(js(ok), matmul_abi(SHAPE)), [(0, 0)])
        for r in (S.Range(i32(0), var("x"), None),
                  S.Range(i32(0), plus(var("x"), i32(1)), None),
                  S.Range(i32(0), i32(4), var("x")),
                  S.Range(i32(0), S.Binary(i32(4), "Divide", i32(2)), None)):
            bad = single([S.For((coord("i"),), (r,), (S.Assign(cell("c", i32(0)), f32(0)),))])
            self.assertInvalid(bad, "unsupported")

    def test_dataflow_grid_overlap(self):
        overlap = kernel(io(), [[dataflow(), dataflow(),
                                 compute(0, 0, [S.Assign(cell("c", i32(0)), f32(0))])]])
        self.assertInvalid(overlap, "unsupported")
        disjoint = kernel(io(), [[
            S.Dataflow(COORDS, S.Grid(rng(0, 1), rng(0, 2)), ()),
            S.Dataflow(COORDS, S.Grid(rng(1, 2), rng(0, 2)), ()),
            compute(0, 0, [S.Assign(cell("c", i32(0)), f32(0))])]])
        self.assertEqual(ir.validate(js(disjoint), matmul_abi(SHAPE)), [(0, 0)])
        top_overlap = kernel(io(), [[compute(0, 0, [])]], top=(dataflow(), dataflow()))
        self.assertInvalid(top_overlap, "unsupported")

    def test_inputs_may_be_overwritten(self):
        self.assertEqual(ir.validate(js(clobber()), matmul_abi(SHAPE)), [(0, 0), (1, 0), (1, 0)])
        # Overwriting does not relax the other checks.
        bad = kernel(io(), [[compute(0, 0, [S.Assign(cell("a", i32(6)), f32(0))])]])
        self.assertInvalid(bad, "invalid")

    def test_pe_idle_in_some_phases(self):
        k = kernel(io(), [[compute(1, 1, [S.Assign(cell("c", i32(0)), cell("a", i32(5)))])],
                          [S.Compute(COORDS, S.Grid(rng(0, 2), point(0)), [S.Assign(cell("c", i32(0)), f32(0))])]])
        self.assertEqual(ir.validate(js(k), matmul_abi(SHAPE)), [(1, 1), (0, 0), (1, 0)])

    def test_abi(self):
        mt, kt, nt = SHAPE
        self.assertInvalid(split_summa(), "abi", shape=(2, 3, 3))
        self.assertInvalid(kernel((buf("a", 6, True), buf("b", 6, True)), [[compute(0, 0, [])]]), "abi")
        self.assertInvalid(kernel((buf("a", 6, True), buf("b", 6, True), S.Field(S.Scalar("F32"), nm("c"), True)),
                                  [[compute(0, 0, [])]]), "abi")
        self.assertInvalid(kernel(io() + (buf("d", 1, True),), [[compute(0, 0, [])]]), "abi")
        self.assertInvalid(kernel((buf("a", 6, False),) + io()[1:], [[compute(0, 0, [])]]), "abi")
        wide = S.Kernel("k", (), (), (S.Place(COORDS, S.Grid(rng(0, 3), rng(0, 2)), io()), S.Phase((compute(0, 0, []),))))
        self.assertInvalid(wide, "abi")
        two = S.Kernel("k", (), (), (S.Place(COORDS, GRID, io()), S.Place(COORDS, GRID, ()), S.Phase((compute(0, 0, []),))))
        self.assertInvalid(two, "abi")
        late = S.Kernel("k", (), (), (dataflow(), S.Place(COORDS, GRID, io()), S.Phase((compute(0, 0, []),))))
        self.assertInvalid(late, "abi")
        args = S.Kernel("k", (), (S.Argument(S.Scalar("F32"), nm("z"), True, False, False),),
                        (S.Place(COORDS, GRID, io()), S.Phase((compute(0, 0, []),))))
        self.assertInvalid(args, "abi")

    def test_uninitialized_scratch(self):
        self.assertInvalid(single([S.Assign(cell("c", i32(0)), var("s"))], fields=(scalar("s"),)), "uninitialized")
        self.assertInvalid(single([S.Assign(cell("t", i32(0)), f32(0)), S.Assign(cell("c", i32(0)), cell("t", i32(1)))],
                                  fields=(buf("t", 2),)), "uninitialized")
        sends = kernel(io() + (buf("t", 2),), [[dataflow(stream("e", 1, 0)),
                                                 compute(0, 0, [S.Assign(cell("t", i32(0)), f32(0)),
                                                                S.Send(var("t"), var("e"), None)]),
                                                 compute(1, 0, [S.Receive(var("t"), var("e"), None)])]])
        self.assertInvalid(sends, "uninitialized")
        # Scratch written in an earlier phase stays initialized; c starts as the loader's +0.
        ok = kernel(io() + (scalar("s"),), [[compute(0, 0, [S.Assign(var("s"), cell("c", i32(3)))])],
                                           [compute(0, 0, [S.Assign(cell("c", i32(0)), var("s"))])]])
        self.assertEqual(ir.validate(js(ok), matmul_abi(SHAPE)), [(0, 0), (0, 0)])

    def test_stuck_and_undrained(self):
        swap = kernel(io() + (buf("t", 6),), [[dataflow(stream("e", 1, 0), stream("w", -1, 0)),
                                               compute(0, 0, [S.Send(var("a"), var("e"), None), S.Receive(var("t"), var("w"), None)]),
                                               compute(1, 0, [S.Send(var("a"), var("w"), None), S.Receive(var("t"), var("e"), None)])]])
        self.assertInvalid(swap, "stuck")
        short = kernel(io() + (buf("t", 6),), [[dataflow(stream("e", 1, 0)),
                                                compute(0, 0, [S.Send(var("c"), var("e"), None)]),
                                                compute(1, 0, [S.Receive(var("t"), var("e"), None)])]])
        self.assertInvalid(short, "stuck")
        self.assertInvalid(single([S.Send(var("a"), var("e"), None)], streams=(stream("e", 1, 0),)), "undrained")
        # Data sent in phase 1 cannot be received in phase 2, even on a kernel-level stream.
        late = kernel(io() + (buf("t", 6),), [[compute(0, 0, [S.Send(var("a"), var("e"), None)])],
                                              [compute(1, 0, [S.Receive(var("t"), var("e"), None)])]],
                      top=(dataflow(stream("e", 1, 0)),))
        self.assertInvalid(late, "stuck")

    def test_invalid(self):
        self.assertInvalid(single([S.Assign(cell("c", i32(4)), f32(0))]), "invalid")
        self.assertInvalid(single([S.Assign(cell("c", i32(0)), i32(0))]), "invalid")
        self.assertInvalid(single([S.Assign(var("c"), f32(0))]), "invalid")
        self.assertInvalid(single([S.Assign(cell("c", var("q")), f32(0))]), "invalid")
        self.assertInvalid(single([S.Assign(cell("c", i32(0)), plus(cell("a", i32(0)), i32(1)))]), "invalid")
        self.assertInvalid(single([S.Receive(var("t"), var("e"), None)], fields=(buf("t", 1),),
                                  streams=(stream("e", 1, 0),)), "invalid")  # sender (-1,0) is off the fabric
        self.assertInvalid(single([S.Send(var("a"), var("t"), None)], fields=(buf("t", 1),)), "invalid")
        self.assertInvalid(single([S.Await(nm("d"))]), "invalid")
        self.assertInvalid(single([loop(S.For, "x", 0, 1, [])]), "invalid")
        self.assertInvalid(single([loop(S.For, "i", 0, 1, [S.Assign(cell("c", var("i")), f32(0))]),
                                   S.Assign(cell("c", var("i")), f32(0))]), "invalid")
        self.assertInvalid(single([S.For((coord("i"),), (S.Range(i32(0), i32(2), i32(0)),),
                                         (S.Assign(cell("c", var("i")), f32(0)),))]), "invalid")
        self.assertInvalid(single([S.Assign(cell("c", times(i32(1 << 20), i32(1 << 20))), f32(0))]), "invalid")
        two = kernel(io(), [[compute(0, 0, []), S.Compute(COORDS, S.Grid(point(0), rng(0, 2)), [])]])
        self.assertInvalid(two, "invalid")
        off = kernel(io(), [[S.Compute(COORDS, at(2, 0), [])]])
        self.assertInvalid(off, "invalid")
        self.assertInvalid(kernel(io() + (buf("e", 1),), [[dataflow(stream("e", 1, 0)), compute(0, 0, [])]]), "invalid")
        self.assertInvalid(kernel(io(), []), "invalid")
        self.assertInvalid(kernel(io(), [[dataflow()]]), "invalid")
        hops = S.Route(S.Hops(((1, 0), (1, 0))), S.AutoChannel())
        self.assertInvalid(kernel(io(), [[dataflow(stream("e", 1, 0, route=hops)), compute(0, 0, [])]]), "invalid")

    def test_unsupported(self):
        k = single([S.Assign(cell("c", i32(0)), S.Unary("Negative", cell("a", i32(0))))])
        self.assertInvalid(k, "unsupported")
        self.assertInvalid(single([S.Assign(cell("c", i32(0)), S.Binary(cell("a", i32(0)), "Less", f32(0)))]),
                           "unsupported")
        self.assertInvalid(single([S.Assign(cell("c", S.Binary(i32(-1), "Divide", i32(2))), f32(0))]), "unsupported")
        self.assertInvalid(single([S.Assign(cell("c", S.EParam("p", 0)), f32(0))]), "unsupported")
        self.assertInvalid(single([S.Close(var("e"), None)], streams=(stream("e", 1, 0),)), "unsupported")
        self.assertInvalid(S.Kernel("k", (), (), (S.Place(COORDS, GRID, io()),
                                                  S.MetaFor((coord("i"),), (rng(0, 1),), ()))), "unsupported")
        mc = S.StreamDecl(S.Stream("F32", None), nm("e"), S.Multicast(i32(1), i32(0), AUTO))
        self.assertInvalid(kernel(io(), [[S.Dataflow(COORDS, GRID, (mc,)), compute(0, 0, [])]]), "unsupported")
        self.assertInvalid(kernel(io(), [[dataflow(stream("e", 0, 0)), compute(0, 0, [])]]), "unsupported")
        v1 = kernel(io() + (S.Field(S.Scalar("F32"), nm("s", 1), False),), [[compute(0, 0, [])]])
        self.assertInvalid(v1, "unsupported")
        self.assertInvalid(single([S.Send(var("s"), var("e"), None)], fields=(scalar("s"),),
                                  streams=(stream("e", 1, 0),)), "unsupported")
        self.assertInvalid(kernel(io(), [[S.Place(COORDS, GRID, ()), compute(0, 0, [])]]), "unsupported")
        self.assertInvalid(kernel(io() + (S.Field(S.Scalar("I32"), nm("n"), False),), [[compute(0, 0, [])]]),
                           "unsupported")

    def test_bad_abi_argument(self):
        for bad in ((2, 3, 2), (2, 3), [2, 3, 2], None):
            with self.assertRaises(ValueError):
                ir.validate(js(split_summa()), bad)

    def test_non_square_2x1_grid_abi(self):
        abi = GridABI(
            width=2,
            height=1,
            fields=(
                FieldSpec("u", 4, "f32", "input", False),
                FieldSpec("v", 4, "f32", "output", False),
            ),
        )
        grid = S.Grid(rng(0, 2), rng(0, 1))
        fields = (buf("u", 4, True), buf("v", 4, True), buf("t", 4))
        ping_double = S.Kernel("ping_double", (), (), (
            S.Place(COORDS, grid, fields),
            S.Phase((
                S.Dataflow(COORDS, grid, (stream("e", 1, 0, 4),)),
                compute(0, 0, [S.Send(var("u"), var("e"), None)]),
                compute(1, 0, [S.Receive(var("t"), var("e"), None)]),
            )),
            S.Phase((
                compute(1, 0, [loop(S.For, "i", 0, 4, [
                    S.Assign(cell("v", var("i")), plus(cell("t", var("i")), cell("t", var("i")))),
                ])]),
            )),
        ))
        self.assertEqual(ir.validate(js(ping_double), abi), [(0, 0), (1, 0), (1, 0)])
        off_grid = S.Kernel("off", (), (), (
            S.Place(COORDS, grid, fields),
            S.Phase((compute(0, 1, [S.Assign(cell("v", i32(0)), cell("u", i32(0)))]),)),
        ))
        self.assertInvalid(off_grid, "invalid", abi)

    def test_external_output_zero_init_semantics(self):
        abi_uninit = GridABI(
            width=2,
            height=1,
            fields=(
                FieldSpec("u", 4, "f32", "input", False),
                FieldSpec("v", 4, "f32", "output", False),
            ),
        )
        abi_zero = GridABI(
            width=2,
            height=1,
            fields=(
                FieldSpec("u", 4, "f32", "input", False),
                FieldSpec("v", 4, "f32", "output", True),
            ),
        )
        abi_inout = GridABI(
            width=2,
            height=1,
            fields=(
                FieldSpec("u", 4, "f32", "input", False),
                FieldSpec("v", 4, "f32", "inout", False),
            ),
        )
        grid = S.Grid(rng(0, 2), rng(0, 1))
        fields = (buf("u", 4, True), buf("v", 4, True))
        read_before_write = S.Kernel("rbw", (), (), (
            S.Place(COORDS, grid, fields),
            S.Phase((compute(0, 0, [S.Assign(cell("v", i32(0)), plus(cell("v", i32(0)), cell("u", i32(0))))]),)),
        ))
        self.assertInvalid(read_before_write, "uninitialized", abi_uninit)
        self.assertEqual(ir.validate(js(read_before_write), abi_zero), [(0, 0)])
        self.assertEqual(ir.validate(js(read_before_write), abi_inout), [(0, 0)])
        write_then_read = S.Kernel("wtr", (), (), (
            S.Place(COORDS, grid, fields),
            S.Phase((compute(0, 0, [
                S.Assign(cell("v", i32(0)), cell("u", i32(0))),
                S.Assign(cell("v", i32(1)), cell("v", i32(0))),
            ]),)),
        ))
        self.assertEqual(ir.validate(js(write_then_read), abi_uninit), [(0, 0)])

    def test_grids_larger_than_two_along_either_axis(self):
        fields_spec = (
            FieldSpec("u", 2, "f32", "input", False),
            FieldSpec("v", 2, "f32", "output", False),
        )
        fields = (buf("u", 2, True), buf("v", 2, True), buf("t", 2))
        abi_3x1 = GridABI(width=3, height=1, fields=fields_spec)
        grid_3x1 = S.Grid(rng(0, 3), rng(0, 1))
        relay_3x1 = S.Kernel("relay_3x1", (), (), (
            S.Place(COORDS, grid_3x1, fields),
            S.Phase((
                S.Dataflow(COORDS, grid_3x1, (stream("e", 1, 0, 2),)),
                compute(0, 0, [S.Send(var("u"), var("e"), None)]),
                compute(1, 0, [S.Receive(var("t"), var("e"), None), S.Send(var("t"), var("e"), None)]),
                compute(2, 0, [S.Receive(var("v"), var("e"), None)]),
            )),
        ))
        self.assertEqual(ir.validate(js(relay_3x1), abi_3x1), [(0, 0), (1, 0), (2, 0)])

        abi_1x3 = GridABI(width=1, height=3, fields=fields_spec)
        grid_1x3 = S.Grid(rng(0, 1), rng(0, 3))
        relay_1x3 = S.Kernel("relay_1x3", (), (), (
            S.Place(COORDS, grid_1x3, fields),
            S.Phase((
                S.Dataflow(COORDS, grid_1x3, (stream("n", 0, 1, 2),)),
                compute(0, 0, [S.Send(var("u"), var("n"), None)]),
                compute(0, 1, [S.Receive(var("t"), var("n"), None), S.Send(var("t"), var("n"), None)]),
                compute(0, 2, [S.Receive(var("v"), var("n"), None)]),
            )),
        ))
        self.assertEqual(ir.validate(js(relay_1x3), abi_1x3), [(0, 0), (0, 1), (0, 2)])


@unittest.skipUnless(shutil.which("rocq") and VERIF.is_dir(), "needs rocq and verif/ sources")
class RocqTest(unittest.TestCase):
    """Reified terms elaborate, re-export identically and run under run_phased."""

    @classmethod
    def setUpClass(cls):
        work = COMPILER / ".work"
        work.mkdir(exist_ok=True)
        cls.dir = Path(tempfile.mkdtemp(prefix="test_ir.", dir=work))
        for name in ("SpadaIR", "SpadaSemantics", "ReduceSpec", "SpadaDataflow", "ChainReduce", "ChainReduceVariant",
                     "SpadaRaces", "SpadaDeadlock"):
            shutil.copy(VERIF / f"{name}.v", cls.dir)
            cls.rocq(f"{name}.v")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    @classmethod
    def rocq(cls, name):
        r = subprocess.run(["rocq", "compile", "-Q", ".", "SpatialCSL", name], cwd=cls.dir,
                           capture_output=True, text=True, timeout=600)
        if r.returncode:
            raise AssertionError(r.stdout + r.stderr)

    def test_reify_export_roundtrip(self):
        lines = [ir.PRELUDE, "From SpatialCSL Require SpadaIR."]
        for n, k in enumerate((kitchen_sink(), chain(), split_summa((1, 1, 1)))):
            data = js(k)
            lines.append(f"Definition k{n} : {ir.KERNEL_TYPE} := {ir.reify(data)}.")
            # Long string literals overflow Rocq's stack, so compare against
            # concatenated chunks with a boolean test.
            text = ir.canonical_json(data)
            chunks = " ".join(f'(Corelib.Init.Datatypes.cons "{text[i:i + 1000].replace(chr(34), chr(34) * 2)}"%string'
                              for i in range(0, len(text), 1000))
            closing = ")" * len(range(0, len(text), 1000))
            lines.append(f"Example e{n} : Stdlib.Strings.String.eqb (SpatialCSL.SpadaIR.Spada.export k{n}) "
                         f'(Stdlib.Strings.String.concat ""%string {chunks} Corelib.Init.Datatypes.nil{closing}) '
                         "= Corelib.Init.Datatypes.true.")
            lines.append("Proof. vm_compute. reflexivity. Qed.")
        (self.dir / "Roundtrip.v").write_text("\n".join(lines) + "\n")
        self.rocq("Roundtrip.v")

    def test_schedule_runs(self):
        lines = ["From Stdlib Require Import ZArith List String Bool.",
                 "From SpatialCSL Require Import SpadaIR SpadaDataflow SpadaRaces SpadaDeadlock.",
                 "Import ListNotations Spada.",
                 "#[local] Instance unit_ops : data_ops unit := "
                 "DataOps unit (fun _ _ _ => tt) (fun _ _ => tt) (fun _ _ _ => tt) (fun _ => tt)."]
        for n, (k, shape) in enumerate(((split_summa(), SHAPE), (split_summa((3, 2, 4)), (3, 2, 4)),
                                        (chain(), SHAPE), (summa("cached"), SHAPE), (clobber(), SHAPE),
                                        (foreach_kernel(), SHAPE))):
            data = js(k)
            abi = matmul_abi(shape)
            schedule = ir.validate(data, abi)
            fields = k.blocks[0].fields
            init = "".join(
                f'if id_dec a (named "{f.field_id.name}") then repeat tt '
                f'{1 if isinstance(f.field_type, S.Scalar) else f.field_type.shape[0].v.z} else '
                for f in fields) + "[]"
            order = "; ".join(f"({x}, {y})" for x, y in schedule)
            counts = "; ".join(str(schedule.count(pe)) for pe in abi.pes)
            pes = "; ".join(f"({x}, {y})" for x, y in abi.pes)
            lines += [
                f"Definition k{n} : {ir.KERNEL_TYPE} := {ir.reify(data)}.",
                f"Definition m{n} (p : pe) : @memory unit := fun a => {init}.",
                f"Example r{n} : option_map (fun r => map (snd (fst r)) [{pes}]%Z) "
                f"(run_phased k{n} [{order}]%Z m{n} (fun _ => 0%nat) (fun _ => [])) = Some [{counts}]%nat.",
                "Proof. vm_compute. reflexivity. Qed.",
            ]
        (self.dir / "Schedule.v").write_text("\n".join(lines) + "\n")
        self.rocq("Schedule.v")

    def test_race_and_deadlock_checkers_agree(self):
        lines = ["From Stdlib Require Import ZArith List String Bool.",
                 "From SpatialCSL Require Import SpadaIR SpadaDataflow SpadaRaces SpadaDeadlock.",
                 "Import ListNotations Spada."]
        for n, k in enumerate((foreach_kernel(), split_summa(), chain())):
            lines += [f"Definition k{n} : {ir.KERNEL_TYPE} := {ir.reify(js(k))}.",
                      f"Example race{n} : race_free k{n} = true. Proof. vm_compute. reflexivity. Qed.",
                      f"Example dead{n} : SpadaDeadlock.kernel_check k{n} = true. "
                      "Proof. vm_compute. reflexivity. Qed."]
        lines += [f"Definition rn : {ir.KERNEL_TYPE} := {ir.reify(js(race_negative()))}.",
                  "Example race_neg : race_free rn = false. Proof. vm_compute. reflexivity. Qed.",
                  "Example dead_neg_ok : SpadaDeadlock.kernel_check rn = true. "
                  "Proof. vm_compute. reflexivity. Qed.",
                  f"Definition dn : {ir.KERNEL_TYPE} := {ir.reify(js(deadlock_negative()))}.",
                  "Example race_dn : race_free dn = true. Proof. vm_compute. reflexivity. Qed.",
                  "Example dead_neg : SpadaDeadlock.kernel_check dn = false. "
                  "Proof. vm_compute. reflexivity. Qed."]
        (self.dir / "Checkers.v").write_text("\n".join(lines) + "\n")
        self.rocq("Checkers.v")


if __name__ == "__main__":
    unittest.main()
