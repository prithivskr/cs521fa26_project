"""Tests for historical IEEE matmul arithmetic (agentic.jobs.matmul.ieee) and ABI timing_inputs."""

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from agentic.job import FieldSpec, GridABI, timing_inputs
from agentic.jobs.matmul import ieee as o

COMPILER = Path(__file__).resolve().parents[1]
VERIF = COMPILER.parent / "verif"
SHAPE = (2, 3, 2)
NAN = o.NAN_BITS
MAX = 0x7F7FFFFF
INF = 0x7F800000


def f32(bits):
    return np.array(bits, dtype=np.uint32).view(np.float32)


def bits_of(x):
    return x.view(np.uint32)


# --- Wrong implementations, on raw bits, built from the transliterated ops. --


def _round(x):
    return o._encode(x)


def _value(bits):
    return o._decode(bits)


def _mutant(cell):
    def run(a, b):
        ab, bb = bits_of(a), bits_of(b)
        m, n = a.shape[0], b.shape[1]
        out = [[cell(ab[i].tolist(), bb[:, j].tolist()) for j in range(n)] for i in range(m)]
        return f32(out)

    return run


def _fused(row, col):
    s = 0
    for x, y in zip(row, col):
        s = _round(o._fp_add(_value(s), o._fp_mul(_value(x), _value(y))))
    return s


def _reversed(row, col):
    return o.reference_cell(row[::-1], col[::-1])


def _exact_then_round(row, col):
    acc = _value(0)
    for x, y in zip(row, col):
        acc = o._fp_add(acc, o._fp_mul(_value(x), _value(y)))
    return _round(acc)


def _first_product_init(row, col):
    s = o.f32_times(row[0], col[0])
    for x, y in zip(row[1:], col[1:]):
        s = o.f32_plus(s, o.f32_times(x, y))
    return s


def _split_k(row, col):
    h = len(row) // 2
    return o.f32_plus(o.reference_cell(row[:h], col[:h]), o.reference_cell(row[h:], col[h:]))


def _flush(bits):
    return bits & 0x80000000 if bits & 0x7F800000 == 0 else bits


def _ftz_daz(row, col):
    s = 0
    for x, y in zip(row, col):
        s = _flush(o.f32_plus(s, _flush(o.f32_times(_flush(x), _flush(y)))))
    return s


def _saturating(row, col):
    def sat(r, *args):
        finite = all(a & 0x7F800000 != 0x7F800000 for a in args)
        return (r & 0x80000000) | MAX if finite and r & 0x7FFFFFFF == INF else r

    s = 0
    for x, y in zip(row, col):
        p = sat(o.f32_times(x, y), x, y)
        s = sat(o.f32_plus(s, p), s, p)
    return s


def _truncating(row, col):
    def trunc(x):  # round toward zero by dropping the exact value's extra bits
        if x[0] != o._FIN or x[2] == 0:
            return _round(x)
        r = _round(x)
        back = _value(r)
        if back[0] == o._INF:
            return (r & 0x80000000) | MAX
        # Compare |rounded| with |exact| at a common exponent.
        e = min(back[3], x[3])
        if (back[2] << (back[3] - e)) > (x[2] << (x[3] - e)):
            return r - 1
        return r

    s = 0
    for x, y in zip(row, col):
        p = trunc(o._fp_mul(_value(x), _value(y)))
        s = trunc(o._fp_add(_value(s), _value(p)))
    return s


MUTANTS = {
    "fused": _mutant(_fused),
    "reversed": _mutant(_reversed),
    "exact_then_round": _mutant(_exact_then_round),
    "first_product_init": _mutant(_first_product_init),
    "split_k": _mutant(_split_k),
    "ftz_daz": _mutant(_ftz_daz),
    "saturating": _mutant(_saturating),
    "truncating": _mutant(_truncating),
}


class TransliterationTest(unittest.TestCase):
    def test_rocq_examples(self):
        # Examples proved in verif/SpadaArithmetic.v.
        self.assertEqual(o.f32_plus(1065353216, 1065353216), 1073741824)
        self.assertEqual(o.f32_plus(1065353216, 864026624), 1065353216)

    def test_ieee_edges(self):
        cases = [
            (o.f32_times, 0x7F800000, 0x00000000, NAN),  # inf * 0
            (o.f32_times, 0x80000000, 0x3F800000, 0x80000000),  # -0 * 1
            (o.f32_times, 0x7F7FFFFF, 0x40000000, INF),  # overflow
            (o.f32_times, 0x00000001, 0x3F000000, 0x00000000),  # 2^-150 ties to 0
            (o.f32_times, 0x00000003, 0x3F000000, 0x00000002),  # 1.5 ulp ties to even
            (o.f32_times, 0x80000001, 0x3E800000, 0x80000000),  # underflow keeps sign
            (o.f32_plus, 0x80000000, 0x00000000, 0x00000000),  # -0 + +0
            (o.f32_plus, 0x80000000, 0x80000000, 0x80000000),
            (o.f32_plus, 0x3F800000, 0xBF800000, 0x00000000),  # x - x
            (o.f32_plus, 0x7F800000, 0xFF800000, NAN),
            (o.f32_plus, 0x7F7FFFFF, 0x73000000, INF),  # MAX + half ulp ties up
            (o.f32_plus, 0x7F7FFFFF, 0x72FFFFFF, 0x7F7FFFFF),
            (o.f32_plus, 0x007FFFFF, 0x00000001, 0x00800000),  # into normals
            (o.f32_plus, 0x7F800001, 0x3F800000, NAN),  # sNaN canonicalised
            (o.f32_times, 0xFFC00123, 0x3F800000, NAN),
        ]
        for op, a, b, want in cases:
            with self.subTest(op=op.__name__, a=hex(a), b=hex(b)):
                self.assertEqual(op(a, b), want)
                self.assertEqual(op(b, a), want)


def _differential_pairs():
    special = sorted(
        set(o._PROBE_VALUES)
        | {
            0x00000002, 0x00400000, 0x00400001, 0x3FFFFFFF, 0x4B7FFFFF, 0xCB800001,
            0x7F7FFFFE, 0x34000000, 0x0D000000, 0x26800001, 0x3F000001, 0xB3800000,
            0xFF800001, 0x7FBFFFFF,
        }
    )
    pairs = [(a, b) for a in special for b in special]
    rng = np.random.PCG64(20261216)
    r = (rng.random_raw((6, 600)) >> np.uint64(32)).astype(np.uint32)
    keep = np.uint32(0x807FFFFF)
    classes = [
        (r[0], r[1]),  # uniform bit patterns
        ((r[2] & keep) | np.uint32(127 << 23), (r[3] & keep) | np.uint32(127 << 23)),  # near 1
        ((r[4] & keep) | np.uint32(60 << 23), (r[5] & keep) | np.uint32(64 << 23)),  # underflow
        (r[2] & keep, (r[5] & keep) | np.uint32(130 << 23)),  # subnormal operands
        ((r[1] & keep) | np.uint32(190 << 23), (r[0] & keep) | np.uint32(190 << 23)),  # overflow
        ((r[3] & keep) | np.uint32(127 << 23), ((r[3] & keep) ^ np.uint32(0x80000003)) | np.uint32(127 << 23)),
    ]
    for x, y in classes:
        pairs += list(zip(x.tolist(), y.tolist()))
    return pairs


class ExtractedRocqTest(unittest.TestCase):
    """Bit-exact differential against the extracted ReferenceArithmetic."""

    @classmethod
    def setUpClass(cls):
        cls.workdir = None
        driver = os.environ.get("ORACLE_NUMERIC_DRIVER")
        if driver:
            cls.driver = Path(driver).resolve()
            return
        if not (shutil.which("rocq") and shutil.which("ocamlc")):
            raise unittest.SkipTest("rocq/ocamlc not on PATH (run inside nix develop)")
        (COMPILER / ".work").mkdir(exist_ok=True)
        cls.workdir = Path(tempfile.mkdtemp(prefix="oracle-extract.", dir=COMPILER / ".work"))
        work = cls.workdir
        for name in ("SpadaIR.v", "SpadaSemantics.v", "SpadaArithmetic.v",
                     "SpadaNumericExtract.v", "numeric_driver.ml"):
            shutil.copyfile(VERIF / name, work / name)
        (work / "_build").mkdir()
        steps = [
            ["rocq", "compile", "-Q", ".", "SpatialCSL", f"{m}.v"]
            for m in ("SpadaIR", "SpadaSemantics", "SpadaArithmetic", "SpadaNumericExtract")
        ] + [
            ["ocamlc", "-c", "-o", "_build/spada_numeric.cmi", "_build/spada_numeric.mli"],
            ["ocamlc", "-I", "_build", "-c", "-o", "_build/spada_numeric.cmo", "_build/spada_numeric.ml"],
            ["ocamlc", "-I", "_build", "-c", "-o", "_build/numeric_driver.cmo", "numeric_driver.ml"],
            ["ocamlc", "-I", "_build", "-o", "_build/numeric_driver",
             "_build/spada_numeric.cmo", "_build/numeric_driver.cmo"],
        ]
        try:
            for step in steps:
                subprocess.run(step, cwd=work, check=True, capture_output=True, timeout=600)
        except BaseException:
            shutil.rmtree(work, ignore_errors=True)
            raise
        cls.driver = work / "_build" / "numeric_driver"

    @classmethod
    def tearDownClass(cls):
        if cls.workdir is not None:
            shutil.rmtree(cls.workdir, ignore_errors=True)

    def test_times_and_plus_match_extraction(self):
        pairs = _differential_pairs()
        lines = [f"f32 {op} {a:x} {b:x}" for op in ("mul", "add") for a, b in pairs]
        run = subprocess.run([self.driver], input="\n".join(lines) + "\n", text=True,
                             capture_output=True, check=True, timeout=300)
        got = run.stdout.split()
        self.assertEqual(len(got), len(lines))
        ours = [o.f32_times(a, b) for a, b in pairs] + [o.f32_plus(a, b) for a, b in pairs]
        mismatches = [(line, g) for line, g, w in zip(lines, got, ours) if g != f"{w:x}"]
        self.assertEqual(mismatches[:5], [])


class HostAcceleratorTest(unittest.TestCase):
    def test_host_float32_ops_match_transliteration(self):
        pairs = _differential_pairs()
        x = f32([a for a, _ in pairs])
        y = f32([b for _, b in pairs])
        with np.errstate(all="ignore"):
            for op, host in ((o.f32_times, np.multiply), (o.f32_plus, np.add)):
                got = o._canonical(bits_of(host(x, y)).copy()).tolist()
                want = [op(a, b) for a, b in pairs]
                self.assertEqual([p for p, g, w in zip(pairs, got, want) if g != w][:5], [])

    def test_expected_is_the_recurrence(self):
        for shape in [(1, 1, 1), SHAPE, (3, 2, 1), (1, 4, 3)]:
            for case in [*o.IEEE_CASES, "random:7", "bits:9"]:
                with self.subTest(shape=shape, case=case):
                    a, b = o.inputs(shape, case)
                    a0, b0 = a.copy(), b.copy()
                    c = o.expected(a, b)
                    ab, bb = bits_of(a), bits_of(b)
                    want = [[o.reference_cell(ab[i].tolist(), bb[:, j].tolist())
                             for j in range(b.shape[1])] for i in range(a.shape[0])]
                    self.assertEqual(bits_of(c).tolist(), want)
                    self.assertTrue(np.array_equal(bits_of(a), bits_of(a0)))
                    self.assertTrue(np.array_equal(bits_of(b), bits_of(b0)))

    def test_sampled_audit_on_large_shape(self):
        a, b = o.inputs((24, 40, 20), "cancel")
        self.assertGreater(a.shape[0] * a.shape[1] * b.shape[1], o.AUDIT_MACS)
        c = bits_of(o.expected(a, b))
        ab, bb = bits_of(a), bits_of(b)
        for i, j in [(5, 7), (47, 39), (30, 2)]:
            self.assertEqual(int(c[i, j]), o.reference_cell(ab[i].tolist(), bb[:, j].tolist()))

    def test_flushing_host_is_rejected(self):
        real = np.multiply

        def flushing(x, y, *args, **kwargs):
            r = real(x, y, *args, **kwargs)
            u = r.view(np.uint32)
            u[(u & np.uint32(0x7F800000)) == 0] &= np.uint32(0x80000000)
            return r

        a, b = o.inputs(SHAPE, "fast")
        with mock.patch.object(np, "multiply", flushing):
            with self.assertRaises(o.OracleError):
                o.expected(a, b)


class InputsTest(unittest.TestCase):
    def test_shapes_types_determinism(self):
        for case in [*o.IEEE_CASES, o.fresh_case(), o.fresh_case("bits")]:
            with self.subTest(case=case):
                a, b = o.inputs((2, 3, 5), case)
                self.assertEqual((a.shape, b.shape), ((4, 6), (6, 10)))
                for x in (a, b):
                    self.assertEqual(x.dtype, np.float32)
                    self.assertTrue(x.flags.c_contiguous)
                a2, b2 = o.inputs((2, 3, 5), case)
                self.assertTrue(np.array_equal(bits_of(a), bits_of(a2)))
                self.assertTrue(np.array_equal(bits_of(b), bits_of(b2)))

    def test_seeds_and_shapes_change_data(self):
        a1, _ = o.inputs(SHAPE, "random:1")
        a2, _ = o.inputs(SHAPE, "random:2")
        a3, _ = o.inputs((2, 3, 3), "random:1")
        self.assertFalse(np.array_equal(bits_of(a1), bits_of(a2)))
        self.assertFalse(np.array_equal(bits_of(a1), bits_of(a3)))

    def test_rejects_bad_arguments(self):
        for shape, case in [
            (SHAPE, "nope"), (SHAPE, "random:01"), (SHAPE, "random:-1"), (SHAPE, "random:"),
            (SHAPE, "ieee:1"),
            ((2, 3), "fast"), ((2, 0, 2), "fast"), ([2, 3, 2], "fast"), ((2, 3.0, 2), "fast"),
            ((True, 3, 2), "fast"),
        ]:
            with self.subTest(shape=shape, case=case), self.assertRaises(ValueError):
                o.inputs(shape, case)

    def test_special_inputs_include_noncanonical_nans(self):
        a, b = o.inputs(SHAPE, "special")
        nans = {int(x) for x in bits_of(a).ravel() if x & 0x7FFFFFFF > INF}
        self.assertIn(0xFFC00001, nans)  # negative quiet NaN
        self.assertIn(0x7F800001, nans)  # signalling NaN
        c = bits_of(o.expected(a, b))
        self.assertEqual({int(x) for x in c.ravel() if x & 0x7FFFFFFF > INF}, {NAN})

    def test_reference_accepts_numpy_integers(self):
        a, b = o.inputs(SHAPE, "random:3")
        ab, bb = bits_of(a), bits_of(b)
        c = bits_of(o.expected(a, b))
        self.assertEqual(o.reference_cell(ab[1], bb[:, 2]), int(c[1, 2]))
        self.assertEqual(o.f32_times(ab[0, 0], np.int64(bb[0, 0])),
                         o.f32_times(int(ab[0, 0]), int(bb[0, 0])))


class WitnessTest(unittest.TestCase):
    """Historical IEEE witnesses against the bit-exact comparator."""

    def outputs(self, case, shape=SHAPE):
        a, b = o.inputs(shape, case)
        return a, b, o.expected(a, b)

    def test_fast_witness_cells(self):
        _, _, c = self.outputs("fast")
        diag = [int(bits_of(c)[d, d]) for d in range(4)]
        # split rounding +0, all -0 products give +0, tie then cancel +0, 2^24
        self.assertEqual(diag, [0, 0, 0, 0x4B800000])

    def test_fast_is_well_conditioned_and_finite(self):
        a, b, c = self.outputs("fast", (4, 5, 4))
        self.assertTrue(np.isfinite(c).all())
        for x in (a, b):
            mag = np.abs(x[x != 0])
            self.assertTrue(((mag >= 1) & (mag <= 2.0**24)).all())

    def test_ieee_cases_cover_special_results(self):
        seen = set()
        for case in o.IEEE_CASES:
            u = bits_of(self.outputs(case)[2]).ravel().tolist()
            for x in u:
                if x == NAN:
                    seen.add("nan")
                elif x & 0x7FFFFFFF == INF:
                    seen.add("inf")
                elif x == 0:
                    seen.add("+0")
                elif x & 0x7F800000 == 0:
                    seen.add("subnormal")
                elif x == MAX:
                    seen.add("max")
            self.assertNotIn(0x80000000, u, case)  # s[0] = +0 rules out -0 results
        self.assertEqual(seen, {"nan", "inf", "+0", "subnormal", "max"})

    def test_mutants_rejected(self):
        catches = {}
        for case in o.IEEE_CASES:
            a, b, c = self.outputs(case)
            for name, run in MUTANTS.items():
                if not o.compare(run(a, b), c)["ok"]:
                    catches.setdefault(name, set()).add(case)
        self.assertEqual(set(catches), set(MUTANTS))
        for name in ("fused", "reversed", "exact_then_round", "first_product_init",
                     "split_k", "truncating"):
            self.assertIn("fast", catches[name], name)
        self.assertIn("subnormal", catches["ftz_daz"])
        self.assertIn("overflow", catches["saturating"])

    def test_fast_rejects_rounding_mutants_at_minimal_k(self):
        a, b, c = self.outputs("fast", (1, 1, 1))
        for name in ("fused", "first_product_init"):
            self.assertFalse(o.compare(MUTANTS[name](a, b), c)["ok"], name)

    def test_fast_rejects_transposed_and_wrong_index(self):
        a, b, c = self.outputs("fast", (2, 2, 2))
        self.assertFalse(o.compare(o.expected(a, b.T.copy()), c)["ok"])
        wrong = MUTANTS["reversed"]  # same values, wrong k pairing order
        self.assertFalse(o.compare(wrong(a, b), c)["ok"])
        shifted = b.copy()
        shifted[[0, 1]] = shifted[[1, 0]]
        self.assertFalse(o.compare(o.expected(a, shifted), c)["ok"])


class CompareTest(unittest.TestCase):
    """Historical bit-exact comparator."""

    def check(self, actual, want):
        r = o.compare(f32([actual]), f32([want]))
        json.dumps(r, allow_nan=False)
        return r

    def test_only_nan_payload_is_free(self):
        for x in (NAN, 0x7FC00001, 0x7FC12345, 0x7FFFFFFF):
            self.assertTrue(self.check([x], [NAN])["ok"], hex(x))
        # sign and quiet bit are not payload
        for x in (0xFFC00000, 0xFFFFFFFF, 0x7F800001, 0x7FBFFFFF, 0xFF800001):
            r = self.check([x], [NAN])
            self.assertFalse(r["ok"], hex(x))
            self.assertEqual(r["kinds"], {"nan_sign_or_quiet": 1})
            self.assertNotIn("ulps", r["errors"][0])

    def test_nan_never_replaces_a_number(self):
        r = self.check([NAN, 0], [0, NAN])
        self.assertFalse(r["ok"])
        self.assertEqual(r["kinds"], {"nan_for_number": 1, "number_for_nan": 1})
        self.assertIsNone(r["max_ulps"])

    def test_signed_zero_infinity_and_ulps(self):
        r = self.check([0x80000000, MAX, 0x3F800001, 0x00000002, 0x3F800000],
                       [0x00000000, INF, 0x3F800000, 0x80000001, 0x3F800000])
        self.assertFalse(r["ok"])
        self.assertEqual(r["mismatches"], 4)
        self.assertEqual(r["kinds"], {"signed_zero": 1, "infinity": 1, "value": 2})
        self.assertEqual([e["ulps"] for e in r["errors"]], [0, 1, 1, 3])
        self.assertEqual(r["max_ulps"], 3)
        e = r["errors"][1]
        self.assertEqual((e["row"], e["col"], e["want"], e["actual"]), (0, 1, "0x7f800000", "0x7f7fffff"))
        self.assertEqual((r["errors"][0]["want_value"], r["errors"][0]["actual_value"]), ("0.0", "-0.0"))

    def test_bounded_errors(self):
        want = np.zeros((40, 40), np.float32)
        r = o.compare(np.ones_like(want), want)
        self.assertEqual((r["mismatches"], len(r["errors"]), r["truncated"]), (1600, o.MAX_ERRORS, True))
        self.assertEqual([(e["row"], e["col"]) for e in r["errors"][:2]], [(0, 0), (0, 1)])
        self.assertLess(len(json.dumps(r, allow_nan=False)), 8192)

    def test_structural_errors(self):
        want = np.zeros((2, 2), np.float32)
        for bad in (np.zeros((2, 2)), np.zeros((2, 3), np.float32), None, [[0.0, 0.0], [0.0, 0.0]]):
            r = o.compare(bad, want)
            json.dumps(r, allow_nan=False)
            self.assertFalse(r["ok"])
            self.assertIsNone(r["mismatches"])
            self.assertIn("error", r)

    def test_accepts_strided_actual(self):
        a, b = o.inputs(SHAPE, "special")
        c = o.expected(a, b)
        r = o.compare(np.asfortranarray(c), c)
        self.assertTrue(r["ok"])
        self.assertEqual(r["policy"], o.IEEE_POLICY)


class TimingInputsTest(unittest.TestCase):
    def test_device_oracle_exports_removed(self):
        for name in ("POLICY", "FINAL_CASES", "final_case", "check"):
            self.assertFalse(hasattr(o, name), name)

    def test_timing_inputs_shapes_determinism_and_roles(self):
        abi = GridABI(
            width=3,
            height=2,
            fields=(
                FieldSpec("a", 5, role="input"),
                FieldSpec("b", 4, role="inout"),
                FieldSpec("c_zero", 3, role="output", zero_init=True),
                FieldSpec("c_raw", 6, role="output", zero_init=False),
            ),
        )
        first = timing_inputs(abi)
        second = timing_inputs(abi)
        self.assertEqual(set(first), {"a", "b", "c_zero"})
        self.assertNotIn("c_raw", first)
        self.assertEqual(first["a"].shape, (2, 3, 5))
        self.assertEqual(first["b"].shape, (2, 3, 4))
        self.assertEqual(first["c_zero"].shape, (2, 3, 3))
        for name, arr in first.items():
            self.assertEqual(arr.dtype, np.uint32, name)
            self.assertTrue(arr.flags.c_contiguous, name)
            self.assertTrue(np.array_equal(arr, second[name]), name)
        for name in ("a", "b"):
            vals = first[name].view(np.float32)
            self.assertTrue(np.isfinite(vals).all(), name)
            self.assertTrue(((vals >= 1.0) & (vals < 2.0)).all(), name)
        self.assertTrue((first["c_zero"] == np.uint32(0)).all())


if __name__ == "__main__":
    unittest.main()
