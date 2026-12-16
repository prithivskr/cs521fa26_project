"""Historical IEEE f32 reference arithmetic for matmul control and witness diagnostics.

This module is used solely for matmul control diagnostics and concrete witness
execution in ``witness.py``; it is NOT device-output validation.  The sole
correctness guarantee of an accepted kernel is its formal Rocq refinement proof
of ``Matmul.valid`` over exact reals.

For every cell the historical reference is the split-rounding recurrence

    s[0] = +0.0f;  s[k+1] = Plus(s[k], Times(A[i,k], B[k,j]));  C[i,j] = s[K]

where ``Times`` and ``Plus`` are ``ReferenceArithmetic.binary_reference`` of
``verif/SpadaArithmetic.v`` on F32 atoms.  ``f32_times``/``f32_plus`` below are
a line-by-line transliteration of that Rocq code on unbounded Python integers
(no host float is involved).  The tests check the transliteration bit-for-bit
against the extracted Rocq function.

``expected`` evaluates the recurrence with separate float32 ``numpy.multiply``
and ``numpy.add`` vector operations, one k step at a time, then replaces every
NaN by the reference's canonical ``0x7fc00000``.  That host path is only an
accelerator: each call first probes the host's float32 multiply/add against the
transliteration on special operands (catching flush-to-zero and similar modes),
then recomputes the whole result exactly when it is small and a bounded sample
of cells (diagonal first, where the planted witnesses live) otherwise.  Any
disagreement raises :class:`OracleError`; the diagnostic path never answers
with an unchecked host result.

Historical comparison policy (``compare``): result bits must be
identical except for NaN payloads.  Following IEEE 754 interchange formats, the
sign bit and the quiet/signalling bit (fraction bit 22) are not payload: a NaN
matches a NaN with the same sign and quiet bit, so the reference's
``0x7fc00000`` is matched exactly by ``0x7fc00000..0x7fffffff``.  Signed zeros
are distinct, subnormals and infinities count, and a NaN is never accepted in
place of a non-NaN.
"""

from __future__ import annotations

import hashlib
import operator
import re
import secrets

import numpy as np

__all__ = [
    "IEEE_CASES",
    "IEEE_POLICY",
    "MAX_ERRORS",
    "NAN_BITS",
    "OracleError",
    "compare",
    "expected",
    "f32_plus",
    "f32_times",
    "fresh_case",
    "inputs",
    "reference_cell",
]

# ---------------------------------------------------------------------------
# ReferenceArithmetic, specialised to t = F32 (bits 32, exponent 8, fraction 23)

_BITS = 32
_EXP = 8
_FRAC = 23
_BIAS = 2 ** (_EXP - 1) - 1
_EXP_MASK = 2**_EXP - 1
_FRAC_MASK = 2**_FRAC - 1
_SIGN = 2 ** (_BITS - 1)

NAN_BITS = _EXP_MASK * 2**_FRAC + 2 ** (_FRAC - 1)  # nan_bits F32 = 0x7fc00000

# fp := NaN payload | Infinity negative | Finite negative mantissa exponent
_NAN, _INF, _FIN = 0, 1, 2


def _sign_bit(s: bool) -> int:
    return _SIGN if s else 0


def _inf_bits(s: bool) -> int:
    return _sign_bit(s) + _EXP_MASK * 2**_FRAC


def _decode(raw: int) -> tuple:
    raw = operator.index(raw) % 2**_BITS  # accepts numpy integer scalars
    s = bool((raw >> (_BITS - 1)) & 1)
    f = raw & _FRAC_MASK
    e = (raw >> _FRAC) & _EXP_MASK
    if e == _EXP_MASK:
        return (_INF, s) if f == 0 else (_NAN, raw)
    return (_FIN, s, f if e == 0 else 2**_FRAC + f, (1 if e == 0 else e) - _BIAS - _FRAC)


def _round_div(n: int, d: int) -> int:
    q, r = n // d, n % d
    return q + 1 if d < 2 * r or (2 * r == d and q % 2 == 1) else q


def _log2(z: int) -> int:  # Z.log2, non-positive arguments map to 0
    return z.bit_length() - 1 if z > 0 else 0


def _ratio_log2(n: int, d: int) -> int:
    k = _log2(n) - _log2(d)
    below = n < (d << k) if k >= 0 else (n << -k) < d
    return k - 1 if below else k


def _round_ratio(s: bool, n: int, d: int, e: int) -> int:
    if n == 0:
        return _sign_bit(s)
    f = _FRAC
    unit = max(1 - _BIAS - f, _ratio_log2(n, d) + e - f)
    shift = e - unit
    q = _round_div(n << shift, d) if shift >= 0 else _round_div(n, d << -shift)
    if 2 ** (f + 1) <= q:
        q, unit = q // 2, unit + 1
    ef = 0 if q < 2**f else unit + f + _BIAS
    if _EXP_MASK <= ef:
        return _inf_bits(s)
    return _sign_bit(s) + ef * 2**f + (q if ef == 0 else q - 2**f)


def _encode(x: tuple) -> int:
    if x[0] == _NAN:
        return NAN_BITS
    if x[0] == _INF:
        return _inf_bits(x[1])
    return _round_ratio(x[1], x[2], 1, x[3])


def _signed_mantissa(s: bool, m: int) -> int:
    return -m if s else m


def _fp_add(a: tuple, b: tuple) -> tuple:
    if a[0] == _NAN:
        return a
    if b[0] == _NAN:
        return b
    if a[0] == _INF and b[0] == _INF:
        return a if a[1] == b[1] else (_NAN, 0)
    if a[0] == _INF:
        return a
    if b[0] == _INF:
        return b
    _, sa, ma, ea = a
    _, sb, mb, eb = b
    e = min(ea, eb)
    z = _signed_mantissa(sa, ma << (ea - e)) + _signed_mantissa(sb, mb << (eb - e))
    return (_FIN, (sa and sb) if z == 0 else z < 0, abs(z), e)


def _fp_mul(a: tuple, b: tuple) -> tuple:
    if a[0] == _NAN:
        return a
    if b[0] == _NAN:
        return b
    if a[0] == _INF and b[0] == _INF:
        return (_INF, a[1] != b[1])
    if a[0] == _INF or b[0] == _INF:
        inf, fin = (a, b) if a[0] == _INF else (b, a)
        return (_NAN, 0) if fin[2] == 0 else (_INF, inf[1] != fin[1])
    _, sa, ma, ea = a
    _, sb, mb, eb = b
    return (_FIN, sa != sb, ma * mb, ea + eb)


def _cast(raw: int) -> int:
    # cast F32 of an F32 atom: encode (decode raw); promote F32 F32 = F32.
    return _encode(_decode(raw))


def f32_times(a: int, b: int) -> int:
    """``binary_reference Times (Atom F32 a) (Atom F32 b)`` as result bits."""
    return _encode(_fp_mul(_decode(_cast(a)), _decode(_cast(b))))


def f32_plus(a: int, b: int) -> int:
    """``binary_reference Plus (Atom F32 a) (Atom F32 b)`` as result bits."""
    return _encode(_fp_add(_decode(_cast(a)), _decode(_cast(b))))


def reference_cell(row_bits, col_bits) -> int:
    """The job recurrence for one cell, on raw f32 bit patterns."""
    s = 0  # +0.0f
    for x, y in zip(row_bits, col_bits, strict=True):
        s = f32_plus(s, f32_times(x, y))
    return s


# ---------------------------------------------------------------------------
# Exact result, accelerated by host float32 vector arithmetic and audited.


class OracleError(RuntimeError):
    """The host float32 path disagreed with the reference arithmetic."""


AUDIT_MACS = 32768  # exact multiply-adds recomputed per expected() call

_PROBE_VALUES = (
    0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x00000003, 0x007FFFFF,
    0x80800000, 0x00800000, 0x3F800000, 0xBF800000, 0x3F800001, 0xBF7FFFFF,
    0x33800000, 0x4B800000, 0x1F800000, 0x5F800000, 0x1A000001, 0x7F7FFFFF,
    0xFF7FFFFF, 0x7F000000, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00001,
    0x7F800001,
)


def _probe_pairs() -> tuple[np.ndarray, np.ndarray]:
    vals = np.array(_PROBE_VALUES, dtype=np.uint32)
    x = np.repeat(vals, vals.size)
    y = np.tile(vals, vals.size)
    rng = np.random.PCG64(5211)
    r = (rng.random_raw((4, 512)) >> np.uint64(32)).astype(np.uint32)
    keep = np.uint32(0x807FFFFF)  # sign and fraction
    near1 = (r & keep) | np.uint32(126 << _FRAC)  # magnitude in [1/2, 1)
    tiny = (r & keep) | np.uint32(63 << _FRAC)  # [2^-64, 2^-63): products underflow
    sub = r & keep  # subnormal operands
    return (
        np.concatenate([x, r[0], near1[0], tiny[0], sub[0], near1[1]]),
        np.concatenate([y, r[1], near1[1], tiny[1], near1[2], tiny[2]]),
    )


_PROBE_X, _PROBE_Y = _probe_pairs()
_PROBE_X_LIST = _PROBE_X.tolist()
_PROBE_Y_LIST = _PROBE_Y.tolist()
_PROBE_TIMES = np.array([f32_times(a, b) for a, b in zip(_PROBE_X_LIST, _PROBE_Y_LIST)], dtype=np.uint32)
_PROBE_PLUS = np.array([f32_plus(a, b) for a, b in zip(_PROBE_X_LIST, _PROBE_Y_LIST)], dtype=np.uint32)


def _canonical(bits: np.ndarray) -> np.ndarray:
    """Replace every NaN pattern by NAN_BITS, in place; returns ``bits``."""
    bits[(bits & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)] = np.uint32(NAN_BITS)
    return bits


def _probe_host() -> None:
    x = _PROBE_X.view(np.float32)
    y = _PROBE_Y.view(np.float32)
    with np.errstate(all="ignore"):
        for name, got, want in (
            ("multiply", np.multiply(x, y), _PROBE_TIMES),
            ("add", np.add(x, y), _PROBE_PLUS),
        ):
            bits = _canonical(got.view(np.uint32))
            bad = np.flatnonzero(bits != want)
            if bad.size:
                k = int(bad[0])
                raise OracleError(
                    f"host float32 {name} disagrees with ReferenceArithmetic on "
                    f"{_PROBE_X_LIST[k]:#010x}, {_PROBE_Y_LIST[k]:#010x}: "
                    f"host {int(bits[k]):#010x}, reference {int(want[k]):#010x}"
                )


def _audit_cells(m: int, n: int, k: int) -> np.ndarray:
    budget = max(1, AUDIT_MACS // max(k, 1))
    if m * n <= budget:
        return np.arange(m * n)
    diagonal = np.arange(min(m, n, budget // 2)) * (n + 1)
    spread = np.linspace(0, m * n - 1, budget - diagonal.size).astype(np.int64)
    return np.unique(np.concatenate([diagonal, spread]))


def _check_matrices(a, b) -> None:
    for name, x in (("a", a), ("b", b)):
        if not isinstance(x, np.ndarray) or x.dtype != np.float32 or x.ndim != 2:
            raise ValueError(f"{name} must be a 2-D float32 numpy array")
    if a.shape[1] != b.shape[0]:
        raise ValueError(f"inner dimensions differ: a {a.shape}, b {b.shape}")


def expected(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Reference C (row-major float32, M x N) for global A (M x K) and B (K x N).

    NaN cells are exactly ``NAN_BITS``. Inputs are not modified.
    """
    _check_matrices(a, b)
    _probe_host()
    m, kk = a.shape
    n = b.shape[1]
    s = np.zeros((m, n), dtype=np.float32)  # +0.0f
    p = np.empty_like(s)
    with np.errstate(all="ignore"):
        for k in range(kk):
            np.multiply(a[:, k, None], b[None, k, :], out=p)
            np.add(s, p, out=s)
    bits = _canonical(s.view(np.uint32))

    a_bits = a.view(np.uint32)
    b_bits = b.view(np.uint32)
    for flat in _audit_cells(m, n, kk).tolist():
        i, j = divmod(flat, n)
        want = reference_cell(a_bits[i].tolist(), b_bits[:, j].tolist())
        if int(bits[i, j]) != want:
            raise OracleError(
                f"host float32 recurrence disagrees with ReferenceArithmetic at "
                f"C[{i},{j}]: host {int(bits[i, j]):#010x}, reference {want:#010x}"
            )
    return s


# ---------------------------------------------------------------------------
# Historical IEEE diagnostic input cases

IEEE_CASES: tuple[str, ...] = (
    "fast",
    "cancel",
    "subnormal",
    "overflow",
    "special",
    "random:1",
    "bits:2",
)

_SEEDED = re.compile(r"(random|bits):(0|[1-9][0-9]*)")


def fresh_case(kind: str = "random") -> str:
    """A new ``<kind>:<seed>`` diagnostic case from a fresh 64-bit seed.

    Supported families are ``random`` (finite normals) and ``bits`` (arbitrary
    32-bit patterns, NaNs and infinities included).
    """
    if kind not in ("random", "bits"):
        raise ValueError(f"unknown seeded case kind {kind!r}")
    return f"{kind}:{secrets.randbits(64)}"


def _f32(x: float) -> int:
    v = np.float32(x)
    if float(v) != x:
        raise AssertionError(f"{x!r} is not an f32 value")
    return int(v.view(np.uint32))


_MAX = 0x7F7FFFFF
_NMAX = 0xFF7FFFFF
_ONE = _f32(1.0)


def _witness(row: list[float], col: list[float]) -> tuple[list[int], list[int]]:
    return [_f32(x) for x in row], [_f32(y) for y in col]


# (row, col) pairs: A[i, off:off+L], B[off:off+L, j] with zeros elsewhere.
_FAST_WITNESSES = (
    # Split rounding gives +0; one fused rounding gives 2^-24.
    _witness([-1.0, 1 + 2**-12], [1 + 2**-11, 1 + 2**-12]),
    None,  # column of -0, so all products are -0: +0 (not -0) because s[0] = +0
    # Ties to even then cancel: +0; reversed/reassociated order gives 1.
    _witness([1.0, 1.0, -1.0], [2.0**24, 1.0, 2.0**24]),
    # Two absorbed ties: 2^24; any wider accumulator gives 2^24 + 2.
    _witness([1.0, 1.0, 1.0], [2.0**24, 1.0, 1.0]),
)
_OVERFLOW_WITNESSES = (
    # MAX + half ulp ties to even, which is 2^128: +inf (saturation gives MAX).
    ([_MAX, _ONE], [_ONE, _f32(2.0**103)]),
    # Just below the tie: MAX.
    ([_MAX, _ONE], [_ONE, _f32(2.0**102)]),
    # Sequential order overflows first: +inf; reversed order gives MAX.
    ([_MAX, _MAX, _NMAX], [_ONE, _ONE, _ONE]),
    # Product overflow is not undone by a later finite term: +inf.
    ([_f32(2.0**100), _f32(-1.0)], [_f32(2.0**100), _MAX]),
)
_SUBNORMAL_WITNESSES = (
    # 2^-150 ties to 0, 3*2^-150 ties to 2^-148 (even): sum 2^-148.
    _witness([2.0**-75, 3 * 2.0**-75], [2.0**-75, 2.0**-75]),
    # Subnormal operand times 2^100 is normal: 2^-49 (DAZ gives 0).
    _witness([2.0**-149, 2.0**-140], [2.0**100, 2.0**100]),
)
# Non-canonical first: -qNaN, +sNaN, -sNaN, +qNaN payload, canonical.
_NAN_INPUTS = (0xFFC00001, 0x7F800001, 0xFFBFFFFF, 0x7FE5A5A5, 0x7FC00000)


def _plant(a: np.ndarray, b: np.ndarray, witnesses) -> None:
    """Make diagonal cell (d, d) exactly witness ``d``.

    Column d becomes zero outside the witness segment, so its other products
    are +0; row d keeps its data outside the segment, so the other cells of
    row d and column d still mix witness and case data.
    """
    m, k = a.shape
    n = b.shape[1]
    fitting = [w for w in witnesses if w is None or len(w[0]) <= k]
    for d in range(min(m, n)):
        w = fitting[d % len(fitting)]
        if w is None:
            b[:, d] = _SIGN
            continue
        b[:, d] = 0
        row, col = w
        off = (7 * d) % (k - len(row) + 1)
        a[d, off : off + len(row)] = row
        b[off : off + len(col), d] = col


class _Gen:
    def __init__(self, case: str, shape: tuple[int, int, int]):
        key = f"agentic-oracle/v1|{case}|{shape[0]},{shape[1]},{shape[2]}"
        self.rng = np.random.PCG64(int.from_bytes(hashlib.sha256(key.encode()).digest(), "big"))

    def raw(self, shape) -> np.ndarray:
        return self.rng.random_raw(int(np.prod(shape))).reshape(shape)

    def bits(self, shape) -> np.ndarray:
        return (self.raw(shape) >> np.uint64(32)).astype(np.uint32)

    def floats(self, shape, emin: int, emax: int, signed: bool = True) -> np.ndarray:
        """Random sign, unbiased exponent in [emin, emax], full random fraction."""
        r = self.raw(shape)
        frac = (r & np.uint64(_FRAC_MASK)).astype(np.uint32)
        sign = ((r >> np.uint64(23)) & np.uint64(1)).astype(np.uint32) << np.uint32(31)
        exp = ((r >> np.uint64(32)) % np.uint64(emax - emin + 1)).astype(np.int64) + emin + _BIAS
        out = (exp.astype(np.uint32) << np.uint32(_FRAC)) | frac
        return out | sign if signed else out

    def subnormals(self, shape) -> np.ndarray:
        r = self.raw(shape)
        frac = (r & np.uint64(_FRAC_MASK)).astype(np.uint32)
        frac[frac == 0] = 1
        return frac | ((r >> np.uint64(40)) & np.uint64(1)).astype(np.uint32) << np.uint32(31)


def _case_fast(g: _Gen, m: int, k: int, n: int):
    a = g.floats((m, k), 0, 0, signed=False)  # [1, 2), no cancellation
    b = g.floats((k, n), 0, 0, signed=False)
    _plant(a, b, _FAST_WITNESSES)
    return a, b


def _case_random(g: _Gen, m: int, k: int, n: int):
    return g.floats((m, k), -6, 6), g.floats((k, n), -6, 6)


def _case_bits(g: _Gen, m: int, k: int, n: int):
    return g.bits((m, k)), g.bits((k, n))


def _case_cancel(g: _Gen, m: int, k: int, n: int):
    # Products come in pairs u*v - u'*v' with u' ~ u and v' ~ v a few ulps
    # apart, so each result is dominated by product rounding errors.
    a = g.floats((m, k), -2, 2)
    b = g.floats((k, n), -2, 2)
    da = (g.bits((m, k // 2)) % np.uint32(7)).astype(np.int64) - 3
    db = (g.bits((k // 2, n)) % np.uint32(7)).astype(np.int64) - 3
    a[:, 1::2] = ((a[:, 0::2].astype(np.int64) + da) ^ _SIGN).astype(np.uint32)
    b[1::2, :] = (b[0::2, :].astype(np.int64) + db).astype(np.uint32)
    _plant(a, b, [w for w in _FAST_WITNESSES if w is not None])
    return a, b


def _case_subnormal(g: _Gen, m: int, k: int, n: int):
    # Rows alternate tiny normals / subnormals; columns tiny normals / large.
    # Tiny x tiny products lie in [2^-150, 2^-134): mostly subnormal sums.
    a = g.floats((m, k), -75, -68)
    a[1::2, :] = g.subnormals((m // 2, k))
    b = g.floats((k, n), -75, -68)
    b[:, 1::2] = g.floats((k, n // 2), 90, 120)
    for d, (row, col) in enumerate(_SUBNORMAL_WITNESSES[: min(m, n) // 2]):
        # Cell (2d, 2d) pairs a tiny-normal row with a tiny-normal column.
        a[2 * d, :] = 0
        b[:, 2 * d] = 0
        a[2 * d, : len(row)] = row
        b[: len(col), 2 * d] = col
    return a, b


def _case_overflow(g: _Gen, m: int, k: int, n: int):
    a = g.floats((m, k), 56, 68)
    b = g.floats((k, n), 56, 68)
    _plant(a, b, _OVERFLOW_WITNESSES)
    return a, b


def _case_special(g: _Gen, m: int, k: int, n: int):
    a = g.floats((m, k), -2, 2)
    b = g.floats((k, n), -2, 2)
    for i in range(m):
        kind = i % 4
        if kind == 0:
            a[i, 0] = _SIGN  # -0
            a[i, k - 1] = 0
        elif kind == 1:
            a[i, 1] = _inf_bits(False)
        elif kind == 2:  # two NaNs per row, so the 4-row debug shape has both
            t = 2 * (i // 4)
            a[i, 0] = _NAN_INPUTS[t % len(_NAN_INPUTS)]
            a[i, k - 1] = _NAN_INPUTS[(t + 1) % len(_NAN_INPUTS)]
        else:
            a[i, :] = _SIGN
    for j in range(n):
        kind = j % 4
        if kind == 0:
            b[k - 1, j] = _MAX if j % 8 == 0 else _NMAX
        elif kind == 1:
            b[1, j] = 0  # +0 against row kind 1's +inf: NaN
        elif kind == 2:
            b[0, j] = _inf_bits(True)
        else:
            b[:, j] = 1  # smallest subnormal
            b[0, j] = 0x80000001
    return a, b


_CASES = {
    "fast": _case_fast,
    "cancel": _case_cancel,
    "subnormal": _case_subnormal,
    "overflow": _case_overflow,
    "special": _case_special,
}
_SEEDED_CASES = {"random": _case_random, "bits": _case_bits}


def inputs(shape: tuple[int, int, int], case: str) -> tuple[np.ndarray, np.ndarray]:
    """Global row-major float32 A (2mt x 2kt) and B (2kt x 2nt) for ``case``.

    ``case`` is one of the named IEEE diagnostic cases or ``random:<seed>`` /
    ``bits:<seed>`` with a canonical decimal seed. Output is a deterministic
    function of ``(shape, case)``.
    """
    if (
        not isinstance(shape, tuple)
        or len(shape) != 3
        or not all(type(x) is int and x > 0 for x in shape)
    ):
        raise ValueError(f"shape must be a tuple of three positive ints, got {shape!r}")
    seeded = _SEEDED.fullmatch(case) if isinstance(case, str) else None
    if seeded:
        build = _SEEDED_CASES[seeded.group(1)]
    elif case in _CASES:
        build = _CASES[case]
    else:
        raise ValueError(f"unknown case {case!r}")
    mt, kt, nt = shape
    a, b = build(_Gen(case, shape), 2 * mt, 2 * kt, 2 * nt)
    return (
        np.ascontiguousarray(a, dtype=np.uint32).view(np.float32),
        np.ascontiguousarray(b, dtype=np.uint32).view(np.float32),
    )


# ---------------------------------------------------------------------------
# Historical IEEE comparison (bit-exact against ``expected``)

MAX_ERRORS = 16

IEEE_POLICY = {
    "name": "ieee-f32-split-rounding-bits",
    "version": 1,
    "historical": True,
    "reference": "split-rounding f32 recurrence s[0] = +0, s[k+1] = Plus(s[k], Times(A[i,k], B[k,j]))",
    "rule": "identical bits except NaN payload; NaN sign and quiet bit must agree",
}


def _ordered(bits: np.ndarray) -> np.ndarray:
    """Monotone integer image of non-NaN f32 bits; +0 and -0 both map to 0."""
    x = bits.astype(np.int64)
    return np.where(x >= _SIGN, _SIGN - x, x)


def _show(bits: int) -> str:
    return str(np.uint32(bits).view(np.float32))


def compare(actual: np.ndarray, want: np.ndarray) -> dict:
    """Historical diagnostic: compare a C bit-exactly with ``expected``'s result.

    Used only for matmul witness/control diagnostics. Returns a JSON-serialisable
    dict: ``ok``, ``policy`` (``IEEE_POLICY``), ``cells``, ``mismatches``,
    ``kinds`` (count per mismatch kind), ``max_ulps`` (over non-NaN mismatches,
    or null), ``errors`` (first ``MAX_ERRORS`` mismatches in row-major order)
    and ``truncated``. A missing/ill-typed/ill-shaped result gives ``ok`` false
    with an ``error`` message and ``mismatches`` null.
    """
    if not isinstance(want, np.ndarray) or want.dtype != np.float32 or want.ndim != 2:
        raise ValueError("want must be a 2-D float32 numpy array")
    cells = int(want.size)
    if not isinstance(actual, np.ndarray) or actual.dtype != np.float32 or actual.shape != want.shape:
        got = (
            f"{actual.dtype} array of shape {list(actual.shape)}"
            if isinstance(actual, np.ndarray)
            else type(actual).__name__
        )
        return {
            "ok": False,
            "policy": IEEE_POLICY,
            "error": f"expected float32 array of shape {list(want.shape)}, got {got}",
            "cells": cells,
            "mismatches": None,
            "kinds": {},
            "max_ulps": None,
            "errors": [],
            "truncated": False,
        }
    ab = actual.view(np.uint32)
    wb = want.view(np.uint32)
    mag_a = ab & np.uint32(0x7FFFFFFF)
    mag_w = wb & np.uint32(0x7FFFFFFF)
    inf = np.uint32(0x7F800000)
    an = mag_a > inf
    wn = mag_w > inf
    both_nan = an & wn
    # NaN payload = fraction bits 0..21; sign and quiet bit must agree.
    nan_head_differs = ((ab ^ wb) & np.uint32(0xFFC00000)) != 0
    bad = (ab != wb) & ~(both_nan & ~nan_head_differs)
    numeric = bad & ~an & ~wn
    kind_masks = {
        "nan_for_number": an & ~wn,
        "number_for_nan": wn & ~an,
        "nan_sign_or_quiet": both_nan & nan_head_differs,
        "signed_zero": numeric & (mag_a == 0) & (mag_w == 0),
        "infinity": numeric & ((mag_a == inf) | (mag_w == inf)),
    }
    kind_masks["value"] = numeric & ~kind_masks["signed_zero"] & ~kind_masks["infinity"]
    kinds = {k: int(v.sum()) for k, v in kind_masks.items() if v.any()}
    ulps = np.abs(_ordered(ab) - _ordered(wb))
    flat = np.flatnonzero(bad)
    errors = []
    for idx in flat[:MAX_ERRORS].tolist():
        i, j = divmod(idx, want.shape[1])
        x, y = int(ab[i, j]), int(wb[i, j])
        entry = {
            "row": i,
            "col": j,
            "kind": next(k for k, v in kind_masks.items() if v[i, j]),
            "want": f"{y:#010x}",
            "actual": f"{x:#010x}",
            "want_value": _show(y),
            "actual_value": _show(x),
        }
        if numeric[i, j]:
            entry["ulps"] = int(ulps[i, j])
        errors.append(entry)
    return {
        "ok": flat.size == 0,
        "policy": IEEE_POLICY,
        "cells": cells,
        "mismatches": int(flat.size),
        "kinds": kinds,
        "max_ulps": int(ulps[numeric].max()) if numeric.any() else None,
        "errors": errors,
        "truncated": flat.size > MAX_ERRORS,
    }
