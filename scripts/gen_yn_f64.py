# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.4.1", "python-flint==0.9.0"]
# ///
"""Generate or check the binary64 tables and the test fixture of Y_n(x) (integer n >= 2).

Run with `uv run scripts/gen_yn_f64.py --check` to check the committed outputs.

Mathematical sources (all tables are generated here, independently of any library code):

* Debye's expansions (DLMF 10.19.3 for x < n, 10.19.6 for x > n) with the polynomials U_k of
  DLMF 10.41.10 in exact rational arithmetic. With s = sqrt(|x^2 - n^2|), p = n/s, and
  U_k(p) = sum_j c_kj p^(k+2j):
  - x > n: Y_n(x) = sqrt(2/(pi s)) (E sin xi + F cos xi), xi = s - n atan(s/n) - pi/4,
    E = sum_(k even) (-1)^(k/2) P_k / s^k, F = sum_(k odd) (-1)^((k+1)/2) P_k / s^k,
    P_k = sum_j c_kj (-p^2)^j; for p > 1 the same terms are written as
    (n^2/s^3)^k sum_i c_k(k-i) (-1)^(k-i) z^i with z = s^2/n^2 < 1.
  - x < n: Y_n(x) = -sqrt(2/(pi s)) exp(n (atanh(s/n) - s/n)) (1 + sum_k (n^2/s^3)^k M_k(z)),
    M_k(z) = (-1)^k sum_i c_k(k-i) z^i.
  The tables keep TERMS terms; the routing in yn.rs uses them only where the first omitted term
  (bounded with absolute values of the coefficients) is below 2^-57.
* The uniform expansion in Airy functions (DLMF 10.20.4) with A_k, B_k from DLMF 10.20.10 and
  the coefficients u_k, v_k of DLMF 9.7.2. With q = 1 - z^2 (z = x/n),
  (2/3) zeta^(3/2) = atanh(sqrt(q)) - sqrt(q), so zeta = 2^(-2/3) q g(q)^(2/3) with
  g(q) = sum_k 3 q^k / (2k + 3), and zeta^(-3j/2) (3/2)^j = 3^j q^(-3j/2) g^(-j): A_k and
  B_k / 2^(1/3) are Laurent series in q with rational coefficients whose negative powers cancel
  (checked here exactly). The prefactor is (4 zeta / (1 - z^2))^(1/4) = 2^(1/3) g^(1/6).
* Bi and Bi' (DLMF 9.2) at the nodes of a Taylor table, from mpmath.
* Double-word tables: c - atan(c) and atanh(c) - c at c = i/256, -ln(ic) for a logarithm
  (as scripts/gen_kn_f64.py), and the bits of 1/(2 pi) for a Payne-Hanek reduction.
* Zeros of Y_n below min(X_HANKEL, start of Debye's region) + 1 (DLMF 10.21), from Arb
  (python-flint) by bisection and Newton's method, each checked with mpmath, with
  Y_n'(z) = Y_(n-1)(z) (DLMF 10.6.2). Above X_HANKEL, yn.rs computes Y_n next to its zeros at
  run time (Hankel's expansion of Y_0 and Y_1 and the recurrence, in two words).

The fixture holds Y_n(x) rounded from Arb at a precision raised until the radius is below 2^-80
of the value (or of the modulus next to zeros) for n <= 10^5; above, from the same expansions
evaluated by mpmath at 60 digits with more terms (Debye with 40, Airy with A_0..A_4,
B_0..B_4), checked by the three-term recurrence across n - 1, n, n + 1 and, where Arb is
fast, against Arb.
"""

import argparse
from fractions import Fraction as Fr
from functools import lru_cache
import math
from pathlib import Path
import platform
import random
import struct

import flint
from flint import arb, ctx
import mpmath as mp


ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "crates/tsci-specials/src/xsf/yn/tables.rs"
DATA = ROOT / "crates/tsci-specials/tests/data/yn_f64.csv"
TERMS = 16
# Routing constants, mirrored in yn.rs: Debye for x > n where (s - OSC_S0)^3 >= CUBE n^2, for
# x < n where (s + MONO_S0)^3 >= CUBE n^2.
OSC_S0 = 25.0
MONO_S0 = -10.0
CUBE = 86.0
# The recurrence (with refinement next to zeros) up to this order; above it the routing
# chooses between Debye's expansions and, in the transition region, the recurrence (below
# AIRY_MIN) or the Airy-type expansion.
RECURRENCE_MAX = 999
# Zeros are tabulated below X_HANKEL (+ 1); they are above n (DLMF 10.21.3), so only orders
# below X_HANKEL + 1 have any.
X_HANKEL = 40.0
ZERO_ORDERS = 40
AIRY_MIN = 1000
AIRY_DEGREE = 34
AIRY_K = 3
BI_T = 14.0
BI_STEP = 0.125
TABLE_STEP = 256
NEAR_RADIUS = 1.0 / 64.0


# ---------------------------------------------------------------- exact series


def u_polynomials(count):
    """U_0 .. U_count as ascending coefficient lists in p (DLMF 10.41.10)."""

    def deriv(c):
        return [i * c[i] for i in range(1, len(c))] or [Fr(0)]

    def mul(a, b):
        r = [Fr(0)] * (len(a) + len(b) - 1)
        for i, x in enumerate(a):
            for j, y in enumerate(b):
                r[i + j] += x * y
        return r

    def integ(c):
        return [Fr(0)] + [c[i] / (i + 1) for i in range(len(c))]

    def add(a, b):
        n = max(len(a), len(b))
        return [(a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0) for i in range(n)]

    u = [[Fr(1)]]
    half = [Fr(0), Fr(0), Fr(1, 2), Fr(0), Fr(-1, 2)]
    for _ in range(count):
        last = u[-1]
        integral = integ(mul([Fr(1), Fr(0), Fr(-5)], last))
        nxt = add(mul(half, deriv(last)), [c / 8 for c in integral])
        while nxt[-1] == 0:
            nxt.pop()
        u.append(nxt)
    assert u[1] == [0, Fr(3, 24), 0, Fr(-5, 24)]
    assert u[2] == [0, 0, Fr(81, 1152), 0, Fr(-462, 1152), 0, Fr(385, 1152)]
    return u


U = u_polynomials(48)


def c(k, j):
    """The coefficient of p^(k + 2j) in U_k."""
    u = U[k]
    return u[k + 2 * j] if k + 2 * j < len(u) else Fr(0)


def osc_sign(k):
    return (-1) ** (k // 2) if k % 2 == 0 else (-1) ** ((k + 1) // 2)


def debye_tables():
    fwd = [[osc_sign(k) * c(k, j) * (-1) ** j for j in range(k + 1)] for k in range(1, TERMS + 1)]
    rev = [[osc_sign(k) * c(k, k - i) * (-1) ** (k - i) for i in range(k + 1)]
           for k in range(1, TERMS + 1)]
    mono = [[(-1) ** k * c(k, k - i) for i in range(k + 1)] for k in range(1, TERMS + 1)]
    return fwd, rev, mono


def first_omitted(n, s, osc):
    """|term TERMS + 1| bounded with absolute coefficients (osc) or exactly (mono), in mpmath."""
    k = TERMS + 1
    p2 = (mp.mpf(n) / s) ** 2
    if osc:
        v = sum(abs(mp.mpf(c(k, j).numerator) / c(k, j).denominator) * p2 ** j for j in range(k + 1))
    else:
        v = abs(sum(mp.mpf(c(k, j).numerator) / c(k, j).denominator * p2 ** j for j in range(k + 1)))
    return v / mp.mpf(s) ** k


def check_routing():
    """The routing criteria keep the first omitted term below 2^-57."""
    for e in range(4, 1260):
        n = mp.mpf(2) ** (mp.mpf(e) / 20)
        n = mp.floor(n)
        if n < 2:
            continue
        s = OSC_S0 + mp.cbrt(CUBE * n * n)
        assert first_omitted(n, s, True) < mp.mpf(2) ** -57, ("osc", n)
        s = mp.cbrt(CUBE * n * n) - MONO_S0
        if s < n:
            assert first_omitted(n, s, False) < mp.mpf(2) ** -57, ("mono", n)


D = AIRY_DEGREE + 12


def s_mul(a, b, top=D):
    r = {}
    for i, x in a.items():
        for j, y in b.items():
            if i + j <= top:
                r[i + j] = r.get(i + j, 0) + x * y
    return r


def s_pow(a, alpha):
    """a^alpha for a power series a = 1 + ... (dict exponent -> Fraction)."""
    b = {0: Fr(1)}
    for m in range(1, D + 1):
        acc = Fr(0)
        for k in range(1, m + 1):
            if k in a:
                acc += ((alpha + 1) * k - m) * a[k] * b[m - k]
        b[m] = acc / m
    return b


G = {k: Fr(3, 2 * k + 3) for k in range(D + 1)}
U_AIRY = [Fr(1)]
V_AIRY = [Fr(1)]
for _j in range(1, 40):
    U_AIRY.append(U_AIRY[-1] * Fr((6 * _j - 5) * (6 * _j - 3) * (6 * _j - 1), (2 * _j - 1) * 216 * _j))
    V_AIRY.append(-Fr(6 * _j + 1, 6 * _j - 1) * U_AIRY[-1])


def laurent_mul(a, b):
    r = {}
    for i, x in a.items():
        for j, y in b.items():
            r[i + j] = r.get(i + j, 0) + x * y
    return r


def finish(series, top):
    assert all(v == 0 for e, v in series.items() if e < 0), "negative powers do not cancel"
    return [series.get(e, Fr(0)) for e in range(top + 1)]


def airy_a(k, top=AIRY_DEGREE):
    tot = {}
    for j in range(2 * k + 1):
        m = 2 * k - j
        inner = {}
        for i in range(m + 1):
            inner[-(j + k + i)] = inner.get(-(j + k + i), 0) + 3 ** j * V_AIRY[j] * c(m, i)
        for e, v in laurent_mul(inner, s_pow(G, Fr(-j))).items():
            tot[e] = tot.get(e, 0) + v
    return finish(tot, top)


def airy_b(k, top=AIRY_DEGREE):
    """B_k / 2^(1/3)."""
    tot = {}
    for j in range(2 * k + 2):
        m = 2 * k + 1 - j
        inner = {}
        for i in range(m + 1):
            inner[-(1 + j + k + i)] = inner.get(-(1 + j + k + i), 0) + 3 ** j * U_AIRY[j] * c(m, i)
        for e, v in laurent_mul(inner, s_pow(G, Fr(-j))).items():
            tot[e] = tot.get(e, 0) + v
    tot = laurent_mul(tot, s_pow(G, Fr(-1, 3)))
    return finish({e: -v for e, v in tot.items()}, top)


def airy_known():
    # DLMF 10.20.12-ish values at zeta = 0: A_1(0) = -1/225, B_0(0) = 2^(1/3)/70.
    assert airy_a(1, 0)[0] == Fr(-1, 225)
    assert airy_b(0, 0)[0] == Fr(1, 70)


def fval(series, q):
    return sum(mp.mpf(v.numerator) / v.denominator * q ** e for e, v in enumerate(series))


# ---------------------------------------------------------------- mpmath references


def mp_airy_y(n, x, kmax=5):
    n = mp.mpf(n)
    x = mp.mpf(x)
    q = (n - x) * (n + x) / n ** 2
    g23 = finish(s_pow(G, Fr(2, 3)), AIRY_DEGREE)
    g16 = finish(s_pow(G, Fr(1, 6)), AIRY_DEGREE)
    t = n ** (mp.mpf(2) / 3) * mp.mpf(2) ** (-mp.mpf(2) / 3) * q * fval(g23, q)
    a = sum(fval(airy_a(k), q) / n ** (2 * k) for k in range(kmax))
    b = mp.cbrt(2) * sum(fval(airy_b(k), q) / n ** (2 * k) for k in range(kmax))
    return -mp.cbrt(2) * fval(g16, q) * n ** (-mp.mpf(1) / 3) * (
        mp.airybi(t) * a + mp.airybi(t, 1) * b * n ** (-mp.mpf(4) / 3))


def mp_debye_y(n, x, terms=40):
    n = mp.mpf(n)
    x = mp.mpf(x)
    if x > n:
        s = mp.sqrt((x - n) * (x + n))
        xi = s - n * mp.atan(s / n) - mp.pi / 4
        e = f = mp.mpf(0)
        for k in range(terms + 1):
            pk = sum(mp.mpf(c(k, j).numerator) / c(k, j).denominator * (-(n / s) ** 2) ** j
                     for j in range(k + 1)) / s ** k
            if k % 2 == 0:
                e += osc_sign(k) * pk
            else:
                f += osc_sign(k) * pk
        return mp.sqrt(2 / (mp.pi * s)) * (e * mp.sin(xi) + f * mp.cos(xi))
    s = mp.sqrt((n - x) * (n + x))
    tot = sum((-1) ** k * sum(mp.mpf(c(k, j).numerator) / c(k, j).denominator * (n / s) ** (k + 2 * j)
                              for j in range(k + 1)) / n ** k for k in range(terms + 1))
    return -mp.sqrt(2 / (mp.pi * s)) * mp.exp(n * (mp.atanh(s / n) - s / n)) * tot


# ---------------------------------------------------------------- Arb


def arb_y(n, x, bits=80):
    """(Y_n(x), M_n(x)) from Arb, the radius below 2^-bits of the value or of 2^-60 M."""
    prec = 128
    while prec <= 1 << 18:
        with ctx.workprec(prec):
            a = arb(x)
            y = a.bessel_y(n)
            j = a.bessel_j(n)
            m = (j * j + y * y).sqrt()
            if (y.is_finite() and m.is_finite() and m.rad() < m.mid().abs_lower() * arb(2) ** -bits
                    and (y.rad() < y.mid().abs_lower() * arb(2) ** -bits
                         or y.rad() < m.mid().abs_lower() * arb(2) ** -(bits + 60))):
                return y, m
        prec *= 2
    return None


def to_mp(v):
    man, exp = v.mid().man_exp()
    with mp.workprec(400):
        return mp.ldexp(mp.mpf(int(man)), int(exp))


def arb_sign(n, x):
    r = arb_y(n, x, bits=10)
    return 1 if float(r[0].mid()) > 0 else -1


def arb_zero(n, lo, hi):
    """The zero of Y_n in [lo, hi], refined with Newton steps in Arb."""
    with mp.workprec(300):
        lo_mp, hi_mp = mp.mpf(lo), mp.mpf(hi)
        slo = arb_sign(n, lo)
        z = (lo_mp + hi_mp) / 2
        for _ in range(8):
            y, _m = arb_y(n, z_to_arb(z), bits=240)
            yp, _m2 = arb_y(n - 1, z_to_arb(z), bits=120)
            # Y_n' = Y_(n-1) - (n/x) Y_n.
            yv = to_mp(y)
            if yv == 0:
                break
            if (1 if y.mid() > 0 else -1) == slo:
                lo_mp = z
            else:
                hi_mp = z
            step = yv / (to_mp(yp) - n * yv / z)
            candidate = z - step
            if abs(step) < mp.mpf(2) ** -220:
                z = candidate
                break
            if not lo_mp < candidate < hi_mp:
                candidate = (lo_mp + hi_mp) / 2
            z = candidate
    return z


def z_to_arb(z):
    man, exp = mp.mpf(z).man_exp
    with ctx.workprec(max(64, int(man).bit_length() + 8)):
        return arb(int(man)) * arb(2) ** int(exp)


def osc_threshold(n):
    """The smallest x (rounded up) with (s - OSC_S0)^3 >= CUBE n^2."""
    s = OSC_S0 + mp.cbrt(CUBE * n * n)
    x = float(mp.sqrt(s * s + n * n))
    return math.nextafter(x, math.inf)


def zeros_below(n, top):
    """All zeros of Y_n below top, by scanning (the first zero is above n, DLMF 10.21.3)."""
    out = []
    x = float(n)
    sgn = arb_sign(n, x)
    assert sgn < 0
    cbrt_n = n ** (1.0 / 3.0)
    while x < top:
        step = 0.25 * cbrt_n
        if x > n:
            step = min(step, math.pi / (4.0 * math.sqrt(1.0 - (n / x) ** 2)))
        x2 = x + step
        s2 = arb_sign(n, x2)
        if s2 != sgn:
            z = arb_zero(n, x, x2)
            if z < top:
                out.append(z)
            sgn = s2
        x = x2
    return out


@lru_cache(maxsize=1)
def zero_table():
    rows, starts = [], []
    for n in range(2, ZERO_ORDERS + 1):
        starts.append(len(rows))
        top = min(osc_threshold(n), X_HANKEL) + 1.0
        for z in zeros_below(n, top):
            hi = float(z)
            lo = float(z - mp.mpf(hi))
            slope = arb_y(n - 1, z_to_arb(z), bits=120)[0]
            with mp.workdps(40):
                # mpmath check: Y_n(z) is zero to the precision of z, and the slope agrees.
                assert abs(mp.bessely(n, z)) < mp.mpf(10) ** -30, (n, z)
                assert abs(mp.bessely(n - 1, z) / to_mp(slope) - 1) < mp.mpf(10) ** -25, (n, z)
            rows.append((hi, lo, float(slope.mid())))
    starts.append(len(rows))
    return rows, starts


# ---------------------------------------------------------------- double-word tables


def dw(v):
    hi = float(v)
    return hi, float(v - mp.mpf(hi))


def inv_2pi_words():
    with mp.workprec(2000):
        f = 1 / (2 * mp.pi)
        words = []
        for _ in range(20):
            f *= 2 ** 64
            w = int(mp.floor(f))
            words.append(w)
            f -= w
    return words


def log_table():
    rows = []
    for i in range(128):
        cc = Fr(2 * 128 + 2 * i + 1, 2 * 128)
        ic = Fr(round(4096 / cc), 4096)
        value = -mp.log(mp.mpf(ic.numerator) / ic.denominator)
        hi = float(value)
        rows.append((float(ic), hi, float(value - mp.mpf(hi))))
    return rows


def ln2_words():
    ln2 = mp.log(2)
    hi = math.ldexp(math.floor(math.ldexp(float(ln2), 42)), -42)
    return hi, float(ln2 - mp.mpf(hi))


def rust_f64(v):
    r = repr(float(v))
    return r if ("." in r or "e" in r or "inf" in r or "nan" in r) else r + ".0"


def poly_block(name, doc, polys):
    lines = [*doc, "#[rustfmt::skip]", f"pub(super) const {name}: [&[f64]; {len(polys)}] = ["]
    for p in polys:
        lines.append("    &[" + ", ".join(rust_f64(float(v)) for v in p) + "],")
    lines.append("];")
    return lines


def tables():
    airy_known()
    check_routing()
    fwd, rev, mono = debye_tables()
    atan_m = [dw(mp.mpf(i) / TABLE_STEP - mp.atan(mp.mpf(i) / TABLE_STEP)) for i in range(TABLE_STEP + 1)]
    atanh_m = [dw(mp.atanh(mp.mpf(i) / TABLE_STEP) - mp.mpf(i) / TABLE_STEP)
               for i in range(TABLE_STEP // 2 + 1)]
    nodes = int(round(2 * BI_T / BI_STEP)) + 1
    bi = []
    for i in range(nodes):
        t = -mp.mpf(BI_T) + i * mp.mpf(BI_STEP)
        bi.append((float(mp.airybi(t)), float(mp.airybi(t, 1))))
    g23 = finish(s_pow(G, Fr(2, 3)), AIRY_DEGREE)
    g16 = finish(s_pow(G, Fr(1, 6)), AIRY_DEGREE)
    cbrt2 = mp.cbrt(2)
    a_series = [airy_a(k) for k in range(1, AIRY_K)]
    b_series = [[v * cbrt2 for v in airy_b(k)] for k in range(AIRY_K)]
    zeros, starts = zero_table()
    lines = [
        "//! Tables of `Y_n(x)` for `f64`: Debye's expansions (DLMF 10.19.3, 10.19.6, 10.41.10), the",
        "//! Airy-type expansion (DLMF 10.20.4, 10.20.10, 9.7.2), Bi and Bi' (DLMF 9.2), double-word",
        "//! `atan`, `atanh` and `ln`, the bits of `1/(2π)` and zeros of `Y_n` (DLMF 10.21).",
        "//! Generated by scripts/gen_yn_f64.py.",
        "",
        f"/// Terms of Debye's expansions kept (`k = 1..={TERMS}`).",
        f"pub(super) const TERMS: usize = {TERMS};",
        "",
        *poly_block("OSC_FWD", [
            "/// `x > n`, `p = n/s <= 1`: the term `k` is `OSC_FWD[k-1](p^2) / s^k`, to `E` (even `k`) or",
            "/// `F` (odd `k`), ascending in `p^2`.",
        ], fwd),
        "",
        *poly_block("OSC_REV", [
            "/// `x > n`, `p > 1`: the term `k` is `OSC_REV[k-1](z) (n^2/s^3)^k`, `z = s^2/n^2`.",
        ], rev),
        "",
        *poly_block("MONO_REV", [
            "/// `x < n`: the term `k` of `S` is `MONO_REV[k-1](z) (n^2/s^3)^k`, `z = s^2/n^2`.",
        ], mono),
        "",
        f"/// `c - atan(c)` in two words at `c = i/{TABLE_STEP}`.",
        "#[rustfmt::skip]",
        f"pub(super) const ATAN_M: [(f64, f64); {len(atan_m)}] = [",
        *(f"    ({rust_f64(h)}, {rust_f64(l)})," for h, l in atan_m),
        "];",
        "",
        f"/// `atanh(c) - c` in two words at `c = i/{TABLE_STEP}`.",
        "#[rustfmt::skip]",
        f"pub(super) const ATANH_M: [(f64, f64); {len(atanh_m)}] = [",
        *(f"    ({rust_f64(h)}, {rust_f64(l)})," for h, l in atanh_m),
        "];",
        "",
        "/// `(ic_i, -ln(ic_i) hi, lo)`: `ic_i` is `1 / (1 + (i + 1/2) / 128)` to 12 bits.",
        "#[rustfmt::skip]",
        "pub(super) const LOG_TABLE: [(f64, f64, f64); 128] = [",
        *(f"    ({rust_f64(a)}, {rust_f64(b)}, {rust_f64(cc)})," for a, b, cc in log_table()),
        "];",
        "",
        "/// `ln 2 = LN2_HI + LN2_LO`; `LN2_HI` has 42 significant bits.",
        f"pub(super) const LN2_HI: f64 = {rust_f64(ln2_words()[0])};",
        f"pub(super) const LN2_LO: f64 = {rust_f64(ln2_words()[1])};",
        "",
        "/// `1/(2π)` in binary, most significant word first (`Σ b_i 2^-i`).",
        "#[rustfmt::skip]",
        "pub(super) const INV_2PI: [u64; 20] = [",
        *(f"    0x{w:016x}," for w in inv_2pi_words()),
        "];",
        "",
        "/// `2π`, `π/2` and `π/4` in three words.",
        "#[rustfmt::skip]",
        "pub(super) const TWO_PI: [f64; 3] = [" + ", ".join(rust_f64(v) for v in three(2 * mp.pi)) + "];",
        "#[rustfmt::skip]",
        "pub(super) const HALF_PI: [f64; 3] = [" + ", ".join(rust_f64(v) for v in three(mp.pi / 2)) + "];",
        "#[rustfmt::skip]",
        "pub(super) const QUARTER_PI: [f64; 3] = [" + ", ".join(rust_f64(v) for v in three(mp.pi / 4)) + "];",
        "/// `2^(-2/3)` in two words, `2^(1/3)`.",
        "#[rustfmt::skip]",
        "pub(super) const TWO_M23: [f64; 2] = [" + ", ".join(rust_f64(v) for v in dw(mp.mpf(2) ** (-mp.mpf(2) / 3))) + "];",
        f"pub(super) const CBRT_2: f64 = {rust_f64(cbrt2)};",
        "",
        f"/// `Bi(t)` and `Bi'(t)` at `t = -{BI_T} + {BI_STEP} i`.",
        f"pub(super) const BI_T: f64 = {rust_f64(BI_T)};",
        f"pub(super) const BI_STEP: f64 = {rust_f64(BI_STEP)};",
        "#[rustfmt::skip]",
        f"pub(super) const BI: [(f64, f64); {len(bi)}] = [",
        *(f"    ({rust_f64(a)}, {rust_f64(b)})," for a, b in bi),
        "];",
        "",
        *poly_block("AIRY_G", [
            "/// `g^(2/3) - 1` and `g^(1/6)` without their constant term... (see `airy` in yn.rs): ascending",
            "/// in `q = 1 - (x/n)^2`: `[g^(2/3), g^(1/6)]`.",
        ], [g23, g16]),
        "",
        *poly_block("AIRY_A", ["/// `A_k(q)`, `k = 1..`, ascending in `q`."], a_series),
        "",
        *poly_block("AIRY_B", ["/// `B_k(q)`, `k = 0..`, ascending in `q`."], b_series),
        "",
        f"/// Zeros `z` of `Y_n` below `min(X_OSC, {X_HANKEL:g}) + 1` for `2 <= n <= {ZERO_ORDERS}` (`X_OSC`: the",
        "/// start of Debye's region), as `(z hi, z lo, Y_(n-1)(z))`; the zeros of `Y_n` are",
        "/// `ZEROS[ZERO_START[n-2]..ZERO_START[n-1]]`.",
        "/// `(z hi, z lo, Y_(n-1)(z))`; the zeros of `Y_n` are `ZEROS[ZERO_START[n-2]..ZERO_START[n-1]]`.",
        "#[rustfmt::skip]",
        f"pub(super) const ZEROS: [(f64, f64, f64); {len(zeros)}] = [",
        *(f"    ({rust_f64(a)}, {rust_f64(b)}, {rust_f64(cc)})," for a, b, cc in zeros),
        "];",
        "#[rustfmt::skip]",
        f"pub(super) const ZERO_START: [u16; {len(starts)}] = [",
        *("    " + ", ".join(str(v) for v in starts[i:i + 16]) + "," for i in range(0, len(starts), 16)),
        "];",
    ]
    return "\n".join(lines) + "\n"


def three(v):
    a = float(v)
    b = float(v - mp.mpf(a))
    cc = float(v - mp.mpf(a) - mp.mpf(b))
    return a, b, cc


# ---------------------------------------------------------------- fixture


def bits(x):
    return struct.pack(">d", x).hex()


def fixture():
    # Every tabulated zero, with its closest binary64 input, its neighbours and points on both
    # sides inside and at the radius of the local Taylor series; then zeros above X_HANKEL, where
    # yn.rs computes the value in two words at run time, for a sample of orders through the
    # recurrence's limit. Add a sample of the asymptotic switches for larger orders, including
    # the recurrence/Airy boundary, plus independent high-order reference points.
    points = {}

    def add_arb(n, x, near_zero=False):
        if not (math.isfinite(x) and x > 0.0):
            return
        key = (n, bits(x))
        if key in points:
            if near_zero and not points[key][4]:
                points[key] = (*points[key][:4], True)
            return
        result = arb_y(n, x, bits=110)
        if result is None:
            raise ArithmeticError(f"Arb did not resolve Y_{n}({x!r})")
        y, amplitude = result
        points[key] = (n, x, float(y.mid()), float(amplitude.mid()), near_zero)

    rows, starts = zero_table()
    for n in range(2, ZERO_ORDERS + 1):
        for hi, lo, _slope in rows[starts[n - 2]:starts[n - 1]]:
            z = mp.mpf(hi) + mp.mpf(lo)
            xs = {
                hi,
                math.nextafter(hi, 0.0),
                math.nextafter(hi, math.inf),
                float(z - mp.mpf(NEAR_RADIUS)),
                float(z - mp.mpf(NEAR_RADIUS) / 2),
                float(z + mp.mpf(NEAR_RADIUS) / 2),
                float(z + mp.mpf(NEAR_RADIUS)),
            }
            for x in xs:
                add_arb(n, x, near_zero=True)

    for n in (10, 20, 31, 40, 50, 64, 65, 100, 256, 999):
        for z in zeros_below(n, osc_threshold(n) + 1.0):
            if z < X_HANKEL:
                continue
            center = float(z)
            for x in (math.nextafter(center, 0.0), center, math.nextafter(center, math.inf),
                      float(z - mp.mpf(2) ** -12), float(z + mp.mpf(2) ** -12)):
                add_arb(n, x, near_zero=True)

    # Regression points from a dense Arb sweep exposed accumulated recurrence
    # rounding away from zeros, where the new result must stay close to xsf's
    # baseline amplitude-scaled error.
    for n, x in (
        (31, float.fromhex("0x1.20d386ace5b08p+2")),
        (150, float.fromhex("0x1.fc0872e6da71bp+6")),
        (500, float.fromhex("0x1.cbfaa3a410ca2p+8")),
    ):
        add_arb(n, x)

    # The worst points of xsf's recurrence below the transition (x < n) in the dense Arb sweep
    # (49 to 83 amplitude-ULP), which the compensated recurrence must keep within 10.
    for n, x in (
        (500, float.fromhex("0x1.aeff3e06ab53bp+8")),
        (500, float.fromhex("0x1.ce1ae73d556c8p+8")),
        (999, float.fromhex("0x1.d5e97a381e274p+9")),
        (999, float.fromhex("0x1.e63e7a9ccef57p+9")),
    ):
        add_arb(n, x)

    # Sample both sides of the Debye boundaries and the recurrence/Airy
    # switch. Selected orders include the first transition zeros and later
    # oscillatory zeros, so this covers the paths that cannot use ZERO tables.
    for n in (65, 100, 256, 999, 1000, 1001):
        nf = float(n)
        for x in (math.nextafter(nf, 0.0), nf, math.nextafter(nf, math.inf),
                  nf * 0.99, nf * 1.01, osc_threshold(n)):
            for candidate in (math.nextafter(x, 0.0), x, math.nextafter(x, math.inf)):
                add_arb(n, candidate)
        s = mp.cbrt(CUBE * n * n) - MONO_S0
        if s < n:
            boundary = float(mp.sqrt(n * n - s * s))
            for candidate in (math.nextafter(boundary, 0.0), boundary,
                              math.nextafter(boundary, math.inf)):
                add_arb(n, candidate)

    # These points check bounded work and phase/exponent handling beyond the
    # range where Arb's direct Bessel evaluator is practical. The references
    # use DLMF 10.19/10.20 with 40 terms at 450 decimal digits.
    extreme = []
    for magnitude, order, x, airy in (
        (1_000_000, 1_000_000, float(1_000_000), True),
        (1_000_000, 1_000_000, float(1_000_000 + 900), True),
        (2**63 - 1, 2**63 - 1, float(2**63), True),
        (2**63, -(2**63), float(2**63), True),
        (2**63, -(2**63), 1.0e300, False),
        (2**63, -(2**63), float.fromhex("0x1.fffffffffffffp+1023"), False),
    ):
        with mp.workdps(450):
            value = mp_airy_y(magnitude, mp.mpf(x), kmax=5) if airy else mp_debye_y(magnitude, mp.mpf(x), terms=40)
            if x > magnitude:
                s = mp.sqrt((mp.mpf(x) - magnitude) * (mp.mpf(x) + magnitude))
                amplitude = mp.sqrt(2 / (mp.pi * s))
            else:
                amplitude = abs(value)
            if order < 0 and magnitude & 1:
                value = -value
            extreme.append((order, x, float(value), float(amplitude), False))

    rows = [*points.values(), *extreme]
    lines = [
        f"# Generated 2026-12-02 with python-flint {flint.__version__}, mpmath {mp.__version__}, Python {platform.python_version()}.",
        "# Y_n(x) and amplitude sqrt(J_n(x)^2 + Y_n(x)^2), rounded from Arb; large-order rows use DLMF 10.19/10.20 at 450 dps.",
        "# n,x_bits,yn_bits,amplitude_bits,near_zero",
        *(f"{n},{bits(x)},{bits(y)},{bits(amplitude)},{int(near_zero)}"
          for n, x, y, amplitude, near_zero in rows),
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--tables-only", action="store_true")
    parser.add_argument("--fixture-only", action="store_true", help="regenerate only the Arb fixture")
    args = parser.parse_args()
    with mp.workdps(60):
        outputs = [(DATA, fixture())] if args.fixture_only else [(TABLES, tables())]
        if not args.tables_only and not args.fixture_only:
            outputs.append((DATA, fixture()))
    for path, content in outputs:
        if args.check:
            if path.read_text() != content:
                raise SystemExit(f"{path} differs from regenerated data")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
