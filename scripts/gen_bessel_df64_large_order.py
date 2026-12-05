# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.4.1", "python-flint==0.9.0"]
# ///
"""Generate or check the double-double tables of K_n and Y_n at large order, and their fixture.

Run with `uv run scripts/gen_bessel_df64_large_order.py --check` to check the committed outputs.

Mathematical sources (NIST DLMF, chapter 10; nothing is translated from another library):

* Debye's expansions 10.19.3 (Y_n, x < n), 10.19.6 (Y_n, x > n) and 10.41.4 (K_n) with the
  polynomials U_k of 10.41.10, computed here in exact rational arithmetic. With U_k(p) =
  p^k Q_k(p^2), every term is Q_k(s) / L^k for a length L (R = sqrt(n^2 + x^2) for K,
  V = sqrt(n^2 - x^2) and W = sqrt(x^2 - n^2) for Y).
* For K_n, eta(z) = sqrt(1 + z^2) - asinh(1/z) (10.41.3) about its zero z0 = 0.6627...: the
  Taylor coefficients e_k = eta^(k)(z0) / k!, so that n eta = e_1 delta + delta sum_k e_k d^(k-1)
  with delta = x - z0 n and d = delta / n; z0 in four words and e_1 = sqrt(1 + z0^2) / z0 in
  three, so that e_1 delta is exact to about 2^-118 for n up to 2^63.
* The Airy-type expansion 10.20.5 of Y_n near x = n, with A_k, B_k of 10.20.10-11 written as
  power series in y = 1 - z^2 (z = x / n): with s = sqrt(y) and h(y) = (atanh(s) - s) / s^3 =
  sum_m y^m / (2m + 3), zeta^(3/2) = (3/2) s^3 h(y), so that
  A_k = sum_j v_j h^-j y^-(j+k) Q_(2k-j)(1/y) and
  B_k = -((3/2) h)^(-1/3) sum_j u_j h^-j y^-(j+k+1) Q_(2k+1-j)(1/y);
  the negative powers of y cancel (checked to 1e-150). zeta = y G(y), G = ((3/2) h)^(2/3), and
  the prefactor (4 zeta / (1 - z^2))^(1/4) = (4 G(y))^(1/4).
* Airy's Bi and Bi' (DLMF 9.2) at the nodes t = -30 + j/4 from Arb, for Taylor steps of the
  differential equation w'' = t w (9.2.1) between them.

The tables are rounded once from 600-bit values. The fixture pins the direct mpmath Bessel
references around the n=1000 dispatch and checks the high-order Debye/Airy formulas through
|n| = 2^63. The high-order references are evaluated independently in mpmath at 600 bits.
"""

import argparse
from fractions import Fraction
from pathlib import Path
import platform
import struct

import flint
import mpmath as mp


ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "crates/tsci-specials/src/generic/bessel/large_order.rs"
DATA = ROOT / "crates/tsci-specials/tests/data/bessel_large_order_df64.csv"
# Debye terms U_1 .. U_DEBYE_TERMS (23 are needed at |t| = 30, 15 for K_n from n = 500).
DEBYE_TERMS = 26
# Taylor coefficients e_2 .. e_(ETA_TERMS + 1) of eta about each centre.
ETA_TERMS = 40
# Centres of the Taylor expansions of eta: z0 and j / 32 for j in CENTRES.
CENTRES = range(10, 41)
# Airy-type expansion: A_1..A_AIRY_K, B_0..B_(AIRY_K - 1), each to AIRY_LEN powers of y.
AIRY_K = 4
AIRY_LEN = 34
# Bi, Bi' nodes on [-AIRY_T, AIRY_T] with step 1/4.
AIRY_T = 30
PREC = 600


def u_polynomials(count):
    """U_0 .. U_count as ascending coefficient lists in p (DLMF 10.41.10)."""

    def deriv(c):
        return [i * c[i] for i in range(1, len(c))] or [Fraction(0)]

    def mul(a, b):
        r = [Fraction(0)] * (len(a) + len(b) - 1)
        for i, x in enumerate(a):
            for j, y in enumerate(b):
                r[i + j] += x * y
        return r

    def integ(c):
        return [Fraction(0)] + [c[i] / (i + 1) for i in range(len(c))]

    def add(a, b):
        n = max(len(a), len(b))
        return [(a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0) for i in range(n)]

    u = [[Fraction(1)]]
    half = [Fraction(0), Fraction(0), Fraction(1, 2), Fraction(0), Fraction(-1, 2)]
    for _ in range(count):
        last = u[-1]
        integral = integ(mul([Fraction(1), Fraction(0), Fraction(-5)], last))
        nxt = add(mul(half, deriv(last)), [c / 8 for c in integral])
        while nxt[-1] == 0:
            nxt.pop()
        u.append(nxt)
    return u


def q_poly(u, k):
    """Q_k with U_k(p) = p^k Q_k(p^2), ascending in p^2."""
    assert all(u[k][i] == 0 for i in range(len(u[k])) if i < k or (i - k) % 2)
    return [u[k][k + 2 * j] for j in range((len(u[k]) - k + 1) // 2)]


def known_values(u):
    """DLMF 10.41.11: U_1 = (3p - 5p^3)/24, U_2 = (81p^2 - 462p^4 + 385p^6)/1152."""
    assert u[1] == [0, Fraction(3, 24), 0, Fraction(-5, 24)]
    assert u[2] == [0, 0, Fraction(81, 1152), 0, Fraction(-462, 1152), 0, Fraction(385, 1152)]


def mpq(c):
    return mp.mpf(c.numerator) / c.denominator


def dd(v):
    hi = float(v)
    lo = float(v - mp.mpf(hi))
    return hi, lo


def words(v, count):
    out = []
    for _ in range(count):
        w = float(v)
        out.append(w)
        v -= mp.mpf(w)
    return out


def smul(a, b, length):
    r = [mp.mpf(0)] * length
    for i, x in enumerate(a[:length]):
        if x:
            for j in range(min(len(b), length - i)):
                r[i + j] += x * b[j]
    return r


def spow(a, e, length):
    """(a_0 + a_1 y + ...)^e for a_0 > 0 (f' (1 + v) = e v' f)."""
    a0 = a[0]
    b = [c / a0 for c in a[:length]] + [mp.mpf(0)] * max(0, length - len(a))
    f = [mp.mpf(1)] + [mp.mpf(0)] * (length - 1)
    for n in range(1, length):
        f[n] = sum((e * k - (n - k)) * b[k] * f[n - k] for k in range(1, n + 1)) / n
    return [c * a0**e for c in f]


def airy_series(u):
    """A_1..A_K, B_0..B_(K-1), G and the prefactor P as power series in y (see the docstring)."""
    count = 2 * AIRY_K + 2
    uj = [mp.mpf(1)]
    for j in range(1, count + 1):
        uj.append(uj[-1] * mp.mpf((6 * j - 5) * (6 * j - 3) * (6 * j - 1)) / ((2 * j - 1) * 216 * j))
    vj = [mp.mpf(1)] + [-mp.mpf(6 * j + 1) / (6 * j - 1) * uj[j] for j in range(1, count + 1)]
    full = AIRY_LEN + 3 * count + 4
    h = [mp.mpf(1) / (2 * m + 3) for m in range(full)]
    hinv = spow(h, -1, full)
    hpow = [[mp.mpf(1)] + [mp.mpf(0)] * (full - 1)]
    for _ in range(count):
        hpow.append(smul(hpow[-1], hinv, full))
    third = spow([c * 3 / 2 for c in h], mp.mpf(-1) / 3, full)

    def collect(terms):
        out = {}
        for series, shift in terms:
            for i, c in enumerate(series):
                if i - shift >= AIRY_LEN:
                    break
                out[i - shift] = out.get(i - shift, 0) + c
        residue = max([abs(out[p]) for p in out if p < 0] or [mp.mpf(0)])
        assert residue < mp.mpf(10) ** -150, residue
        return [out.get(p, mp.mpf(0)) for p in range(AIRY_LEN)]

    a_series, b_series = [], []
    for k in range(AIRY_K + 1):
        terms = []
        for j in range(2 * k + 1):
            for i, c in enumerate(q_poly(u, 2 * k - j)):
                if c:
                    terms.append(([vj[j] * mpq(c) * t for t in hpow[j]], j + k + i))
        a_series.append(collect(terms))
        terms = []
        for j in range(2 * k + 2):
            for i, c in enumerate(q_poly(u, 2 * k + 1 - j)):
                if c:
                    series = smul([-uj[j] * mpq(c) * t for t in hpow[j]], third, full)
                    terms.append((series, j + k + 1 + i))
        b_series.append(collect(terms))
    assert a_series[0] == [1] + [0] * (AIRY_LEN - 1)
    g = spow([c * 3 / 2 for c in h], mp.mpf(2) / 3, AIRY_LEN)
    p = spow([4 * c for c in g], mp.mpf(1) / 4, AIRY_LEN)
    # Spot check against the closed forms of 10.20.10-11 at y = 0.3.
    y = mp.mpf(3) / 10
    s = mp.sqrt(y)
    zeta = (mp.mpf(3) / 2 * (mp.atanh(s) - s)) ** (mp.mpf(2) / 3)
    unum = lambda k, x: sum(mpq(c) * x**i for i, c in enumerate(u[k]))
    a1 = sum(mp.mpf(3) ** j / 2**j * vj[j] * zeta ** (-mp.mpf(3) * j / 2) * unum(2 - j, 1 / s)
             for j in range(3))
    b0 = -zeta ** (-mp.mpf(1) / 2) * sum(
        mp.mpf(3) ** j / 2**j * uj[j] * zeta ** (-mp.mpf(3) * j / 2) * unum(1 - j, 1 / s)
        for j in range(2))
    ev = lambda series: sum(c * y**i for i, c in enumerate(series))
    assert abs(ev(a_series[1]) - a1) < mp.mpf(10) ** -15, (ev(a_series[1]), a1)
    assert abs(ev(b_series[0]) - b0) < mp.mpf(10) ** -15, (ev(b_series[0]), b0)
    assert abs(y * ev(g) - zeta) < mp.mpf(10) ** -15
    return a_series[1:], b_series[:AIRY_K], g, p


def eta(z):
    return mp.sqrt(1 + z * z) - mp.asinh(1 / z)


def eta_coefficients(zc):
    """e_k = eta^(k)(zc) / k!, k = 1 .. ETA_TERMS + 1, by the Cauchy integral on a circle of radius
    zc / 2 (eta has a branch point at 0, the nearest singularity) with 512 points: the aliased
    terms are below 2^-512."""
    m = 512
    r = zc / 2
    vals = [eta(zc + r * mp.expjpi(2 * mp.mpf(j) / m)) for j in range(m)]
    coef = []
    for k in range(1, ETA_TERMS + 2):
        c = sum(v * mp.expjpi(-2 * mp.mpf(j) * k / m) for j, v in enumerate(vals)) / m / r**k
        coef.append(c.real)
    s = mp.sqrt(1 + zc * zc)
    assert abs(coef[0] - s / zc) < mp.mpf(10) ** -100
    assert abs(coef[1] + 1 / (2 * zc * zc * s)) < mp.mpf(10) ** -100
    return coef


def eta_centres():
    """(z_c in four words, eta(z_c) in three, e_1 in three, e_2.. in two) for z0 and j/32."""
    z0 = mp.findroot(eta, mp.mpf("0.6627"))
    out = []
    for zc in [z0] + [mp.mpf(j) / 32 for j in CENTRES]:
        coef = eta_coefficients(zc)
        out.append((words(zc, 4), words(eta(zc), 3) if zc != z0 else [0.0, 0.0, 0.0],
                    words(coef[0], 3), [dd(c) for c in coef[1:]]))
    return z0, out


def max_on_unit(q):
    """max |Q(s)| on [0, 1] from 2001 exact points, times 1.05 (a truncation bound for K_n)."""
    return float(max(abs(sum(c * Fraction(i, 2000) ** j for j, c in enumerate(q)))
                     for i in range(2001)) * Fraction(105, 100))


def airy_nodes():
    rows = []
    with flint.ctx.workprec(PREC):
        for j in range(-4 * AIRY_T, 4 * AIRY_T + 1):
            t = flint.arb(j) / 4
            _, _, bi, bip = t.airy()
            assert bi.rad() < abs(bi.mid()) * flint.arb(2) ** -200 + flint.arb(2) ** -400
            rows.append((j / 4, dd(mp.mpf(bi.mid().str(200, radius=False))),
                         dd(mp.mpf(bip.mid().str(200, radius=False)))))
    return rows


def fmt_pairs(name, doc, pairs, indent="    "):
    lines = [f"/// {doc}", "#[rustfmt::skip]", f"pub(super) const {name}: [(f64, f64); {len(pairs)}] = ["]
    lines += [f"{indent}({h!r}, {l!r})," for h, l in pairs]
    lines.append("];")
    return lines


def tables():
    u = u_polynomials(max(DEBYE_TERMS, 2 * AIRY_K + 2))
    known_values(u)
    qs = [q_poly(u, k) for k in range(1, DEBYE_TERMS + 1)]
    z0, centres = eta_centres()
    a_series, b_series, g, p = airy_series(u)
    lines = [
        "//! Tables of `K_n` and `Y_n` at large order for the double-double kernels (DLMF 10.19.3,",
        "//! 10.19.6, 10.20.5, 10.41.4 and Airy's `Bi`). Generated by",
        "//! scripts/gen_bessel_df64_large_order.py; see its docstring for the formulas.",
        "",
        f"/// `Q_k(s)` for `k = 1..={DEBYE_TERMS}`, ascending in `s = p^2`, with `U_k(p) = p^k Q_k(p^2)`",
        "/// (DLMF 10.41.10), each coefficient in two words rounded from the exact rational.",
        "#[rustfmt::skip]",
        f"pub(super) const DEBYE_Q: [&[(f64, f64)]; {DEBYE_TERMS}] = [",
    ]
    for q in qs:
        lines.append("    &[")
        lines += [f"        {dd(mpq(c))!r}," for c in q]
        lines.append("    ],")
    lines += [
        "];",
        "",
        "/// `1.05 max |Q_k(s)|` on `[0, 1]` (2001 exact points): the truncation test of `K_n`.",
        "#[rustfmt::skip]",
        f"pub(super) const DEBYE_Q_MAX: [f64; {DEBYE_TERMS}] = [",
        *(f"    {max_on_unit(q)!r}," for q in qs),
        "];",
        "",
        "/// A centre `z_c` of the Taylor expansion of `eta(z) = sqrt(1 + z^2) - asinh(1/z)`.",
        "pub(super) struct EtaCentre {",
        "    /// `z_c` in four words.",
        "    pub(super) z: [f64; 4],",
        "    /// `eta(z_c)` in three words.",
        "    pub(super) eta: [f64; 3],",
        "    /// `eta'(z_c) = sqrt(1 + z_c^2) / z_c` in three words.",
        "    pub(super) e1: [f64; 3],",
        f"    /// `eta^(k)(z_c) / k!` for `k = 2..={ETA_TERMS + 1}`.",
        f"    pub(super) taylor: [(f64, f64); {ETA_TERMS}],",
        "}",
        "",
        "/// The centres: `z0 = 0.6627...` (the zero of `eta`) first, then `j / 32` for",
        f"/// `j = {CENTRES.start}..={CENTRES.stop - 1}`.",
        "#[rustfmt::skip]",
        f"pub(super) static ETA_CENTRES: [EtaCentre; {len(centres)}] = [",
    ]
    for z, e, e1, taylor in centres:
        lines += [
            "    EtaCentre {",
            f"        z: {z!r},",
            f"        eta: {e!r},",
            f"        e1: {e1!r},",
            "        taylor: [",
            *(f"            {c!r}," for c in taylor),
            "        ],",
            "    },",
        ]
    lines += [
        "];",
        "",
        f"/// `A_k(y)` for `k = 1..={AIRY_K}`, ascending in `y = 1 - z^2` (DLMF 10.20.10).",
        "#[rustfmt::skip]",
        f"pub(super) const AIRY_A: [[(f64, f64); {AIRY_LEN}]; {AIRY_K}] = [",
    ]
    for series in a_series:
        lines.append("    [")
        lines += [f"        {dd(c)!r}," for c in series]
        lines.append("    ],")
    lines += [
        "];",
        "",
        f"/// `B_k(y)` for `k = 0..{AIRY_K}`, ascending in `y = 1 - z^2` (DLMF 10.20.11).",
        "#[rustfmt::skip]",
        f"pub(super) const AIRY_B: [[(f64, f64); {AIRY_LEN}]; {AIRY_K}] = [",
    ]
    for series in b_series:
        lines.append("    [")
        lines += [f"        {dd(c)!r}," for c in series]
        lines.append("    ],")
    lines += [
        "];",
        "",
        *fmt_pairs("AIRY_G", "`G(y) = zeta / y`, ascending in `y`.", [dd(c) for c in g]),
        "",
        *fmt_pairs("AIRY_P", "`(4 G(y))^(1/4) = (4 zeta / (1 - z^2))^(1/4)`, ascending in `y`.",
                   [dd(c) for c in p]),
        "",
        f"/// `(Bi(t), Bi'(t))` at `t = -{AIRY_T} + j/4`, each in two words (Arb, {PREC} bits).",
        "#[rustfmt::skip]",
        f"pub(super) const AIRY_BI: [((f64, f64), (f64, f64)); {8 * AIRY_T + 1}] = [",
        *(f"    ({bi!r}, {bip!r})," for _, bi, bip in airy_nodes()),
        "];",
    ]
    return "\n".join(lines) + "\n"


def bits(x):
    return struct.pack(">d", x).hex()


def fixture():
    u = u_polynomials(DEBYE_TERMS)
    a_series, b_series, g_series, p_series = airy_series(u)
    z0 = mp.findroot(eta, mp.mpf("0.6627"))
    rows = []

    def poly(coefficients, x):
        return sum((c * x**i for i, c in enumerate(coefficients)), mp.mpf(0))

    def pair(value):
        hi, lo = dd(value)
        return hi, lo

    def as_mp(hi, lo):
        return mp.mpf(hi) + mp.mpf(lo)

    def kn_debye(n, x):
        z = x / n
        r = mp.sqrt(n * n + x * x)
        p = n / r
        eta_value = mp.sqrt(1 + z * z) - mp.asinh(1 / z)
        series = mp.mpf(1)
        for k in range(1, DEBYE_TERMS + 1):
            uk = poly(u[k], p)
            series += (-1) ** k * uk / n**k
        return mp.sqrt(mp.pi / (2 * r)) * mp.exp(-n * eta_value) * series

    def yn_airy(n, x):
        nn = mp.mpf(n)
        y = (nn - x) * (nn + x) / (nn * nn)
        zeta = y * poly(g_series, y)
        pref = poly(p_series, y)
        cbrt = nn ** (mp.mpf(1) / 3)
        t = cbrt * cbrt * zeta
        sa = mp.mpf(1)
        sb = mp.mpf(0)
        for k, coefficients in enumerate(a_series):
            sa += poly(coefficients, y) / nn ** (2 * k + 2)
        for k, coefficients in enumerate(b_series):
            sb += poly(coefficients, y) / nn ** (2 * k)
        bi = mp.airybi(t)
        bip = mp.airybi(t, derivative=1)
        ai = mp.airyai(t)
        aip = mp.airyai(t, derivative=1)
        yn = -pref * (bi * sa / cbrt + bip * sb / (nn * cbrt * cbrt))
        jn = pref * (ai * sa / cbrt + aip * sb / (nn * cbrt * cbrt))
        return yn, mp.sqrt(jn * jn + yn * yn)

    def add(kind, signed_n, n_abs, x_value, direct):
        x_hi, x_lo = pair(x_value)
        x = as_mp(x_hi, x_lo)
        if kind == "K":
            ref = mp.besselk(n_abs, x) if direct else kn_debye(mp.mpf(n_abs), x)
            scale = abs(ref)
            if direct and n_abs == 1000:
                check = kn_debye(mp.mpf(n_abs), x)
                assert abs(check / ref - 1) < mp.mpf(10) ** -50, (n_abs, x, check, ref)
        else:
            if direct:
                ref = mp.bessely(n_abs, x)
                jn = mp.besselj(n_abs, x)
                scale = mp.sqrt(jn * jn + ref * ref)
                # The Airy form is independently checked in its transition scaling; points
                # deeper in the subcritical region exercise the Debye path against mpmath.
                if n_abs == 1000 and abs(x - n_abs) <= 40 * mp.root(n_abs, 3):
                    airy_ref, _ = yn_airy(n_abs, x)
                    assert abs(airy_ref - ref) < mp.mpf(10) ** -24 * scale, (
                        n_abs, x, airy_ref, ref
                    )
            else:
                ref, scale = yn_airy(n_abs, x)
            if signed_n < 0 and n_abs & 1:
                ref = -ref
        ref_hi, ref_lo = pair(ref)
        rows.append(
            ",".join(
                (
                    kind,
                    str(signed_n),
                    bits(x_hi),
                    bits(x_lo),
                    bits(ref_hi),
                    bits(ref_lo),
                    bits(float(scale)),
                )
            )
        )

    # Direct mpmath references pin the recurrence/Debye boundary and independently check the
    # asymptotic formulas. Offsets keep K_n near its finite range around eta(z0) = 0.
    for n in (999, 1000):
        for delta in (-30, -1, 0, 1, 30):
            add("K", n, n, z0 * n + delta, True)
        add("K", n, n, mp.mpf(n) / 2, True)
        for multiple in (-3, -2, 0, 2, 3):
            add("Y", n, n, mp.mpf(n) + multiple * mp.root(n, 3), True)

    # Y at the top of the f64 range, where x + sqrt(x^2 - n^2) overflows (direct mpmath values;
    # Arb agrees to 1e-30 relative).
    for n in (1000, 10**6):
        for x in (float.fromhex("0x1.fffffffffffffp+1023"), float.fromhex("0x1.fffffffffffffp+1022"),
                  2.0**1000):
            add("Y", n, n, mp.mpf(x), True)

    # Keep the subcritical Y_1000 row from the general findings regression under Arb too.
    add("Y", 1000, 1000, mp.mpf(float.fromhex("0x1.75e73a4cf9f89p+8")), True)

    # A subnormal K result: the double-double's low word cannot retain 106-bit relative
    # precision once both result words are limited by the binary64 subnormal spacing.
    subnormal_x = mp.mpf(float.fromhex("0x1.1cd53b49794c0p+10"))
    subnormal_x += mp.mpf(float.fromhex("0x1.0000000000000p-44"))
    add("K", 999, 999, subnormal_x, True)

    # High-order K, including the extreme i64 magnitude where the x low word resolves the
    # cancellation in n*eta. The reference evaluates DLMF 10.41.4 at 600-bit precision.
    for n_abs, signed_n in (
        (1001, 1001),
        (5000, 5000),
        (16384, 16384),
        (1 << 20, 1 << 20),
        (1 << 53, 1 << 53),
        (1 << 63, -(1 << 63)),
    ):
        for delta in (-1, 0, 1):
            add("K", signed_n, n_abs, z0 * n_abs + delta, False)

    # The Airy-type reference uses mpmath's Ai/Bi and the power series in y. Samples straddle
    # the implementation's n=16384 switch and reach the largest signed order.
    for n_abs, signed_n in (
        (1001, 1001),
        (2000, 2000),
        (5000, 5000),
        (10000, 10000),
        (16383, 16383),
        (16384, 16384),
        (1 << 20, 1 << 20),
        (1 << 53, 1 << 53),
        ((1 << 63) - 1, (1 << 63) - 1),
        (1 << 63, -(1 << 63)),
    ):
        for multiple in (-3, -2, 0, 2, 3):
            add(
                "Y",
                signed_n,
                n_abs,
                mp.mpf(n_abs) + multiple * mp.root(n_abs, 3),
                n_abs <= 1001,
            )

    header = [
        f"# Generated with python-flint {flint.__version__}, mpmath {mp.__version__}, Python {platform.python_version()}.",
        "# Direct mpmath Bessel values for |n| <= 1001; 600-bit DLMF Debye/Airy values thereafter.",
        "# Df64 references are hi+lo; Y tolerance uses M_n = sqrt(J_n^2 + Y_n^2).",
        "# kind,n,x_hi_bits,x_lo_bits,ref_hi_bits,ref_lo_bits,scale_bits",
    ]
    return "\n".join([*header, *rows]) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--tables-only", action="store_true")
    parser.add_argument("--fixture-only", action="store_true")
    args = parser.parse_args()
    with mp.workprec(PREC):
        if args.fixture_only:
            outputs = [(DATA, fixture())]
        else:
            outputs = [(TABLES, tables())]
            if not args.tables_only:
                outputs.append((DATA, fixture()))
    for path, content in outputs:
        if args.check:
            if path.read_text() != content:
                raise SystemExit(f"{path} differs from regenerated data")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
