# /// script
# requires-python = ">=3.11"
# dependencies = ["python-flint==0.9.0"]
# ///
"""Generate or check the double-double tables of I_0, I_1, K_0, K_1 and their fixture (#12).

Run with `uv run scripts/gen_bessel_ik_df64.py --check` to check the committed outputs.

The `Df64` kernels of `generic/bessel.rs` evaluate fixed polynomials whose coefficients are
rounded once to two words (`hi + lo`) from exact or 400-bit values; the high-order coefficients,
whose terms are below about `2^-56` of the result, are kept in one word and summed in `f64`
(Horner's rule with the high word of the variable, or of its square where the even and odd
parts are evaluated as two chains). Mathematical sources (NIST DLMF chapter 10;
nothing is translated from another library):

* Power series (10.25.2, 10.31.1, 10.31.2) in `z = x^2/4`, with exact rational coefficients:
  `I_0 = sum z^k/(k!)^2`, `I_1 = (x/2) sum z^k/(k!(k+1)!)`, and for `K_0`, `K_1` the harmonic
  sums `sum H_k z^k/(k!)^2` and `sum (H_k + H_(k+1)) z^k/(2 k!(k+1)!)`. Every coefficient is
  positive; for each bound `Z` of `z` the number of terms and the start of the one-word tail are
  the smallest that keep the truncated remainder below `2^-113` and the `f64` tail's rounding
  below `2^-112` of the sum at `z = Z` (both ratios grow with `z`, so `Z` is the worst case).
* Chebyshev interpolants of `exp(x) K_nu(x)` on `(1, 40]` and of `exp(-x) I_nu(x)` on `(4, 40]`
  (10.32.9 and 10.32.2 show both analytic in the right half plane): four pieces per octave
  `[2^e (1 + m/4), 2^e (1 + (m+1)/4)]`, in the variable `s = (x - c) 8 / 2^e` on `[-1, 1]`,
  converted to the monomial basis in `s`. The degree is the smallest whose interpolant is
  within `2^-113` relative on 81 points; the stored polynomial (two-word head, one-word tail) is
  then checked within `2^-106` relative (the rounding of the coefficients to two words)
  on 401 points against Arb.
* Hankel's expansions (10.40.1, 10.40.2) for `x > 40`: `a_k(nu)` exact, the number of terms
  per range of `x` the smallest whose first neglected term is below `2^-114`, which bounds the
  remainder of `K` (10.40(ii)); `I` adds a term of order `exp(-2x) < 2^-115`.

The fixture pins `Df64` values of `i0`, `i0e`, `i1`, `i1e`, `k0`, `k0e`, `k1`, `k1e` and `kn`
(orders below the Debye switch) against Arb (adaptive precision, radius below `2^-140` of the
value) on dense random two-word arguments, every switch point and piece boundary with
`lo = +-ulp/4` neighbours, and the audit's hard points (`kn` for orders 0 to 999).
"""

import argparse
from fractions import Fraction
import math
from pathlib import Path
import platform
import random
import struct

import flint
from flint import arb, ctx

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "crates/tsci-specials/src/generic/bessel/ik_tables.rs"
DATA = ROOT / "crates/tsci-specials/tests/data/bessel_ik_df64.csv"
PREC = 400
# Bounds `Z` of `z = x^2/4` for the power series: `x <= 1/4, 1, 2, 4`.
TAYLOR_Z = [Fraction(1, 64), Fraction(1, 4), Fraction(1), Fraction(4)]
# Lower bounds of the ranges of `x` of Hankel's expansions (the last range is unbounded).
HANKEL_X = [40, 44, 48, 56, 64, 80, 96, 128, 192, 256, 512, 1024, 4096, 2**16, 2**24, 2**36, 2**56]
HANKEL_TERMS = 64
# Pieces: (first octave, last octave) and the end of the last piece.
K_OCTAVES = (0, 5)
I_OCTAVES = (2, 5)
FIT_END = 40
# Orders of `kn` in the fixture (all below the Debye switch at 1000).
KN_ORDERS = [0, 1, 2, 3, 5, 10, 20, 31, 32, 100, 500, 999]


def dd(v):
    """Two words of an arb or Fraction value."""
    if isinstance(v, Fraction):
        hi = float(v)
        return hi, float(v - Fraction(hi))
    hi = float(v.mid())
    return hi, float((v - arb(hi)).mid())


def exact(h, lo=0.0):
    return arb(h) + arb(lo)


def ref(fn, x, nu, scaled):
    """`fn_nu(x)` (`fn` "I" or "K"; `x` an exact arb) to a radius below 2^-140 of the value."""
    old = ctx.prec
    try:
        for p in (256, 512, 1024, 2048, 4096, 8192):
            ctx.prec = p
            v = x.bessel_i(nu, scaled=scaled) if fn == "I" else x.bessel_k(nu, scaled=scaled)
            if v.mid() != 0 and v.rad() < abs(v.mid()) * arb(2) ** -140:
                return v
            if v.mid() == 0 and v.rad() == 0:
                return v
        raise ValueError((fn, nu, x, scaled, v))
    finally:
        ctx.prec = old


# ---------------------------------------------------------------------------
# Power series.
# ---------------------------------------------------------------------------


def factorial(k):
    f = 1
    for i in range(2, k + 1):
        f *= i
    return f


def harmonic(k):
    return sum((Fraction(1, i) for i in range(1, k + 1)), Fraction(0))


def series_coefficients(name, count):
    out = []
    for k in range(count):
        if name == "I0":
            out.append(Fraction(1, factorial(k) ** 2))
        elif name == "I1":
            out.append(Fraction(1, factorial(k) * factorial(k + 1)))
        elif name == "H0":
            out.append(harmonic(k) / factorial(k) ** 2)
        else:
            out.append((harmonic(k) + harmonic(k + 1)) / (2 * factorial(k) * factorial(k + 1)))
    return out


def taylor_cut(c, z):
    """(D, N): terms 0..=N, the one-word tail from D, for z up to Z (see the docstring)."""
    terms = [ck * z**k for k, ck in enumerate(c)]
    total = sum(terms)
    n = next(n for n in range(len(c) - 1) if sum(terms[n + 1:]) <= total / 2**113)
    assert terms[-1] < total / 2**200, "series table too short"
    d = next(d for d in range(n + 2)
             if sum((3 * (k - d) + 1) * terms[k] for k in range(d, n + 1)) / 2**53 <= total / 2**112)
    return d, n


# ---------------------------------------------------------------------------
# Chebyshev pieces.
# ---------------------------------------------------------------------------


def pieces(octaves):
    out = []
    for e in range(octaves[0], octaves[1] + 1):
        for m in range(4):
            lo = Fraction(2**e) * (1 + Fraction(m, 4))
            if lo >= FIT_END:
                break
            out.append((e, lo, lo + Fraction(2**e, 4)))
    return out


def chebyshev_to_monomial(a):
    t = [[Fraction(1)], [Fraction(0), Fraction(1)]]
    for k in range(2, len(a)):
        p = [Fraction(0)] + [2 * v for v in t[k - 1]]
        for i, v in enumerate(t[k - 2]):
            p[i] -= v
        t.append(p)
    mono = [arb(0)] * len(a)
    for k, ak in enumerate(a):
        for i, v in enumerate(t[k]):
            if v:
                mono[i] += ak * int(v)
    return mono


def horner(coefficients, s):
    p = arb(0)
    for cf in reversed(coefficients):
        p = p * s + cf
    return p


def fit_piece(fn, nu, e, lo, hi, start):
    c = (lo + hi) / 2
    hw = Fraction(2**e, 8)
    scaled = True
    # Midpoints only: the radius 2^-140 would grow with the 2^n of the monomial conversion.
    f = lambda s: arb(ref(fn, arb(float(c)) + arb(float(hw)) * s, nu, scaled).mid())  # noqa: E731
    grid = [arb(j) / 40 for j in range(-40, 41)]
    fgrid = [f(s) for s in grid]
    for n in range(start, 60):
        m = n + 1
        nodes = [(arb.pi() * (2 * j + 1) / (2 * m)).cos() for j in range(m)]
        vals = [f(t) for t in nodes]
        a = []
        for k in range(m):
            s = sum((vals[j] * (arb.pi() * k * (2 * j + 1) / (2 * m)).cos() for j in range(m)), arb(0))
            a.append(s * (2 if k else 1) / m)
        mono = chebyshev_to_monomial(a)
        err = max(abs(horner(mono, s) / v - 1) for s, v in zip(grid, fgrid))
        if err < arb(2) ** -113:
            break
    else:
        raise ValueError((fn, nu, lo, hi))
    fmin = min(abs(v) for v in fgrid)
    absa = [abs(v) for v in mono]
    d = next(d for d in range(n + 2)
             if sum(((3 * (k - d) + 1) * absa[k] for k in range(d, n + 1)), arb(0)) / arb(2) ** 53
             <= fmin / arb(2) ** 112)
    head = [dd(v) for v in mono[:d]]
    tail = [float(v.mid()) for v in mono[d:]]
    stored = [exact(h, l) for h, l in head] + [arb(t) for t in tail]
    dense = [arb(j) / 200 for j in range(-200, 201)]
    worst = max(abs(horner(stored, s) / f(s) - 1) for s in dense)
    assert worst < arb(2) ** -106, (fn, nu, lo, hi, worst)
    return {"c": float(c), "inv_hw": float(1 / hw), "head": head, "tail": tail, "n": n,
            "lo": lo, "hi": hi, "worst": float(worst.mid())}


# ---------------------------------------------------------------------------
# Hankel's expansion.
# ---------------------------------------------------------------------------


def hankel_coefficients(nu, count):
    out = [Fraction(1)]
    for k in range(1, count):
        out.append(out[-1] * (4 * nu * nu - (2 * k - 1) ** 2) / (8 * k))
    return out


def hankel_cut(a, x0):
    """(D, N) for x >= x0: the sum to N (inclusive), one-word tail from D."""
    t = [abs(ak) / Fraction(x0) ** k for k, ak in enumerate(a)]
    n = next(n for n in range(len(a) - 1) if t[n + 1] <= Fraction(1, 2**114))
    assert all(t[k + 1] <= t[k] for k in range(n + 1)), "terms must decrease up to the cut"
    d = next(d for d in range(n + 2)
             if sum((3 * (k - d) + 1) * t[k] for k in range(d, n + 1)) / 2**53 <= Fraction(9, 10) / 2**112)
    return d, n


# ---------------------------------------------------------------------------
# Output.
# ---------------------------------------------------------------------------


def fmt_pairs(name, doc, pairs):
    lines = [f"/// {doc}", "#[rustfmt::skip]", f"pub(super) const {name}: [(f64, f64); {len(pairs)}] = ["]
    lines += [f"    ({h!r}, {l!r})," for h, l in pairs]
    lines.append("];")
    return lines


def fmt_cuts(name, doc, cuts, bounds):
    lines = [f"/// {doc}", "#[rustfmt::skip]", f"pub(super) const {name}: [(f64, usize, usize); {len(cuts)}] = ["]
    lines += [f"    ({float(b)!r}, {d}, {n})," for b, (d, n) in zip(bounds, cuts)]
    lines.append("];")
    return lines


def fmt_pieces(name, doc, ps):
    lines = [f"/// {doc}", "#[rustfmt::skip]", f"pub(super) const {name}: [Piece; {len(ps)}] = ["]
    for p in ps:
        lines.append(f"    // [{float(p['lo'])}, {float(p['hi'])}]: degree {p['n']}, max error {p['worst']:.2e}")
        lines.append(f"    Piece {{ c: {p['c']!r}, inv_hw: {p['inv_hw']!r}, head: &[")
        lines += [f"        ({h!r}, {l!r})," for h, l in p["head"]]
        lines.append("    ], tail: &[")
        lines += [f"        {t!r}," for t in p["tail"]]
        lines.append("    ] },")
    lines.append("];")
    return lines


def tables():
    lines = [
        "//! Tables of `I_0`, `I_1`, `K_0`, `K_1` for the double-double kernels (DLMF 10.25.2,",
        "//! 10.31.1-2, 10.40.1-2 and Chebyshev interpolants). Generated by",
        "//! scripts/gen_bessel_ik_df64.py; see its docstring for the method and the error checks.",
        "",
        "/// A polynomial `sum a_k s^k` in `s = (x - c) inv_hw` on `[-1, 1]`: `head` holds",
        "/// `a_0 .. a_(D-1)` in two words, `tail` the rest in one.",
        "pub(super) struct Piece {",
        "    pub(super) c: f64,",
        "    pub(super) inv_hw: f64,",
        "    pub(super) head: &'static [(f64, f64)],",
        "    pub(super) tail: &'static [f64],",
        "}",
        "",
    ]
    count = 40
    docs = {
        "I0": "`1/(k!)^2`",
        "I1": "`1/(k!(k+1)!)`",
        "H0": "`H_k/(k!)^2`",
        "H1": "`(H_k + H_(k+1))/(2 k!(k+1)!)`",
    }
    for name in ("I0", "I1", "H0", "H1"):
        c = series_coefficients(name, count)
        bounds = TAYLOR_Z if name.startswith("I") else TAYLOR_Z[:2]
        cuts = [taylor_cut(c, z) for z in bounds]
        length = max(n for _, n in cuts) + 1
        lines += fmt_pairs(f"SERIES_{name}", f"{docs[name]} for `k = 0..{length}`, rounded from the exact rational.",
                           [dd(v) for v in c[:length]])
        lines.append("")
        lines += fmt_cuts(f"CUTS_{name}", "`(Z, D, N)`: for `z <= Z` the terms `0..=N`, in one word from `D`.",
                          cuts, bounds)
        lines.append("")
    for nu in (0, 1):
        a = hankel_coefficients(nu, HANKEL_TERMS)
        cuts = [hankel_cut(a, x0) for x0 in HANKEL_X]
        length = max(n for _, n in cuts) + 1
        lines += fmt_pairs(f"HANKEL_{nu}", f"`a_k({nu})` of DLMF 10.17.1 for `k = 0..{length}`, rounded from the exact rational.",
                           [dd(v) for v in a[:length]])
        lines.append("")
        lines += fmt_cuts(f"HANKEL_CUTS_{nu}", "`(X, D, N)`: for `x >= X` the terms `0..=N`, in one word from `D`.",
                          cuts, HANKEL_X)
        lines.append("")
    for fn, octaves, what in (("K", K_OCTAVES, "exp(x) K_{nu}(x)"), ("I", I_OCTAVES, "exp(-x) I_{nu}(x)")):
        for nu in (0, 1):
            ps, start = [], 14
            for e, lo, hi in pieces(octaves):
                p = fit_piece(fn, nu, e, lo, hi, start)
                start = max(12, p["n"] - 4)
                ps.append(p)
            first = float(ps[0]["lo"])
            lines += fmt_pieces(f"{fn}{nu}_PIECES",
                                f"`{what.format(nu=nu)}` on `({first}, {FIT_END}]`, four pieces per octave.", ps)
            lines.append("")
    return "\n".join(lines)


def bits(x):
    return struct.pack(">d", x).hex()


def neighbours(t):
    """Two-word arguments straddling `t`: `t` and `t +- ulp(t)/4`."""
    u = math.ulp(t)
    return [(t, 0.0), (t, u / 4), (t, -u / 4)]


def fixture():
    rng = random.Random(20261202)
    rows = []
    # Switch points of each family: series/fit (x = 4 for I, 1 for K), the series bounds
    # x = 2 sqrt(Z), every piece boundary, every Hankel bound, and the audit's branch points.
    common = {float(x) for x in HANKEL_X} | {700.0}
    i_switch = common | {0.25, 1.0, 2.0, 4.0, 713.987, 715.0, 720.0}
    k_switch = common | {0.25, 1.0, 705.0, 745.0, 760.0}
    for _, lo, hi in pieces(I_OCTAVES):
        i_switch |= {float(lo), float(hi)}
    for _, lo, hi in pieces(K_OCTAVES):
        k_switch |= {float(lo), float(hi)}
    hard = [1e-300, 1e-150, 1e-20, 3e-8, 0.5, 8.0, 705.342, 708.39, 713.9876, 713.9877, 715.3,
            744.0, 745.13, 745.2, 1e5, 1e10, 1e300]

    def random_pair(lo, hi):
        x = math.exp(rng.uniform(math.log(lo), math.log(hi)))
        return x, rng.uniform(-0.5, 0.5) * math.ulp(x)

    def sample(count_small, count_large):
        return ([random_pair(1e-3, 50.0) for _ in range(count_small)]
                + [random_pair(50.0, 760.0) for _ in range(count_large)]
                + [random_pair(1e-30, 1e-3) for _ in range(4)])

    for func, fn, nu, scaled in (("i0", "I", 0, False), ("i0e", "I", 0, True), ("i1", "I", 1, False),
                                 ("i1e", "I", 1, True), ("k0", "K", 0, False), ("k0e", "K", 0, True),
                                 ("k1", "K", 1, False), ("k1e", "K", 1, True)):
        switch = i_switch if fn == "I" else k_switch
        points = [p for t in sorted(switch) for p in neighbours(t)]
        points += [(h, 0.0) for h in hard] + sample(32, 8)
        for h, lo in points:
            if not scaled and h > (713.0 if fn == "I" else 700.0):
                continue
            rh, rl = dd(ref(fn, exact(h, lo), nu, scaled))
            rows.append(f"{func},0,{bits(h)},{bits(lo)},{bits(rh)},{bits(rl)}")
    # One neighbour per switch point of K_0 and K_1 (alternating sides).
    k_points = [neighbours(t)[1 + i % 2] for i, t in enumerate(sorted(k_switch)) if t <= 64.0]
    for n in KN_ORDERS:
        points = k_points + sample(24, 4)
        if n >= 100:
            points += [random_pair(n / 6, 3.0 * n) for _ in range(24)]
        points += [(float(n * f), 0.0) for f in (0.3, 0.6627, 1.0, 1.5, 3.0) if n]
        for h, lo in points:
            v = ref("K", exact(h, lo), n, False)
            rh, rl = dd(v)
            # Finite results with a normal low word only (the test's allowance is relative).
            if rh == 0.0 or not math.isfinite(rh) or abs(rh) < 2.0**-960:
                continue
            rows.append(f"kn,{n},{bits(h)},{bits(lo)},{bits(rh)},{bits(rl)}")
    header = [
        f"# Generated by scripts/gen_bessel_ik_df64.py with python-flint {flint.__version__}, Python {platform.python_version()}.",
        "# Arb references (radius below 2^-140 of the value) for two-word arguments x = hi + lo.",
        "# func,n,x_hi_bits,x_lo_bits,ref_hi_bits,ref_lo_bits",
    ]
    return "\n".join([*header, *rows]) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--tables-only", action="store_true")
    parser.add_argument("--fixture-only", action="store_true")
    args = parser.parse_args()
    ctx.prec = PREC
    outputs = []
    if not args.fixture_only:
        outputs.append((TABLES, tables()))
    if not args.tables_only:
        outputs.append((DATA, fixture()))
    for path, content in outputs:
        if args.check:
            if path.read_text() != content:
                raise SystemExit(f"{path} differs from regenerated data")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
