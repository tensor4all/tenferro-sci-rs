# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.4.1", "python-flint==0.9.0"]
# ///
"""Generate or check the binary64 kernels of I0, I1, K0 and K1 and their fixture.

Run with `uv run scripts/gen_ik_f64.py --check` to check the committed outputs.

The kernels (`crates/tsci-specials/src/xsf/{i0,i1,k0,k1}.rs`) evaluate three representations, all
written here independently of Cephes from the DLMF:

* `0.5 <= x < 1024`: the scaled functions `exp(-x) I_n(x)` and `exp(x) K_n(x)` from a table of
  polynomials, eight intervals per octave, `[2^e (1 + q/8), 2^e (1 + (q + 1)/8))`. On each, the
  polynomial in `t = x - c` (`c` the midpoint, so `t` is exact) is the Chebyshev series of the
  function truncated after degree DEGREE (coefficients from Arb at Chebyshev nodes), in monomial
  form; its constant term is given in two words. The relative interval width is the same in
  every octave, so the same degree serves the logarithmic singularity of `K_n` at 0 and the
  `x^(-1/2)` behaviour of all four at infinity.
* `x < 0.5`: the power series (DLMF 10.25.2, 10.31.1, 10.31.2) in `y = x^2 / 4`, written as
  `I_0 = 1 + y P0(y)`, `I_1 = x (1/2 + y Q1(y))`,
  `K_0 = -ln(x) I_0(x) + G(y)` with `G = ln 2 I_0 + sum_k psi(k + 1) y^k / (k!)^2` and
  `K_1 = 1/x - x (-ln(x) (1/2 + y Q1(y)) + N(y))` with
  `N = ln 2 (1/2 + y Q1(y)) + (1/4) sum_k (psi(k + 1) + psi(k + 2)) y^k / (k! (k + 1)!)`.
  On `(0, 0.5)` both terms of `K_0` are positive (`-ln x > 0`, `G > 0.11`), and `x N` is at most
  a fifth of `K_1`, so neither loses digits to cancellation. The coefficients are the Taylor
  coefficients, each rounded once; the first omitted term is below 2^-62 for `y <= 1/16`.
* `x >= 1024`: Hankel's expansions (DLMF 10.40.1, 10.40.2) with ASYMPTOTIC_TERMS terms,
  `exp(-x) I_n(x) ~ (2 pi x)^(-1/2) sum_k (-1)^k a_k(n) / x^k` and
  `exp(x) K_n(x) ~ (pi / (2 x))^(1/2) sum_k a_k(n) / x^k` (10.17.1 for `a_k`), the prefactors
  folded into the coefficients; the first omitted term is below 2^-60 there.

The table midpoint values come from Arb (python-flint), at a precision raised until the radius is
below 2^-110 of the value, and are checked against mpmath (`besseli`, `besselk` at 60 digits) to
1e-30. The coefficients are regenerated at two working precisions and must be identical.

The fixture has the eight functions at each input. For `abs(x) < 1024`, values are rounded from
Arb balls once both endpoints round to the same binary64 (`I_1` and `exp(-x) I_1` below `2^-500`:
their series, exactly). For larger arguments, scaled values use a 12-term Arb evaluation of
DLMF 10.40.1/2 with a 16-times-first-omitted-term remainder enclosure; unscaled `I_n` is `inf`
and `K_n` is zero in this range. Every eighth row with `abs(x) <= 2000` is checked against
mpmath at 40 digits to 2^-52 (the rounding). The fixture covers the switches with their neighbours
(0.5, every interval of the table, 700, 709.78, 1024, `2^-40` for `K_1`, `2^-1021` for `I_1`),
the overflow of `I_n` and the underflow of `K_n`, subnormal arguments, and random arguments on
every range, a few of them negated.
"""

import argparse
from fractions import Fraction
import math
from pathlib import Path
import platform
import random
import subprocess
import struct
import sys

import flint
from flint import arb, ctx
import mpmath as mp


ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "i0": ROOT / "crates/tsci-specials/src/xsf/i0/coefficients.rs",
    "i1": ROOT / "crates/tsci-specials/src/xsf/i1/coefficients.rs",
    "k0": ROOT / "crates/tsci-specials/src/xsf/k0/coefficients.rs",
    "k1": ROOT / "crates/tsci-specials/src/xsf/k1/coefficients.rs",
}
DATA = ROOT / "crates/tsci-specials/tests/data/ik_f64.csv"
PER_OCTAVE = 8
DEGREE = 10
FIRST_OCTAVE = -1  # the table starts at 2^-1 = 0.5
OCTAVES = 11  # and ends at 2^10 = 1024
NODES = DEGREE + 10
SERIES_TERMS = 9
ASYMPTOTIC_TERMS = 7
REFERENCE_ASYMPTOTIC_TERMS = 12
FUNCTIONS = ("i0", "i0e", "i1", "i1e", "k0", "k0e", "k1", "k1e")
MAXLOG = 7.097827128933839730962063185871e2


def to_mpf(value):
    man, exp = value.mid().man_exp()
    return mp.ldexp(mp.mpf(int(man)), int(exp))


def ball(name, x, prec=128):
    """Arb's ball of the function at x > 0 (an arb or a float), radius below 2^-110 of the value
    or the ball within (0, 2^-1076) or above 2^1025; from the precision prec on."""
    while True:
        with ctx.workprec(prec):
            a = arb(x)
            order = int(name[1])
            if name[0] == "i":
                v = a.bessel_i(order, scaled=name.endswith("e"))
            else:
                v = a.bessel_k(order, scaled=name.endswith("e"))
            if v.is_finite() and v.mid() != 0 and v.rad() < abs(v.mid()) * arb(2) ** -110:
                return v, "value"
            if v.is_finite() and v > 0 and v < arb(2) ** -1076:
                return v, "zero"
            if v.is_finite() and v > arb(2) ** 1025:
                return v, "inf"
        prec *= 2
        assert prec <= 1 << 14, (name, x)


def exact(value):
    """An arf (exact) as a Fraction."""
    man, exp = value.man_exp()
    return Fraction(int(man)) * Fraction(2) ** int(exp)


def round_exact(q):
    """The binary64 nearest to the positive Fraction q (Python's division is correctly rounded,
    subnormals included); inf above the overflow threshold."""
    try:
        return q.numerator / q.denominator
    except OverflowError:
        return math.inf


def reference(name, x):
    """The binary64 reference of the function at the binary64 x (both signs): Arb's ball, at a
    precision raised until both of its ends round to the same binary64 (at an odd subnormal
    x, I_1(x) = x/2 (1 + x^2/8 + ...) sits within 2^-2150 of a rounding tie)."""
    if name[0] == "k" and x < 0:
        return math.nan
    if abs(x) >= 1024.0:
        if not name.endswith("e"):
            value = math.inf if name[0] == "i" else 0.0
        else:
            value = reference_asymptotic(name, abs(x))
        if name[1] == "1" and x < 0:
            value = -value
        return value
    if name[:2] == "i1" and 0 < abs(x) < 2.0**-500:
        # Arb's ball keeps a relative radius of about x^2 here, which cannot separate the value
        # from the tie of an odd subnormal x: the series, exactly, to O(x^4) (DLMF 10.25.2 and
        # exp(-x) I_1(x) = x/2 - x^2/2 + 5 x^3/16 - ...).
        z = Fraction(abs(x))
        q = z / 2 + z**3 / 16 if name == "i1" else z / 2 - z**2 / 2 + 5 * z**3 / 16
        value = round_exact(q)
        return -value if x < 0 else value
    prec = 128
    while True:
        v, kind = ball(name, abs(x), prec)
        if kind == "zero":
            value = 0.0
            break
        if kind == "inf":
            value = math.inf
            break
        lo, hi = round_exact(exact(v.lower())), round_exact(exact(v.upper()))
        if lo == hi:
            value = lo
            break
        prec *= 2
        assert prec <= 1 << 14, (name, x)
    if name[1] == "1" and x < 0:
        value = -value
    return value


def reference_asymptotic(name, x):
    """Arb enclosure of the scaled DLMF 10.40.1/2 series, including its remainder."""
    order = int(name[1])
    kind = name[0]
    z = arb(x)
    a = Fraction(1)
    series = arb(0)
    for k in range(REFERENCE_ASYMPTOTIC_TERMS):
        term = arb(a.numerator) / arb(a.denominator) / z**k
        series += -term if kind == "i" and k % 2 else term
        a *= Fraction(4 * order * order - (2 * k + 1) ** 2, (k + 1) * 8)

    prefactor = ((arb(1) / (2 * arb.pi() * z)).sqrt() if kind == "i"
                 else (arb.pi() / (2 * z)).sqrt())
    approximation = prefactor * series
    first_omitted = arb(abs(a.numerator)) / arb(a.denominator) / z**REFERENCE_ASYMPTOTIC_TERMS
    # DLMF 10.40(ii) bounds K's real-positive remainder by the first omitted term. For I,
    # 10.40(iii), via 10.34.3, gives the corresponding bound from rotated K remainders;
    # 16 times the first omitted term covers the variation and exponential factors for n=0,1.
    enclosed = approximation + arb(0, 16 * prefactor * first_omitted)
    lo, hi = round_exact(exact(enclosed.lower())), round_exact(exact(enclosed.upper()))
    if lo != hi:
        # The enclosure can straddle a rounding midpoint. Its radius is still much smaller than
        # 2^-100 relative at x >= 1024, so the midpoint gives a reference within that bound.
        assert enclosed.rad() < abs(enclosed.mid()) * arb(2) ** -100, (name, x, enclosed)
        return round_exact(exact(enclosed.mid()))
    return lo


def check_mpmath(name, c):
    with mp.workdps(60):
        x = mp.mpf(c)
        n = int(name[1])
        if name[0] == "i":
            want = mp.besseli(n, x) * mp.exp(-x)
        else:
            want = mp.besselk(n, x) * mp.exp(x)
        got = to_mpf(ball(name, c)[0])
        assert abs(got / want - 1) < mp.mpf(10) ** -30, (name, c)


def check_fixture(name, x, value):
    if not (math.isfinite(value) and value != 0 and abs(value) >= 2.0**-1022):
        return
    with mp.workdps(40):
        z = mp.mpf(x)
        n = int(name[1])
        f = mp.besseli(n, z) if name[0] == "i" else mp.besselk(n, z)
        if name.endswith("e"):
            f *= mp.exp(-abs(z)) if name[0] == "i" else mp.exp(z)
        assert abs(f / value - 1) < 2.0**-52, (name, x, value, f)


def chebyshev_monomial(name, c, h):
    """Monomial coefficients in t = x - c of the Chebyshev series on [c - h, c + h], degree DEGREE."""
    pi = arb.pi()
    angles = [pi * (k + arb(1) / 2) / NODES for k in range(NODES)]
    # The nodes are exact (their midpoints): the scaled K of Arb widens an input radius by exp(2x).
    values = [ball(name, arb((arb(c) + arb(h) * a.cos()).mid()))[0] for a in angles]
    b = []
    for j in range(DEGREE + 1):
        s = sum((values[k] * (j * angles[k]).cos() for k in range(NODES)), arb(0))
        b.append(s * 2 / NODES)
    b[0] /= 2
    # T_j(u) in monomials of u = t / h.
    cheb = [[Fraction(1)], [Fraction(0), Fraction(1)]]
    while len(cheb) <= DEGREE:
        r = [Fraction(0)] + [2 * v for v in cheb[-1]]
        for i, v in enumerate(cheb[-2]):
            r[i] -= v
        cheb.append(r)
    mono = [arb(0)] * (DEGREE + 1)
    for j in range(DEGREE + 1):
        for i, v in enumerate(cheb[j]):
            if v:
                mono[i] += b[j] * v.numerator
    return [m / arb(h) ** i for i, m in enumerate(mono)]


def table(name):
    rows = []
    for e in range(FIRST_OCTAVE, FIRST_OCTAVE + OCTAVES):
        for q in range(PER_OCTAVE):
            a = math.ldexp(1.0, e)
            c = a * (1 + (q + 0.5) / PER_OCTAVE)
            h = a / (2 * PER_OCTAVE)
            mono = chebyshev_monomial(name, c, h)
            hi = float(mono[0])
            lo = float(mono[0] - hi)
            rows.append([c, hi, lo, *(float(m) for m in mono[1:])])
    return rows


def series():
    """Taylor coefficients of P0, Q1, G, N (ascending in y = x^2 / 4)."""
    ln2 = mp.log(2)
    fac = mp.factorial

    def psi(k):  # psi(k) for a positive integer k: H_(k-1) - gamma
        return mp.fsum(mp.mpf(1) / j for j in range(1, k)) - mp.euler

    p0 = [mp.mpf(1) / fac(k) ** 2 for k in range(1, SERIES_TERMS + 1)]
    q1 = [mp.mpf(1) / (2 * fac(k) * fac(k + 1)) for k in range(1, SERIES_TERMS + 1)]
    g = [(ln2 + psi(k + 1)) / fac(k) ** 2 for k in range(SERIES_TERMS)]
    n = [ln2 / (2 * fac(k) * fac(k + 1)) + (psi(k + 1) + psi(k + 2)) / (4 * fac(k) * fac(k + 1))
         for k in range(SERIES_TERMS)]
    # The first omitted terms, at y = 1/16, relative to the smallest value of each function.
    y = mp.mpf(1) / 16
    k = SERIES_TERMS + 1
    assert mp.mpf(1) / fac(k) ** 2 * y ** (k - 1) < mp.mpf(2) ** -62
    k = SERIES_TERMS
    assert (ln2 + psi(k + 1)) / fac(k) ** 2 * y**k < mp.mpf(2) ** -62 * g[0]
    words = lambda v: (float(v), float(v - mp.mpf(float(v))))
    return {
        "P0": [float(v) for v in p0],
        "Q1": [float(v) for v in q1],
        "G": (*words(g[0]), [float(v) for v in g[1:]]),
        "N": (*words(n[0]), [float(v) for v in n[1:]]),
    }


def asymptotic(kind, order):
    """Coefficients of Hankel's expansion with the prefactor folded in; the first in two words."""
    out = []
    for k in range(ASYMPTOTIC_TERMS + 1):
        a = Fraction(1)
        for j in range(1, k + 1):
            a *= 4 * order * order - (2 * j - 1) ** 2
        a /= math.factorial(k) * 8**k
        if kind == "i":
            a *= (-1) ** k
        out.append(a)
    # The first omitted term at x = 1024, relative to the first.
    assert abs(out[-1]) / Fraction(1024) ** ASYMPTOTIC_TERMS < Fraction(1, 2**60)
    pref = 1 / mp.sqrt(2 * mp.pi) if kind == "i" else mp.sqrt(mp.pi / 2)
    values = [pref * mp.mpf(a.numerator) / a.denominator for a in out[:-1]]
    hi = float(values[0])
    return hi, float(values[0] - mp.mpf(hi)), [float(v) for v in values[1:]]


def fmt(v):
    return repr(v)


def render_table(name, rows):
    width = 3 + DEGREE
    lines = [
        f"/// `{name}` on `[0.5, 1024)`: row `8 (e + 1) + q` is for `x` in `[2^e (1 + q/8), 2^e (1 + (q + 1)/8))`,",
        "/// `[c, a0_hi, a0_lo, a1, ..., a10]`, the polynomial `a0 + a1 t + ... + a10 t^10` in `t = x - c`.",
        "#[rustfmt::skip]",
        f"pub(super) const {name.upper()}_TABLE: [[f64; {width}]; {len(rows)}] = [",
        *(f"    [{', '.join(fmt(v) for v in row)}]," for row in rows),
        "];",
    ]
    return lines


def render_poly(name, doc, values):
    return [
        f"/// {doc}",
        "#[rustfmt::skip]",
        f"pub(super) const {name}: [f64; {len(values)}] = [{', '.join(fmt(v) for v in values)}];",
    ]


def render_words(name, doc, hi, lo, rest):
    return [
        f"/// {doc}",
        f"pub(super) const {name}_HI: f64 = {fmt(hi)};",
        f"pub(super) const {name}_LO: f64 = {fmt(lo)};",
        "#[rustfmt::skip]",
        f"pub(super) const {name}: [f64; {len(rest)}] = [{', '.join(fmt(v) for v in rest)}];",
    ]


def sources():
    with ctx.workprec(256), mp.workdps(90):
        tables = {name: table(name) for name in ("i0e", "i1e", "k0e", "k1e")}
        poly = series()
        asym = {(kind, n): asymptotic(kind, n) for kind in "ik" for n in (0, 1)}
    with ctx.workprec(512), mp.workdps(160):
        assert tables == {name: table(name) for name in ("i0e", "i1e", "k0e", "k1e")}
        assert poly == series()
        assert asym == {(kind, n): asymptotic(kind, n) for kind in "ik" for n in (0, 1)}
    for name, rows in tables.items():
        for row in rows:
            check_mpmath(name, row[0])
    header = "Generated by scripts/gen_ik_f64.py."
    out = {}
    hank_i = "Hankel's expansion (DLMF 10.40.1) of `sqrt(x) exp(-x) I_{n}(x)` in `1/x`; the first term in two words."
    hank_k = "Hankel's expansion (DLMF 10.40.2) of `sqrt(x) exp(x) K_{n}(x)` in `1/x`; the first term in two words."
    out["i0"] = [
        f"//! The binary64 tables of `I_0` (DLMF 10.25.2, 10.40.1). {header}",
        "",
        *render_table("i0e", tables["i0e"]),
        "",
        *render_poly("P0", "`P0(y) = (I_0(x) - 1) / y`, `y = x^2/4` (Taylor coefficients, ascending).", poly["P0"]),
        "",
        *render_words("ASYMPTOTIC", hank_i.format(n=0), *asym[("i", 0)]),
    ]
    out["i1"] = [
        f"//! The binary64 tables of `I_1` (DLMF 10.25.2, 10.40.1). {header}",
        "",
        *render_table("i1e", tables["i1e"]),
        "",
        *render_poly("Q1", "`Q1(y) = (I_1(x)/x - 1/2) / y`, `y = x^2/4` (Taylor coefficients, ascending).", poly["Q1"]),
        "",
        *render_words("ASYMPTOTIC", hank_i.format(n=1), *asym[("i", 1)]),
    ]
    out["k0"] = [
        f"//! The binary64 tables of `K_0` (DLMF 10.31.2, 10.40.2). {header}",
        "",
        *render_table("k0e", tables["k0e"]),
        "",
        *render_words("G", "`G(y) = K_0(x) + ln(x) I_0(x)`, `y = x^2/4` (Taylor coefficients, ascending; the first in two words).", *poly["G"]),
        "",
        *render_words("ASYMPTOTIC", hank_k.format(n=0), *asym[("k", 0)]),
    ]
    out["k1"] = [
        f"//! The binary64 tables of `K_1` (DLMF 10.31.1, 10.40.2). {header}",
        "",
        *render_table("k1e", tables["k1e"]),
        "",
        *render_words("N", "`N(y) = (1/x - K_1(x))/x + ln(x) I_1(x)/x`, `y = x^2/4` (Taylor coefficients, ascending; the first in two words).", *poly["N"]),
        "",
        *render_words("ASYMPTOTIC", hank_k.format(n=1), *asym[("k", 1)]),
    ]
    return {name: "\n".join(lines) + "\n" for name, lines in out.items()}


def bits(x):
    return struct.pack(">d", x).hex()


def neighbors(x, k=2):
    out = [x]
    lo = hi = x
    for _ in range(k):
        lo = math.nextafter(lo, -math.inf)
        hi = math.nextafter(hi, math.inf)
        out += [lo, hi]
    return out


def arguments():
    xs = set()
    # The switches.
    edges = [0.5, 700.0, MAXLOG, 1024.0, 2.0**-40, 2.0**-1021]
    for e in range(FIRST_OCTAVE, FIRST_OCTAVE + OCTAVES):
        edges += [math.ldexp(1.0 + q / PER_OCTAVE, e) for q in range(1, PER_OCTAVE)]
    edges += [math.ldexp(1.0, e) for e in range(FIRST_OCTAVE, FIRST_OCTAVE + OCTAVES + 1)]
    for x in edges:
        xs.update(neighbors(x))
    # The overflow of I_0 and I_1 (713.987...) and the underflow of K_0, K_1 to 0 (745.1...).
    for x in (713.98, 713.987, 713.9869, 713.99, 745.0, 745.13, 745.2, 746.0):
        xs.update(neighbors(x, 1))
    # Subnormal and tiny arguments.
    xs.update(float.fromhex(h) for h in ("0x0.0000000000001p-1022", "0x0.0000000000002p-1022",
                                          "0x0.0000000000003p-1022", "0x0.00000000003e9p-1022",
                                          "0x0.8000000000001p-1022", "0x0.fffffffffffffp-1022",
                                          "0x1p-1022", "0x1.0000000000001p-1022"))
    rng = random.Random(20261202)
    log_uniform = lambda a, b: math.exp(rng.uniform(math.log(a), math.log(b)))
    xs.update(log_uniform(2.0**-1074, 2.0**-40) for _ in range(48))
    xs.update(log_uniform(2.0**-40, 0.5) for _ in range(96))
    xs.update(log_uniform(0.5, 1024.0) for _ in range(400))
    xs.update(log_uniform(1024.0, 1e300) for _ in range(48))
    xs.update(rng.uniform(0.0, 20.0) for _ in range(160))
    xs.discard(0.0)
    xs = sorted(xs)
    negated = rng.sample(xs, 64)
    return xs + sorted(-x for x in negated)


def fixture(xs=None):
    lines = [
        f"# Generated 2026-12-02 with python-flint {flint.__version__}, mpmath {mp.__version__}, Python {platform.python_version()}.",
        "# Rounded from Arb (see scripts/gen_ik_f64.py); 0 and inf where the function underflows or",
        "# overflows, nan for K_n at negative arguments.",
        "# x_bits," + ",".join(f"{name}_bits" for name in FUNCTIONS),
    ]
    xs = arguments() if xs is None else xs
    with ctx.workprec(128):
        for i, x in enumerate(xs):
            values = [reference(name, x) for name in FUNCTIONS]
            if i % 8 == 0 and abs(x) <= 2000:
                for name, value in zip(FUNCTIONS, values):
                    check_fixture(name, x, value)
            lines.append(",".join([bits(x), *(bits(v) for v in values)]))
    return "\n".join(lines) + "\n"


def fixture_chunked(size=8):
    """Generate bounded Arb batches in short-lived processes, then join their CSV rows."""
    xs = arguments()
    header = None
    rows = []
    for start in range(0, len(xs), size):
        end = min(start + size, len(xs))
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--fixture-shard", f"{start}:{end}"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        if header is None:
            header = result[:4]
        rows.extend(result[4:])
    return "\n".join([*header, *rows]) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--fixture-only", action="store_true", help="regenerate only the Arb fixture")
    parser.add_argument("--fixture-shard", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.fixture_shard is not None:
        start, end = map(int, args.fixture_shard.split(":"))
        with mp.workdps(60):
            print(fixture(arguments()[start:end]), end="")
        raise SystemExit(0)
    outputs = [(DATA, fixture_chunked())] if args.fixture_only else [
        *((SOURCES[name], text) for name, text in sources().items()),
        (DATA, fixture_chunked()),
    ]
    for path, content in outputs:
        if args.check:
            if path.read_text() != content:
                raise SystemExit(f"{path} differs from regenerated data")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
