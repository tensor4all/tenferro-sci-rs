# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "scipy==1.16.3"]
# ///
"""References of itj0y0, it2j0y0, iti0k0, it2i0k0, itairy (mathematical), SciPy 1.16.3 parity,
and the quadrature table of `src/generic/bessel_integrals/tables.rs`.

uv run scripts/gen_bessel_integrals_reference.py [--check | --self-test]

The oracle is the Maclaurin series integrated term by term (x <= 200; x <= 40 for Airy), with
the bits that the alternating sums lose added to the working precision, and the integrated
asymptotic expansions beyond (their smallest term is below 2^-150 there). Every value is computed
at two precisions, which must agree to 2^-150 relative. The library uses neither the series in
its middle range: it evaluates Laplace integrals by the trapezoidal rule (tables.rs).

`--self-test` compares the oracle with second, independent formulas: numerical quadrature of
mpmath's besselj, bessely, besseli, besselk, airyai and airybi; the Struve-function closed forms
of DLMF 10.22.2 and 10.43.2 (up to x = 1e6); mpmath's Airy antiderivatives; the series against
the asymptotic expansions; and the Laplace integrals of the table against the oracle.

`--check` recomputes everything from the arguments listed by `points()` and compares it with the
committed files: arguments, mpmath values and the table must be identical. SciPy values agree to
1e-10 relative (libm and compiler differ between hosts), or to a tenth of the value's own error
where that is larger: several SciPy values here are what a cancellation left, and move with libm.

Tolerances of `tests/bessel_integrals.rs`, fixed here before the first run of the library:

* eps = 2^-52 (f64), 2^-104 (Df64).
* bound: |got - ref| <= 16 eps scale + 4 * 2^-1074.
* scale = |ref|, except for the outputs that oscillate through zero, where for abs(x) >= 1/4
  scale = max(|ref|, E(x)) with E the amplitude of the oscillation, at most 1:
  - y of itj0y0: E = min(1, sqrt(2/(pi abs(x))));
  - y of it2j0y0: E = min(1, sqrt(2/(pi abs(x))) / abs(x));
  - the integral of Bi(-t) (bnt for x > 0, bpt for x < 0): E = min(1, abs(x)^(-3/4) / sqrt(pi)).
* NaN, infinities and zeros must agree exactly (with their sign for zeros of odd outputs).

SciPy parity (SciPy's values come from Zhang and Jin's specfun, whose accuracy is much lower):
`scipy_tolerance` in the test, fixed from SciPy's own errors against this oracle
(`--scipy-errors` prints them).

SciPy supplies parity values, never mathematical truth.
"""

import argparse
import math
import platform
import random
from multiprocessing import Pool
from pathlib import Path

import mpmath as mp
import scipy
from scipy import special as sp

from reference_data import header, parse_csv, write_csv

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "crates/tsci-specials/tests/data"
TABLE = ROOT / "crates/tsci-specials/src/generic/bessel_integrals/tables.rs"
FUNCTIONS = ("itj0y0", "it2j0y0", "iti0k0", "it2i0k0", "itairy")
OUTPUTS = (
    "itj0y0_j", "itj0y0_y", "it2j0y0_j", "it2j0y0_y", "iti0k0_i", "iti0k0_k",
    "it2i0k0_i", "it2i0k0_k", "itairy_apt", "itairy_bpt", "itairy_ant", "itairy_bnt",
)
SERIES_MAX = 200
AIRY_SERIES_MAX = 40
# Quadrature step 1/PER_UNIT and number of nodes of tables.rs.
PER_UNIT = 25
NODES = 226


def lg(x):
    return mp.log(x / 2) + mp.euler


def guard(x):
    return 40 + int(1.45 * float(x))


# ---------------------------------------------------------------------------- series


def bessel_series(x, sign):
    """(int_0^x Z0, int_0^x W0, it2 first, it2 second) for x > 0: sign = -1 gives J0, Y0,
    (1 - J0)/t and Y0/t; sign = 1 gives I0, K0, (I0 - 1)/t and K0/t."""
    prec = mp.mp.prec
    with mp.workprec(prec + guard(x) * 2):
        x = +x
        z = sign * x * x / 4
        L = lg(x)
        p, h, k = mp.mpf(1), mp.mpf(0), 0
        a = b = c = d = mp.mpf(0)
        while True:
            odd = p / (2 * k + 1)
            a += odd
            b += odd * (L - mp.mpf(1) / (2 * k + 1) - h)
            if k:
                even = p / (2 * k)
                c += even
                d += even * (L - mp.mpf(1) / (2 * k) - h)
            # The integrals of K0 are about exp(-x): the terms must be small against that.
            if k > x and abs(p) * (1 + abs(L) + h) < mp.ldexp(1, -prec - 40 - int(1.5 * float(x))):
                break
            k += 1
            h += mp.mpf(1) / k
            p *= z / k**2
        a *= x
        b *= x
        if sign < 0:
            return a, 2 / mp.pi * b, -c, mp.pi / 6 - 2 / mp.pi * (L * L / 2 + d)
        return a, -b, c, mp.pi**2 / 24 + L * L / 2 + d


def airy_series(x):
    """(c1 F - c2 G, sqrt(3) (c1 F + c2 G)) with F, G the integrals of the Maclaurin solutions."""
    prec = mp.mp.prec
    with mp.workprec(prec + 40 + int(2.9 * abs(float(x)) ** 1.5)):
        x = +x
        c1 = mp.airyai(0)
        c2 = -mp.airyai(0, derivative=1)
        x3 = x**3
        a, b, k = mp.mpf(1), mp.mpf(1), 0
        f = g = mp.mpf(0)
        power = mp.mpf(1)
        while True:
            f += a * power * x / (3 * k + 1)
            g += b * power * x * x / (3 * k + 2)
            if k > abs(x) ** 1.5 and abs(power) * (abs(a) + abs(b)) * (1 + x * x) < mp.ldexp(1, -prec - 40):
                break
            k += 1
            a /= (3 * k) * (3 * k - 1)
            b /= (3 * k + 1) * (3 * k)
            power *= x3
        return c1 * f - c2 * g, mp.sqrt(3) * (c1 * f + c2 * g)


# ---------------------------------------------------------------------------- asymptotics


def coefficients(w, r, nu, rotate):
    """sum_j a_j (rotate w)^j with c_j = c_(j-1) ((2j-1)^2 - 4 nu^2)/(8j), a_j = c_j + (j - 1/2 + r) a_(j-1),
    up to the smallest term."""
    tiny = mp.ldexp(1, -mp.mp.prec - 20)
    c, a, total, unit, j = mp.mpf(1), mp.mpf(1), mp.mpf(1), mp.mpf(1), 0
    while True:
        j += 1
        c *= w * ((2 * j - 1) ** 2 - 4 * nu**2) / (8 * j)
        nxt = c + (j - mp.mpf(1) / 2 + r) * w * a
        if abs(nxt) >= abs(a) or abs(a) < tiny:
            return total
        a = nxt
        unit *= rotate
        total += a * unit


def hankel_tail(x, r):
    """int_x^inf H^(1)_0(t) t^-r dt."""
    s = coefficients(1 / x, r, 0, -1j)
    return mp.sqrt(2 / (mp.pi * x)) * mp.expj(x + mp.pi / 4) * s / x**r


def bessel_asymptotic(x, sign):
    prec = mp.mp.prec
    extra = 1200 if x > 1e10 else 40
    with mp.workprec(prec + extra):
        x = +x
        if sign < 0:
            a0, a1 = hankel_tail(x, 0), hankel_tail(x, 1)
            return 1 - a0.real, -a0.imag, lg(x) + a1.real, a1.imag
        t = [mp.sqrt(mp.pi / (2 * x)) * mp.exp(-x) / x**r * coefficients(1 / x, r, 0, -1) for r in (0, 1)]
        if x > 100000:
            return mp.inf, mp.pi / 2 - t[0], mp.inf, t[1]
        g = [mp.exp(x) / mp.sqrt(2 * mp.pi * x) / x**r * coefficients(1 / x, r, 0, 1) for r in (0, 1)]
        return g[0], mp.pi / 2 - t[0], g[1] - lg(x), t[1]


def airy_asymptotic(x):
    """itairy at x (positive argument): (apt, bpt, ant, bnt)."""
    prec = mp.mp.prec
    extra = 1800 if x > 1e10 else 60
    with mp.workprec(prec + extra):
        x = +x
        zeta = 2 * x ** mp.mpf(1.5) / 3
        nu = mp.mpf(1) / 3
        apt = mp.mpf(1) / 3 - (mp.exp(-zeta) * mp.sqrt(mp.pi / (2 * zeta)) * coefficients(1 / zeta, 0, nu, -1)) / (mp.pi * mp.sqrt(3))
        bpt = mp.inf if x > 200 else mp.sqrt(2 / (3 * mp.pi * zeta)) * mp.exp(zeta) * coefficients(1 / zeta, 0, nu, 1)
        b = mp.sqrt(2 / (mp.pi * zeta)) * mp.expj(zeta + mp.pi / 4) * coefficients(1 / zeta, 0, nu, -1j)
        return apt, bpt, mp.mpf(2) / 3 - b.real / mp.sqrt(3), b.imag / mp.sqrt(3)


# ---------------------------------------------------------------------------- the functions


def positive_bessel(x):
    """(j, y, it2j, it2y) and (i, k, it2i, it2k) for x > 0."""
    if x <= SERIES_MAX:
        return bessel_series(x, -1), bessel_series(x, 1)
    return bessel_asymptotic(x, -1), bessel_asymptotic(x, 1)


def positive_airy(x):
    if x <= AIRY_SERIES_MAX:
        apt, bpt = airy_series(x)
        m, n = airy_series(-x)
        return apt, bpt, -m, -n
    return airy_asymptotic(x)


def reference(x):
    """The twelve outputs at a real x (mpf, or +-inf), None where SciPy and the library give NaN."""
    nan = None
    inf, pi, zero = mp.inf, mp.pi, mp.mpf(0)
    third = mp.mpf(1) / 3
    if x == 0:
        return [zero, zero, zero, -inf, zero, zero, zero, inf, zero, zero, zero, zero]
    a = abs(x)
    if a == inf:
        j = [mp.mpf(1), zero, inf, zero, inf, pi / 2, inf, zero]
        airy = [third, inf, 2 * third, zero]
    else:
        osc, mod = positive_bessel(a)
        j = [*osc, *mod]
        airy = list(positive_airy(a))
    if x < 0:
        j = [-j[0], nan, j[2], nan, -j[4], nan, j[6], nan]
        apt, bpt, ant, bnt = airy
        airy = [-ant, -bnt, -apt, -bpt]
    return j + airy


def stable(xh, xl):
    values = []
    for prec in (260, 420):
        with mp.workprec(prec):
            with mp.workprec(2200):
                x = mp.mpf(xh) if math.isinf(xh) else mp.mpf(xh) + mp.mpf(xl)
            values.append(reference(x))
    with mp.workprec(420):
        for name, u, v in zip(OUTPUTS, *values):
            if u is None or v is None:
                assert u is v, (name, xh, xl)
            elif mp.isinf(v) or v == 0:
                assert u == v, (name, xh, xl, u, v)
            elif abs(u - v) > mp.ldexp(abs(v), -150):
                # Not SystemExit: it would end a pool worker and leave the pool waiting.
                raise RuntimeError(f"unstable reference {name}({xh!r} + {xl!r}): {u} {v}")
    return values[1]


def dd(v):
    if v is None:
        return (math.nan, 0.0)
    with mp.workprec(500):
        if v != 0 and abs(v) < mp.ldexp(1, -1022):
            # float() of mpmath rounds twice in the subnormal range.
            return (math.ldexp(int(mp.nint(mp.ldexp(v, 1074))), -1074), 0.0)
        hi = float(v)
        if math.isinf(hi) or hi == 0.0:
            return (hi, 0.0)
        lo = float(v - mp.mpf(hi))
        # A subnormal low word can round up to half the spacing of hi: renormalize, so that
        # hi + lo == hi (as scripts/import_xsref.py does).
        return (hi + lo, (hi - (hi + lo)) + lo)


def row(point):
    xh, xl = point
    return [xh, xl] + [w for v in stable(xh, xl) for w in dd(v)]


def zeros():
    """f64 arguments next to zeros of the oscillating outputs."""
    out = []
    with mp.workprec(120):
        for index, guess in ((1, 2.3), (1, 5.1), (1, 17.3), (1, 30.0), (1, 100.0),
                             (3, 0.3), (3, 2.0), (3, 10.0), (3, 60.0),
                             (11, 2.3), (11, 5.0), (11, 12.0), (11, 20.0), (11, 40.0)):
            f = lambda t, index=index: reference(t)[index]
            # The first sign change from the guess on.
            a, step = mp.mpf(guess), mp.mpf(guess) / 100 if guess > 1 else mp.mpf("0.05")
            step = min(step, mp.mpf("0.2"))
            while f(a) * f(a + step) > 0:
                a += step
            lo, hi = a, a + step
            sign = f(lo)
            for _ in range(70):
                mid = (lo + hi) / 2
                if f(mid) * sign > 0:
                    lo = mid
                else:
                    hi = mid
            out.append(float(lo))
    return out


def largest_finite(index, lo, hi):
    """The largest f64 where output `index` rounds to a finite f64."""
    with mp.workprec(120):
        while math.nextafter(lo, hi) != hi:
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if not math.isinf(float(reference(mp.mpf(mid))[index])) else (lo, mid)
    return lo


def points():
    rng = random.Random(20261224)
    pts = {}

    def add(xh, xl=0.0):
        pts[(float(xh), float(xl))] = None

    for x in (0.0, 5e-324, 1e-323, 1e-310, 2.0**-1022, 1e-300, 1e-200, 1e-162, 1e-154, 1e-100, 1e-30,
              1e-20, 1e-8, 1e-3, 0.1, 0.25, 0.5, 3.0, 5.0, 10.0, 20.0, 30.0):
        add(x)
    # Both sides of every switch between algorithms: K series 1, Airy series 3/2, J series 2,
    # asymptotic expansions 40 and 80 (Bessel), 31/2 and 49/2 (Airy).
    for x in (1.0, 1.5, 2.0, 15.5, 24.5, 40.0, 80.0):
        for v in (math.nextafter(x, 0), x, math.nextafter(x, math.inf)):
            add(v)
        add(x, math.ulp(x) * 2.0**-3)
        add(x, -math.ulp(x) * 2.0**-3)
    # Overflow of the integrals of I0, (I0-1)/t and Bi: the last finite f64 and its neighbour.
    for index, lo, hi in ((4, 700.0, 720.0), (6, 700.0, 725.0), (9, 100.0, 110.0)):
        x = largest_finite(index, lo, hi)
        add(x)
        add(math.nextafter(x, math.inf))
        add(x - 0.5)
    for x in (zeros()):
        for v in (math.nextafter(x, 0), x, math.nextafter(x, math.inf)):
            add(v)
        add(x, math.ulp(x) * 0.3)
    for x in (100.0, 104.5, 199.0, 201.0, 500.0, 700.0, 709.0, 745.0, 800.0, 900.0, 1e4, 1e6, 1e8, 1e10,
              1e15, 1e16, 1e22, 1e100, 1e205, 1e206, 1e300, 1.7976931348623157e308):
        add(x)
    # Exact arithmetic only: a power with a random exponent depends on the platform's libm.
    for lo2, hi2, count in ((-60, -1, 20), (0, 0, 30), (1, 3, 80), (4, 5, 60), (6, 6, 20), (7, 9, 20),
                            (10, 60, 20), (61, 1000, 8)):
        for _ in range(count):
            x = math.ldexp(1.0 + rng.random(), rng.randint(lo2, hi2))
            add(x)
            add(x, x * rng.uniform(-1, 1) * 2.0**-54)
    for x in (5e-324, 1e-310, 1e-8, 0.3, 1.0, 1.5, 2.0, 5.0, 12.0, 15.5, 30.0, 40.0, 90.0, 104.5, 710.0,
              1e4, 1e22, 1e300):
        add(-x)
        if x > 1e-200:
            add(-x, x * 2.0**-56)
    add(math.inf)
    add(-math.inf)
    return list(pts)


def mathematical(pool):
    columns = ["x_hi", "x_lo"] + [f + w for f in OUTPUTS for w in ("_hi", "_lo")]
    rows = pool.map(row, points(), chunksize=4)
    return write_csv(None, columns, rows, preamble=header("scripts/gen_bessel_integrals_reference.py", mpmath=mp.__version__, python=platform.python_version()))


PARITY_X = [0.0, 5e-324, 1e-200, 1e-8, 1e-3, 0.2, 1.0, 2.5, 4.0, 6.0, 8.0, 9.25, 10.0, 12.0, 15.0, 17.0,
            19.0, 20.5, 25.0, 30.0, 40.0, 60.0, 100.0, 300.0, 700.0]


def scipy_outputs(x):
    return [float(v) for f in FUNCTIONS for v in getattr(sp, f)(x)]


def parity(pool):
    rows = [[x] + scipy_outputs(x) for y in PARITY_X for x in (y, -y)]
    return write_csv(None, ["x", *OUTPUTS], rows, preamble=header("scripts/gen_bessel_integrals_reference.py", scipy=scipy.__version__, python=platform.python_version()))


# ---------------------------------------------------------------------------- tables.rs


def weights(k):
    """Re g for the integrals of K (real), then g for those of H^(1) (complex), at s = k/PER_UNIT,
    times the trapezoidal weight (DLMF 10.32.8 rotated; see src/generic/bessel_integrals.rs)."""
    with mp.workprec(200):
        h = mp.mpf(1) / PER_UNIT
        s = k * h
        w = h / 2 if k == 0 else h
        nu = mp.mpf(1) / 3
        u = 2 * mp.asinh(s / mp.sqrt(2))
        k0 = 2 / ((1 + s * s) * mp.sqrt(s * s + 2))
        k1 = 4 * s * mp.asinh(s / mp.sqrt(2)) / (1 + s * s)
        ka = k0 * mp.cosh(nu * u)
        rot = mp.sqrt(mp.mpc(0, 1) / 2)
        v = 2 * mp.asinh(s * rot)
        h0 = 2 / ((s * s - 1j) * mp.sqrt(s * s - 2j))
        h1 = 4 * s * mp.asinh(s * rot) / (s * s - 1j)
        ha = h0 * mp.cosh(nu * v)
        return [w * k0, w * k1, w * ka], [w * h0, w * h1, w * ha]


def pair(v):
    hi, lo = dd(v)
    return f"({hi!r}, {lo!r})"


def table():
    lines = [
        "//! Weights of the trapezoidal rule for the Laplace integrals of",
        "//! `bessel_integrals.rs`, and `Ai(0)`, `-Ai'(0)`; generated by",
        "//! scripts/gen_bessel_integrals_reference.py (mpmath 1.3.0, 200 bits).",
        "",
        f"/// The nodes are `k / {PER_UNIT}`.",
        f"pub(super) const PER_UNIT: f64 = {float(PER_UNIT)!r};",
    ]
    with mp.workprec(200):
        lines.append(f"pub(super) const AI_0: (f64, f64) = {pair(mp.airyai(0))};")
        lines.append(f"pub(super) const MINUS_AIP_0: (f64, f64) = {pair(-mp.airyai(0, derivative=1))};")
        nodes = [weights(k) for k in range(NODES)]
        for n, (name, doc) in enumerate((("K0", "`int K_0`"), ("K1", "`int K_0(t)/t`"), ("KA", "`int K_(1/3)`"))):
            lines += ["", f"/// {doc}.", "#[rustfmt::skip]", f"pub(super) const {name}: [(f64, f64); {NODES}] = ["]
            lines += [f"    {pair(node[0][n])}," for node in nodes]
            lines.append("];")
        for n, (name, doc) in enumerate((("H0", "`int H_0`"), ("H1", "`int H_0(t)/t`"), ("HA", "`int H_(1/3)`"))):
            lines += ["", f"/// {doc}: real and imaginary part.", "#[rustfmt::skip]",
                      f"pub(super) const {name}: [((f64, f64), (f64, f64)); {NODES}] = ["]
            lines += [f"    ({pair(node[1][n].real)}, {pair(node[1][n].imag)})," for node in nodes]
            lines.append("];")
    return "\n".join(lines) + "\n"


FILES = {"bessel_integrals.csv": mathematical, "bessel_integrals_scipy.csv": parity}


def check(name, text):
    old, new = parse_csv((DATA / name).read_text()), parse_csv(text)
    if old[0] != new[0] or len(old[1]) != len(new[1]):
        raise SystemExit(f"{name}: columns or row count differ")
    scipy_file = name.endswith("scipy.csv")
    for a, b in zip(old[1], new[1]):
        truth = None
        for i, c in enumerate(old[0]):
            u, v = float(a[c]), float(b[c])
            if u == v or (math.isnan(u) and math.isnan(v)):
                continue
            if scipy_file and c != "x" and math.isfinite(u) and math.isfinite(v):
                if abs(u - v) <= 1e-10 * max(abs(u), abs(v)):
                    continue
                if truth is None:
                    with mp.workprec(130):
                        truth = reference(mp.mpf(float(a["x"])))
                t = truth[i - 1]
                if t is not None and mp.isfinite(t) and abs(u - v) <= 0.1 * abs(u - t):
                    continue
            raise SystemExit(f"{name}: {c} at {a}: committed {u!r}, now {v!r}")
    print(f"{name}: {len(old[1])} rows agree")


# ---------------------------------------------------------------------------- self-test


def require(what, worst, bound):
    print(f"self-test: {what}: worst relative difference {mp.nstr(worst, 3)}")
    if not worst <= bound:
        raise SystemExit(f"self-test failed: {what}")


def rel(a, b):
    return abs(a - b) / max(abs(b), mp.mpf(10) ** -30)


def self_quadrature(x):
    """The series against numerical quadrature of mpmath's functions."""
    with mp.workprec(130):
        x = mp.mpf(x)
        v = reference(x)
        nodes = mp.linspace(0, x, int(x) + 2)
        q = [
            mp.quad(lambda t: mp.besselj(0, t), nodes),
            mp.quad(lambda t: mp.bessely(0, t), nodes),
            mp.quad(lambda t: (1 - mp.besselj(0, t)) / t if t else mp.mpf(0), nodes),
            None,
            mp.quad(lambda t: mp.besseli(0, t), nodes),
            mp.quad(lambda t: mp.besselk(0, t), nodes),
            mp.quad(lambda t: (mp.besseli(0, t) - 1) / t if t else mp.mpf(0), nodes),
            mp.quad(lambda t: mp.besselk(0, t) / t, [x, x + 1, x + 5, x + 20, x + 60, x + 200]),
            mp.quad(mp.airyai, nodes),
            mp.quad(mp.airybi, nodes),
            mp.quad(lambda t: mp.airyai(-t), nodes),
            mp.quad(lambda t: mp.airybi(-t), nodes),
        ]
        # The integral of Y0/t from x on, along the ray x + i u, where H0 decays.
        h = mp.quad(lambda u: mp.hankel1(0, mp.mpc(x, u)) / mp.mpc(x, u), [0, 1, 5, 20, 60, 200]) * 1j
        q[3] = h.imag
        # Singular integrands at 0 (the logarithm) lose digits in the quadrature.
        return max(rel(q[i], v[i]) for i in range(12))


def self_closed(x):
    """The Struve closed forms (DLMF 10.22.2, 10.43.2) and mpmath's Airy antiderivatives."""
    with mp.workprec(200):
        x = mp.mpf(x)
        v = reference(x)
        worst = mp.mpf(0)
        with mp.workprec(200 + (int(1.5 * float(x)) if x < 1000 else 100)):
            h0, h1 = mp.struveh(0, x), mp.struveh(1, x)
            worst = max(worst, rel(x * mp.besselj(0, x) + mp.pi * x / 2 * (mp.besselj(1, x) * h0 - mp.besselj(0, x) * h1), v[0]))
            worst = max(worst, rel(x * mp.bessely(0, x) + mp.pi * x / 2 * (mp.bessely(1, x) * h0 - mp.bessely(0, x) * h1), v[1]))
        if x <= 200:
            with mp.workprec(200 + int(3 * float(x))):
                l0, l1 = mp.struvel(0, x), mp.struvel(1, x)
                i = x * mp.besseli(0, x) + mp.pi * x / 2 * (l1 * mp.besseli(0, x) - l0 * mp.besseli(1, x))
                k = x * mp.besselk(0, x) + mp.pi * x / 2 * (l0 * mp.besselk(1, x) + l1 * mp.besselk(0, x))
                worst = max(worst, rel(i, v[4]), rel(k, v[5]))
        if x <= 100:
            with mp.workprec(200 + int(3 * float(x) ** 1.5)):
                zero_a, zero_b = mp.airyai(0, derivative=-1), mp.airybi(0, derivative=-1)
                q = [mp.airyai(x, derivative=-1) - zero_a, mp.airybi(x, derivative=-1) - zero_b,
                     zero_a - mp.airyai(-x, derivative=-1), zero_b - mp.airybi(-x, derivative=-1)]
            worst = max([worst] + [rel(q[i], v[8 + i]) for i in range(4)])
        return worst


def self_overlap(x):
    with mp.workprec(200):
        x = mp.mpf(x)
        worst = mp.mpf(0)
        for sign in (-1, 1):
            a, b = bessel_series(x, sign), bessel_asymptotic(x, sign)
            worst = max([worst] + [rel(u, v) for u, v in zip(b, a)])
        return worst


def self_airy_overlap(x):
    with mp.workprec(200):
        x = mp.mpf(x)
        apt, bpt = airy_series(x)
        m, n = airy_series(-x)
        return max(rel(u, v) for u, v in zip(airy_asymptotic(x), (apt, bpt, -m, -n)))


def self_laplace(x):
    """The trapezoidal sums of tables.rs, as the library uses them, against the oracle."""
    with mp.workprec(200):
        x = mp.mpf(x)
        nodes = [weights(k) for k in range(NODES)]
        e = [mp.exp(-x * (mp.mpf(k) / PER_UNIT) ** 2) for k in range(NODES)]
        k = [sum(e[i] * nodes[i][0][n] for i in range(NODES)) for n in range(3)]
        h = [-2j / mp.pi * mp.expj(x) * sum(e[i] * nodes[i][1][n] for i in range(NODES)) for n in range(3)]
        osc, mod = bessel_series(x, -1), bessel_series(x, 1)
        worst = max(rel(1 - h[0].real, osc[0]), rel(-h[0].imag, osc[1]), rel(lg(x) + h[1].real, osc[2]),
                    rel(h[1].imag, osc[3]), rel(mp.pi / 2 - mp.exp(-x) * k[0], mod[1]), rel(mp.exp(-x) * k[1], mod[3]))
        # Airy: the same sums at zeta.
        a = (3 * x / 2) ** (mp.mpf(2) / 3)
        apt, _ = airy_series(a)
        m, n = airy_series(-a)
        return max(worst, rel(mp.mpf(1) / 3 - mp.exp(-x) * k[2] / (mp.pi * mp.sqrt(3)), apt),
                   rel(mp.mpf(2) / 3 - h[2].real / mp.sqrt(3), -m), rel(h[2].imag / mp.sqrt(3), -n))


def self_test(pool):
    require("series against quadrature", max(pool.map(self_quadrature, (0.7, 4.0, 11.0))), mp.mpf(10) ** -18)
    require("oracle against the closed forms", max(pool.map(self_closed, (0.3, 6.0, 25.0, 90.0, 250.0, 1e4, 1e6))), mp.mpf(10) ** -40)
    require("Bessel series against asymptotic expansions", max(pool.map(self_overlap, (150.0, 200.0, 310.7))), mp.mpf(10) ** -45)
    require("Airy series against asymptotic expansions", max(pool.map(self_airy_overlap, (38.0, 40.0, 55.5))), mp.mpf(10) ** -45)
    # The step 1/25 is designed for x <= 80 in double-double, about 1e-32.
    require("trapezoidal Laplace integrals of tables.rs", max(pool.map(self_laplace, (1.0, 1.3, 2.0, 7.0, 23.0, 40.0, 61.0, 80.0))), mp.mpf(10) ** -32)


def scipy_errors_row(x):
    with mp.workprec(130):
        v = reference(mp.mpf(x))
        out = []
        for i, (s, t) in enumerate(zip(scipy_outputs(x), v)):
            if t is None or not mp.isfinite(t) or t == 0 or not math.isfinite(s):
                out.append(None)
            else:
                out.append(float(abs(s - t) / abs(t)))
        return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true")
    g.add_argument("--self-test", action="store_true")
    g.add_argument("--scipy-errors", action="store_true")
    args = p.parse_args()
    with Pool(4) as pool:
        if args.self_test:
            return self_test(pool)
        if args.scipy_errors:
            xs = [x for y in PARITY_X for x in (y, -y) if x != 0]
            for x, errors in zip(xs, pool.map(scipy_errors_row, xs)):
                print(x, " ".join("-" if e is None else f"{e:.0e}" for e in errors))
            return
        if args.check:
            for name, make in FILES.items():
                check(name, make(pool))
            if TABLE.read_text() != table():
                raise SystemExit("tables.rs differs from the generator")
            print("tables.rs agrees")
            return
        TABLE.write_text(table())
        print("tables.rs written")
        for name, make in FILES.items():
            text = make(pool)
            (DATA / name).write_text(text)
            print(name, len(text), "bytes")


if __name__ == "__main__":
    main()
