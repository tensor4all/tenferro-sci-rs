# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "scipy==1.16.3"]
# ///
"""References of itstruve0, it2struve0, itmodstruve0 (mathematical) and SciPy 1.16.3 parity.

uv run scripts/gen_struve_integrals_reference.py [--check | --self-test]

The oracle is the power series of DLMF 11.2.1-2 integrated term by term, for x up to 1500, with
the bits that the alternating sums lose (about 1.45 x) added to the working precision. The port
uses that series for H_0 only up to x = 2. Above 1500 the oracle uses the asymptotic expansions,
with an error of about exp(-x). Every value is computed at two precisions, which must agree to
2^-150 relative.

`--self-test` compares the series with numerical quadrature of mpmath's struveh and struvel, and
with the asymptotic expansions at 300 <= x <= 1400 (including the constant (2/pi)(ln 2 + gamma)).

SciPy supplies parity values, never mathematical truth.
"""

import argparse
import math
import platform
import random
from pathlib import Path

import mpmath as mp
import scipy
from scipy import special as sp

from reference_data import header, parse_csv, write_csv

DATA = Path(__file__).resolve().parents[1] / "crates/tsci-specials/tests/data"
FUNCTIONS = ("itstruve0", "it2struve0", "itmodstruve0")
SERIES_MAX = 1500


def series(name, x):
    """At mp.prec + guard bits."""
    s = 1 if name == "itmodstruve0" else -1
    over_t = name == "it2struve0"
    prec = mp.mp.prec
    with mp.workprec(prec + 40 + int(1.45 * float(x)) * (s < 0)):
        z, p, total, m = s * x * x, mp.mpf(1), mp.mpf(0), 0
        while True:
            term = p / (2 * m + (1 if over_t else 2))
            total += term
            if m > x and abs(term) < mp.ldexp(abs(total), -prec - 20):
                break
            m += 1
            p *= z / (2 * m + 1) ** 2
        if over_t:
            return mp.pi / 2 - 2 / mp.pi * x * total
        return 2 / mp.pi * x * x * total


def asymptotic(name, x):
    """H_0 = K_0 + Y_0 and L_0 = M_0 + I_0 (11.2.5-6), expanded and integrated."""
    prec = mp.mp.prec
    r = 1 if name == "it2struve0" else 0
    with mp.workprec(prec + 40):
        tiny = mp.ldexp(1, -prec - 20)
        # exp(w x) x^(-1/2-r) sum g_j x^-j has the derivative exp(w x) x^(-1/2-r) sum h_j x^-j, h_j
        # Hankel's coefficients.
        w = mp.mpf(1) if name == "itmodstruve0" else mp.mpc(0, 1)
        h, g, total, j = mp.mpf(1), 1 / w, 1 / w, 0
        while abs(g) > tiny:
            j += 1
            h *= mp.mpf((2 * j - 1) ** 2) / (8 * j) / x / w
            g = (h + (j - mp.mpf(0.5) + r) * g / x) / w
            total += g
        if name == "itmodstruve0":
            # What is left out, about (2/pi) ln x, is below the smallest term of the sum.
            return mp.exp(x) / mp.sqrt(2 * mp.pi * x) * total
        alg, p, j = mp.mpf(0), mp.mpf(1), 0
        while abs(p) > tiny:
            j += 1
            p *= -(((2 * j - 1) / x) ** 2)
            alg += p / (2 * j + r)
        log = mp.log(2 * x) + mp.euler
        # -int_x^inf H^(1)_0(t) t^-r dt = sqrt(2/(pi x)) exp(i(x - pi/4)) x^-r sum g_j x^-j.
        y = -(mp.sqrt(2 / (mp.pi * x)) * mp.expj(x - mp.pi / 4) * total).imag / x**r
        if name == "it2struve0":
            return 2 / (mp.pi * x) * (1 + alg) + y
        return 2 / mp.pi * (log - alg) - y


def reference(name, x):
    """The integral at a real mpf x of either sign, at the current precision."""
    x = mp.mpf(x)
    if x < 0:
        v = reference(name, -x)
        return mp.pi - v if name == "it2struve0" else v
    if x == 0:
        return mp.pi / 2 if name == "it2struve0" else mp.mpf(0)
    return series(name, x) if x <= SERIES_MAX else asymptotic(name, x)


def stable(name, xh, xl):
    v = []
    for prec in (260, 420):
        with mp.workprec(prec if abs(xh) < 1e10 else prec + 1100):
            v.append(reference(name, mp.mpf(xh) + mp.mpf(xl)))
    if abs(v[0] - v[1]) > mp.ldexp(abs(v[1]), -150):
        raise SystemExit(f"unstable reference {name}({xh!r} + {xl!r}): {v}")
    return v[1]


def dd(v):
    with mp.workprec(500):
        hi = float(v)
        return (hi, 0.0) if math.isinf(hi) or hi == 0.0 else (hi, float(v - mp.mpf(hi)))


def points():
    rng = random.Random(20261222)
    pts = {}

    def add(xh, xl=0.0):
        pts[(float(xh), float(xl))] = None

    for x in (0.0, 5e-324, 1e-310, 1e-200, 1e-162, 1e-154, 1e-100, 1e-20, 1e-8, 1e-3, 0.1, 0.5, 1.0, 3.0, 24.5, 30.0):
        add(x)
    # The switches between algorithms, and the overflow of itmodstruve0 (last finite and first infinite f64).
    lo, hi = 700.0, 720.0
    while math.nextafter(lo, hi) != hi:
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if not math.isinf(float(series("itmodstruve0", mp.mpf(mid)))) else (lo, mid)
    for x in (2.0, 40.0, 80.0, lo):
        for v in (math.nextafter(x, 0), x, math.nextafter(x, math.inf)):
            add(v)
        add(x, math.ulp(x) * 2.0**-50)
        add(x, -math.ulp(x) * 2.0**-50)
    add(709.0)
    add(711.5)
    for x in (900.0, 1499.0, 1501.0, 1e4, 1e6, 1e8, 1e15, 1e16, 1e22, 1e100, 1e300, 1.7976931348623157e308):
        add(x)
    # Exact arithmetic only: a power with a random exponent depends on the platform's libm.
    for lo2, hi2, count in ((-20, 0, 25), (1, 6, 120), (7, 8, 40), (9, 60, 25)):
        for _ in range(count):
            x = math.ldexp(1.0 + rng.random(), rng.randint(lo2, hi2))
            add(x)
            add(x, x * rng.uniform(-1, 1) * 2.0**-54)
    for x in (0.3, 5.0, 33.0, 60.0, 200.0, 3000.0):
        add(-x)
        add(-x, x * 2.0**-56)
    return list(pts)


def mathematical():
    columns = ["x_hi", "x_lo"] + [f + w for f in FUNCTIONS for w in ("_hi", "_lo")]
    rows = [[xh, xl] + [w for f in FUNCTIONS for w in (dd(stable(f, xh, xl)) if f != "itmodstruve0" or abs(xh) < 1500 else (math.inf, 0.0))] for xh, xl in points()]
    return write_csv(None, columns, rows, preamble=header("scripts/gen_struve_integrals_reference.py", mpmath=mp.__version__, python=platform.python_version()))


def parity():
    xs = [0.0, 1e-3, 0.2, 1.0, 2.5, 6.0, 11.0, 17.0, 24.0, 25.0, 29.5, 31.0, 39.0, 41.0, 77.0, 120.0, 400.0, 700.0]
    rows = [[x] + [float(getattr(sp, f)(x)) for f in FUNCTIONS] for y in xs for x in (y, -y)]
    return write_csv(None, ["x", *FUNCTIONS], rows, preamble=header("scripts/gen_struve_integrals_reference.py", scipy=scipy.__version__, python=platform.python_version()))


FILES = {"struve_integrals.csv": mathematical, "struve_integrals_scipy.csv": parity}


def check(name, text):
    """References: identical. SciPy: 1e-10 relative (libm and compiler differ between hosts)."""
    old, new = parse_csv((DATA / name).read_text()), parse_csv(text)
    if old[0] != new[0] or len(old[1]) != len(new[1]):
        raise SystemExit(f"{name}: columns or row count differ")
    for a, b in zip(old[1], new[1]):
        for c in old[0]:
            u, v = float(a[c]), float(b[c])
            tol = 1e-10 if name.endswith("scipy.csv") and c in FUNCTIONS else 0.0
            if not (u == v or (math.isnan(u) and math.isnan(v)) or abs(u - v) <= tol * max(abs(u), abs(v))):
                raise SystemExit(f"{name}: {c} at {a}: committed {u!r}, now {v!r}")
    print(f"{name}: {len(old[1])} rows agree")


def self_test():
    worst = mp.mpf(0)
    with mp.workprec(130):
        for x in (0.7, 4.0, 19.0):
            x = mp.mpf(x)
            nodes = mp.linspace(0, x, int(x) + 2)
            for name, f in (
                ("itstruve0", lambda t: mp.struveh(0, t)),
                ("it2struve0", lambda t: mp.struveh(0, t) / t if t else 2 / mp.pi),
                ("itmodstruve0", lambda t: mp.struvel(0, t)),
            ):
                q = mp.quad(f, nodes)
                q = mp.pi / 2 - q if name == "it2struve0" else q
                worst = max(worst, abs(q / series(name, x) - 1))
    print(f"self-test: series against quadrature, worst relative difference {mp.nstr(worst, 3)}")
    if worst > mp.mpf(10) ** -32:
        raise SystemExit("the series disagrees with quadrature")
    worst = mp.mpf(0)
    with mp.workprec(200):
        for x in (300, 777.7, 1400):
            for name in FUNCTIONS:
                worst = max(worst, abs(asymptotic(name, mp.mpf(x)) / series(name, mp.mpf(x)) - 1))
    print(f"self-test: series against asymptotic expansions, worst relative difference {mp.nstr(worst, 3)}")
    if worst > mp.mpf(10) ** -50:
        raise SystemExit("the series disagrees with the asymptotic expansions")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true")
    g.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        return self_test()
    for name, make in FILES.items():
        text = make()
        if args.check:
            check(name, text)
        else:
            (DATA / name).write_text(text)
            print(name, len(text), "bytes")


if __name__ == "__main__":
    main()
