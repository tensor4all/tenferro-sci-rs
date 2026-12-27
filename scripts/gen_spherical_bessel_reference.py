# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "scipy==1.16.3"]
# ///
"""Spherical Bessel references (mathematical) and separate SciPy 1.16.3 parity.

uv run scripts/gen_spherical_bessel_reference.py [--check | --self-test]

The oracle is the upward recurrence in the order (DLMF 10.51.1, 10.51.4) from the closed forms of
order 0 and 1, for all four functions. It is unstable for j_n and i_n, which lose the ratio
y_n/j_n (k_n/i_n) of the dominant to the minimal solution; the working precision is raised by
that many bits, known from the dominant solution. The port never uses it for a minimal solution.
i_n for n > 2000 (where those bits exceed the cost of the job) comes from the backward recurrence of the
ratios i_k/i_(k-1); the port uses Debye's expansion there.
A minimal solution below 2^-1300 is written as 0, i_n above 2^1100 as inf. Every value is computed with two different
numbers of guard bits, which must agree to 2^-150 relative to its scale. `--self-test` compares the
oracle with mpmath's besselj, bessely, besseli and besselk at half-integer order.

Columns: n, x (two words), then for each function its value (two words) and, for j and y and
their derivatives, the scale of its error bound: the value's size for x <= n + 1/2 and the
modulus sqrt(j^2 + y^2) beyond; for a derivative also that of the function.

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

DATA = Path(__file__).resolve().parents[1] / "crates/tsci-specials/tests/data"
FUNCTIONS = ("jn", "jnd", "yn", "ynd", "in", "ind", "kn", "knd")
SCALED = FUNCTIONS[:4]
SCIPY = {"jn": sp.spherical_jn, "yn": sp.spherical_yn, "in": sp.spherical_in, "kn": sp.spherical_kn}
CUT = -1300
# i_n uses the backward recurrence above this order, where the port uses Debye's expansion.
BACKWARD = 2000


def dd(v):
    """v as a normalized double-double; +-inf on overflow of the high word."""
    hi = float(v)
    if math.isinf(hi) or hi == 0.0:
        return hi, 0.0
    return hi, float(v - mp.mpf(hi))


def log2(v):
    return mp.frexp(v)[1] if v else -(10**9)


def upward(f0, f1, n, x, sign):
    """(f_(n-1), f_n), n >= 1, of f_(k+1) = (2k+1)/x f_k * a + f_(k-1) * b (sign gives a, b)."""
    a, b = f0, f1
    s, t = sign
    ix = 1 / x
    for k in range(1, n):
        a, b = b, s * (2 * k + 1) * ix * b + t * a
    return a, b


def backward(n, xh, xl, guard):
    """(i_(n-1), i_n) from i_0 and the ratios r_k = i_k/i_(k-1) = 1/((2k+1)/x + r_(k+1))."""
    with mp.workprec(guard + 100):
        x = mp.mpf(xh) + mp.mpf(xl)
        # Each step gains 2 log2(1/r) >= 2 log2(1 + k/x) bits (Amos' bound on r).
        m, bits = n, 0.0
        while bits < guard + 60:
            m += 1
            bits += 2 * math.log2(1 + m / float(x))
        r, p, ix, last = mp.mpf(0), mp.mpf(1), 1 / x, None
        for k in range(m, 0, -1):
            r = 1 / ((2 * k + 1) * ix + r)
            if k == n:
                last = r
            elif k < n:
                p *= r
        p *= mp.sinh(x) / x
        return p, p * last


def oracle(n, xh, xl, guard):
    """The eight values and four scales at x > 0."""
    m = max(n, 1)
    with mp.workprec(guard + 200):
        x = mp.mpf(xh) + mp.mpf(xl)
        y0 = -mp.cos(x) / x
        y = upward(y0, (y0 - mp.sin(x)) / x, m, x, (1, -1))
        # exp(x) k_n(x)
        k0 = mp.pi / 2 / x
        ks = upward(k0, k0 * (1 + 1 / x), m, x, (1, 1))
        # j_n ~ 1/(x (2n+1) y_n) and i_n ~ pi/(2 x (2n+1) k_n) up to small factors where minimal.
        ly = log2(y[1]) if xh < n else log2(1 / x)
        lj = -2 * log2(x) - ly - log2(mp.mpf(n + 1) / x) if xh < n else ly
        lost_j = max(0, ly - lj)
        lk = log2(ks[1]) - int(float(x * 1.4426950408889634)) if x < 1e18 else -(10**18)
        li = -2 * log2(x) - lk - log2(1 + mp.mpf(n + 1) / x)
        # Relative to the starting values exp(x)/x, what i loses against exp(x) k.
        lost_i = max(0, 2 * log2(ks[1] / k0))
        ex = mp.exp(-x)
        k = (ks[0] * ex, ks[1] * ex)
    if lj < CUT - 64:
        j = (mp.mpf(0), mp.mpf(0))
    else:
        with mp.workprec(guard + 200 + lost_j + int(4 * math.log2(m + 1))):
            x = mp.mpf(xh) + mp.mpf(xl)
            j0 = mp.sin(x) / x
            j = upward(j0, (j0 - mp.cos(x)) / x, m, x, (1, -1))
    if li < CUT - 64:
        i = (mp.mpf(0), mp.mpf(0))
    elif li > 1100:
        i = (mp.inf, mp.inf)
    elif n > BACKWARD:
        i = backward(n, xh, xl, guard)
    else:
        with mp.workprec(guard + 200 + lost_i + max(0, -4 * log2(x))):
            x = mp.mpf(xh) + mp.mpf(xl)
            i0 = mp.sinh(x) / x
            i = upward(i0, (mp.cosh(x) - i0) / x, m, x, (-1, 1))
    with mp.workprec(guard + 100):
        x = mp.mpf(xh) + mp.mpf(xl)
        out = {}
        for name, (p, f), s in (("jn", j, 1), ("yn", y, 1), ("in", i, 1), ("kn", k, -1)):
            if name == "in" and mp.isinf(f):
                out[name] = out[name + "d"] = f
            elif n == 0:
                # f_0' = -f_1 (j, y, k), i_1.
                out[name], out[name + "d"] = p, (f if name == "in" else -f)
            else:
                out[name], out[name + "d"] = f, s * p - (n + 1) / x * f
        beyond = x > n + mp.mpf(0.5)
        size = lambda a, b: mp.hypot(out[a], out[b]) if beyond else abs(out[a])
        scale = {"jn": size("jn", "yn"), "yn": size("yn", "jn")}
        scale["jnd"] = scale["jn"] + size("jnd", "ynd")
        scale["ynd"] = scale["yn"] + size("ynd", "jnd")
    return out, scale


def stable(n, xh, xl):
    a, scale = oracle(n, xh, xl, 300)
    b, _ = oracle(n, xh, xl, 700)
    for name in FUNCTIONS:
        size = scale.get(name, abs(b[name]))
        if a[name] != b[name] and abs(a[name] - b[name]) > mp.ldexp(size, -150):
            raise SystemExit(f"unstable reference {name}({n}, {xh!r} + {xl!r}): {a[name]} {b[name]}")
    return b, scale


def points():
    rng = random.Random(20261222)
    pts = {}

    def add(n, xh, xl=0.0):
        if xh > 0 and math.isfinite(xh):
            pts[(n, float(xh), float(xl))] = None

    def around(n, x):
        """The three neighbours in f64, and both neighbours by the low word."""
        for v in (math.nextafter(x, 0), x, math.nextafter(x, math.inf)):
            add(n, v)
        add(n, x, math.ulp(x) * 2.0**-50)
        add(n, x, -math.ulp(x) * 2.0**-50)

    small = (0, 1, 2, 3, 4, 5, 7, 10, 17, 30, 51, 100)
    # The orders at which the algorithm changes, and their neighbours.
    switches = (300, 998, 999, 1000, 1001, 2500, 16383, 16384, 16385)
    for n in small + switches:
        for x in (5e-324, 1e-310, 2.3e-308, 1e-300, 1e-160, 1e-30, 1e-8, 1e-3, 0.1, 0.5, 1.0, 1.5):
            if n <= 100:
                add(n, x)
        for x in (3.0, 10.0, 40.0, 100.0, 300.0, 700.0, 713.0, 1160.0, 1999.0, 2001.0, 1e5, 1e8, 1e18, 1e300):
            add(n, x)
        around(n, math.sqrt(2 * n + 3))
        if n:
            around(n, float(n))
        nu = n + 0.5
        for r in (0.1, 0.3, 0.5, 0.6, 0.6627, 0.7, 0.8, 0.9, 0.97, 0.99, 1.01, 1.03, 1.1, 1.3, 2.0, 5.0):
            add(n, r * nu)
        for _ in range(12 if n <= 100 else 5):
            x = nu * 2 ** rng.uniform(-3, 3)
            add(n, x, x * rng.uniform(-1, 1) * 2.0**-54)
    # The f64 edges of y_n, k_n and i_n for small orders (overflow of intermediates and results).
    for n in (1, 2, 5, 20):
        for p in range(-1070, 0, 97):
            add(n, 2.0**p * 1.37)
    # Zeros of j_n and y_n, rounded to f64.
    for n in (0, 1, 2, 5, 10):
        for z in (1, 2, 7):
            for f in (mp.besseljzero, mp.besselyzero):
                add(n, float(f(n + 0.5, z)))
    # Next to the edges of the range for i and k at larger orders.
    for n in (400, 800, 990, 1500, 5000, 16000):
        for x in range(int(0.45 * n), int(0.45 * n) + 1200, 150):
            add(n, float(x) + 0.25)
    # Beyond every switch.
    for r in (0.6627, 0.98, 1.0, 1.02, 3.0):
        add(100_000, r * 100_000.5)
    # The domain requested on #13 by a downstream user: n <= 10, 1e-3 <= x <= a few hundred.
    for n in range(11):
        for _ in range(12):
            add(n, 10 ** rng.uniform(-3, 2.7))
    return list(pts)


def mathematical():
    columns = ["n", "x_hi", "x_lo"]
    for f in FUNCTIONS:
        columns += [f + "_hi", f + "_lo"] + ([f + "_scale"] if f in SCALED else [])
    rows = []
    pts = points()
    with Pool() as pool:
        values = pool.starmap(stable, pts, chunksize=4)
    for (n, xh, xl), (v, scale) in zip(pts, values):
        row = [n, xh, xl]
        for f in FUNCTIONS:
            row += dd(v[f])
            if f in SCALED:
                row.append(float(scale[f]))
        rows.append(row)
    return write_csv(None, columns, rows, preamble=header("scripts/gen_spherical_bessel_reference.py", mpmath=mp.__version__, python=platform.python_version()))


def parity():
    """SciPy on ordinary arguments of both signs."""
    columns = ["n", "x", *FUNCTIONS]
    rows = []
    for n in (0, 1, 2, 3, 6, 10, 25, 60):
        for x in (0.0, 0.01, 0.4, 1.0, 2.5, 7.0, 12.5, 33.0, 90.0, 250.0, math.inf):
            for x in (x, -x):
                rows.append([n, x] + [float(SCIPY[f[:2]](n, x, derivative=f.endswith("d"))) for f in FUNCTIONS])
    return write_csv(None, columns, rows, preamble=header("scripts/gen_spherical_bessel_reference.py", scipy=scipy.__version__, python=platform.python_version()))


FILES = {"spherical_bessel.csv": mathematical, "spherical_bessel_scipy.csv": parity}


def check(name, text, functions=FUNCTIONS):
    """References: identical. SciPy: 1e-10 relative (libm and compiler differ between hosts)."""
    old, new = parse_csv((DATA / name).read_text()), parse_csv(text)
    if old[0] != new[0] or len(old[1]) != len(new[1]):
        raise SystemExit(f"{name}: columns or row count differ")
    for a, b in zip(old[1], new[1]):
        for c in old[0]:
            u, v = float(a[c]), float(b[c])
            same = u == v or (math.isnan(u) and math.isnan(v))
            if not same and name.endswith("scipy.csv") and c in functions:
                size = max(abs(u), abs(v))
                if c in ("kn", "knd") and float(a["x"]) < 0:
                    # k_n(-x) = -pi i_n(x) -+ k_n(x) cancels: k_0'(-1) = 0 is returned as rounding noise.
                    size = max(size, math.pi * abs(float(a["in" + c[2:]])))
                same = abs(u - v) <= 1e-10 * size
            if not same:
                raise SystemExit(f"{name}: {c} at {a}: committed {u!r}, now {v!r}")
    print(f"{name}: {len(old[1])} rows agree")


def self_test():
    worst = mp.mpf(0)
    for n in (0, 1, 2, 5, 13, 40):
        for x in (1e-3, 0.7, 3.0, 11.0, 39.5, 80.0):
            v, _ = stable(n, x, 0.0)
            with mp.workprec(500):
                nu, f = n + mp.mpf(0.5), mp.sqrt(mp.pi / (2 * mp.mpf(x)))
                g = {"jn": mp.besselj, "yn": mp.bessely, "in": mp.besseli, "kn": mp.besselk}
                for name, b in g.items():
                    ref = f * b(nu, x)
                    # f' = n/x f -+ f_(n+1) (10.51.2, 10.51.5).
                    der = n / mp.mpf(x) * ref + (1 if name == "in" else -1) * f * b(nu + 1, x)
                    for got, want in ((v[name], ref), (v[name + "d"], der)):
                        worst = max(worst, abs(got - want) / abs(want))
    print(f"self-test: worst relative difference from mpmath {mp.nstr(worst, 3)}")
    if worst > mp.ldexp(1, -200):
        raise SystemExit("the oracle disagrees with mpmath")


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
