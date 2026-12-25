# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "scipy==1.16.3"]
# ///
"""Riccati-Bessel references (mathematical) and separate SciPy 1.16.3 parity.

uv run scripts/gen_riccati_bessel_reference.py [--check | --self-test]

u_n(x) = x j_n(x), v_n(x) = x y_n(x) and their derivatives, from the oracle for j_n and y_n in
gen_spherical_bessel_reference.py (upward recurrence with raised precision, two precisions that
agree to 2^-150). The port uses the backward recurrence for u_n above n = x. `--self-test` compares
with closed forms and with the Wronskian u v' - u' v = 1.

Columns: n, x (two words), then for u, u', v, v' the value (two words) and the scale of its error
bound: the value's size for x <= n + 1/2 and the modulus sqrt(u^2 + v^2) beyond; for a derivative
also that of the function.

SciPy supplies parity values, never mathematical truth.
"""

import argparse
import math
import platform
from multiprocessing import Pool

import mpmath as mp
import scipy
from scipy import special as sp

import gen_spherical_bessel_reference as spherical
from reference_data import header, write_csv

SCRIPT = "scripts/gen_riccati_bessel_reference.py"
FUNCTIONS = ("u", "ud", "v", "vd")
MAX_ORDER = 2500


def dd(v):
    """`spherical.dd`, renormalized where the high word is subnormal and its rounding inexact."""
    hi, lo = spherical.dd(v)
    return (hi, lo) if hi + lo == hi or math.isinf(hi) else (hi + lo, 0.0)


def riccati(n, xh, xl):
    f, _ = spherical.stable(n, xh, xl)
    with mp.workprec(1000):
        x = mp.mpf(xh) + mp.mpf(xl)
        out = {
            "u": x * f["jn"],
            "ud": f["jn"] + x * f["jnd"],
            "v": x * f["yn"],
            "vd": f["yn"] + x * f["ynd"],
        }
        if n == 0:
            # f + x f' cancels for small x at order 0 (not above, where it is about n f).
            out["ud"], out["vd"] = mp.cos(x), mp.sin(x)
        beyond = x > n + mp.mpf(0.5)
        size = lambda a, b: mp.hypot(out[a], out[b]) if beyond else abs(out[a])
        scale = {"u": size("u", "v"), "v": size("v", "u")}
        scale["ud"] = scale["u"] + size("ud", "vd")
        scale["vd"] = scale["v"] + size("vd", "ud")
    return out, scale


def mathematical():
    pts = [p for p in spherical.points() if p[0] <= MAX_ORDER]
    with Pool() as pool:
        values = pool.starmap(riccati, pts, chunksize=4)
    columns = ["n", "x_hi", "x_lo"] + [f + s for f in FUNCTIONS for s in ("_hi", "_lo", "_scale")]
    rows = [
        [*p] + [c for f in FUNCTIONS for c in (*dd(v[f]), float(scale[f]))]
        for p, (v, scale) in zip(pts, values)
    ]
    return write_csv(None, columns, rows, preamble=header(SCRIPT, mpmath=mp.__version__, python=platform.python_version()))


def parity():
    """SciPy's arrays for n = 12, one row per order. Its riccati_yn is a stand-in for x < 0."""
    rows = []
    for x in (0.4, 1.0, 2.5, 7.0, 12.5, 33.0, 90.0, 250.0):
        for x in (x, -x):
            u, v = sp.riccati_jn(12, x), sp.riccati_yn(12, x)
            for n in range(13):
                rows.append([n, x, float(u[0][n]), float(u[1][n]), float(v[0][n]), float(v[1][n])])
    return write_csv(None, ["n", "x", *FUNCTIONS], rows, preamble=header(SCRIPT, scipy=scipy.__version__, python=platform.python_version()))


FILES = {"riccati_bessel.csv": mathematical, "riccati_bessel_scipy.csv": parity}


def self_test():
    worst = mp.mpf(0)
    for x in (1e-3, 0.7, 3.0, 11.0, 80.0):
        with mp.workprec(900):
            z = mp.mpf(x)
            s, c = mp.sin(z), mp.cos(z)
            closed = {
                0: (s, c, -c, s),
                1: (s / z - c, c / z - s / z**2 + s, -c / z - s, s / z + c / z**2 - c),
            }
            for n in (0, 1, 2, 5, 13, 40):
                f, _ = riccati(n, x, 0.0)
                got = [f[name] for name in FUNCTIONS]
                worst = max(worst, abs(got[0] * got[3] - got[1] * got[2] - 1))
                for g, w in zip(got, closed.get(n, got)):
                    worst = max(worst, abs(g - w) / abs(w))
    print(f"self-test: worst difference {mp.nstr(worst, 3)}")
    if worst > mp.ldexp(1, -200):
        raise SystemExit("the oracle disagrees with the closed forms or the Wronskian")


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
            spherical.check(name, text, FUNCTIONS)
        else:
            (spherical.DATA / name).write_text(text)
            print(name, len(text), "bytes")


if __name__ == "__main__":
    main()
