#!/usr/bin/env python3
"""Reference values for `crates/tsci-specials/tests/finite_values.rs`
(tensor4all/tenferro-sci-rs#61): inputs where xsf returns NaN or an
infinity although a finite f64 value exists, with mpmath as ground truth.

Writes `crates/tsci-specials/tests/data/finite_values.csv`:

    function,a0,a1,a2,kind,truth

`kind` is `value` (truth is the f64 nearest the exact value; the test uses a
relative tolerance per function) or `nan` (a genuine domain error or pole that
must stay NaN, truth empty) or `inf` (a genuine overflow or pole, truth is the
signed infinity). Regenerating is a separate commit.

Run: python3 scripts/gen_finite_values_61.py   (mpmath, numpy; versions are
recorded in the header line of the CSV)
"""
import datetime
import os
import sys

import mpmath as mp

mp.mp.dps = 80
MAX = sys.float_info.max


def f(x):
    return float(mp.mpf(x))


def binom(n, k):
    return mp.binomial(mp.mpf(n), mp.mpf(k))


def lbeta(a, b):
    return mp.loggamma(a) + mp.loggamma(b) - mp.loggamma(a + b)


def radian(d, m, s):
    return ((mp.mpf(d) * 60 + m) * 60 + s) * mp.pi / 648000


def rc(x, y):
    return mp.elliprc(mp.mpf(x), mp.mpf(y))


def rf(x, y, z):
    return mp.elliprf(mp.mpf(x), mp.mpf(y), mp.mpf(z))


def ellipf(phi, m):
    return mp.ellipf(mp.mpf(phi), mp.mpf(m))


def ellipe(phi, m):
    return mp.ellipe(mp.mpf(phi), mp.mpf(m))


def pmv(m, v, x):
    # mpmath legenp with type=2 is the Ferrers function P_v^m(x), |x| < 1.
    return mp.legenp(mp.mpf(v), int(m), mp.mpf(x), type=2)


def gegen(n, a, x):
    # polynomial in alpha: sum via the recurrence in exact arithmetic
    n = int(n)
    a, x = mp.mpf(a), mp.mpf(x)
    p0, p1 = mp.mpf(1), 2 * a * x
    if n == 0:
        return p0
    for k in range(1, n):
        p0, p1 = p1, (2 * (k + a) * x * p1 - (k + 2 * a - 1) * p0) / (k + 1)
    return p1


def chebyt(n, x):
    return mp.chebyt(int(n), mp.mpf(x))


def zeta(s, q):
    return mp.zeta(mp.mpf(s), mp.mpf(q))


ROWS = []


def val(name, args, truth):
    ROWS.append((name, args, "value", f(truth)))


def nan(name, args):
    ROWS.append((name, args, "nan", None))


# --- binom: Gamma(1 + n) overflows (n >= 171) or the integer test sits on a
# parameter; true values 0 (k > n integers) and an underflow.
for n in (171.0, 200.0, 1000.0, 1e6):
    for k in (1e15, 1e12, 3e11):
        if k > 1e8 * n:
            val("binom", (n, k), 0)
val("binom", (171.5, 1e15), mp.mpf(0))  # underflows: k^-171.5 ~ 1e-2572
val("binom", (100.5, 1e15), binom(100.5, 1e15))
nan("binom", (-1.0, 2.0))  # negative integer n: undefined (xsf, SciPy)
nan("binom", (float("nan"), 2.0))

# --- lbeta: intermediate overflow
for a, b in ((1e308, 1e308), (1e307, 3e307), (2e305, 2e305), (1e301, 1e301), (1e300, 5e300)):
    val("lbeta", (a, b), lbeta(mp.mpf(a), mp.mpf(b)))
ROWS.append(("lbeta", (-1.0, 2.0), "inf", float("inf")))  # pole, as SciPy
ROWS.append(("lbeta", (0.0, 0.0), "inf", float("inf")))

# --- radian: 60 m overflows before the product with an arc second
for a in ((0.0, MAX, 0.0), (MAX, MAX, MAX), (0.0, 1e307, 1e300), (1e305, 0.0, MAX), (0.0, -MAX, 0.0)):
    val("radian", a, radian(*a))
ROWS.append(("radian", (float("nan"), 1.0, 1.0), "nan", None))

# --- Carlson: centroid overflows
val("elliprc", (0.0, MAX), rc(0, MAX))
val("elliprc", (1e307, 2e307), rc(1e307, 2e307))
val("elliprc", (2.0**1022, -(2.0**1022)), rc(2.0**1022, -(2.0**1022)))
val("elliprc", (2.0**1020, -(2.0**1022)), rc(2.0**1020, -(2.0**1022)))
val("elliprf", (1e-300, MAX, 1e300), rf(1e-300, MAX, 1e300))
val("elliprf", (2.0**1022, 2.0**1023, 1.5 * 2.0**1023), rf(2.0**1022, 2.0**1023, 1.5 * 2.0**1023))
val("elliprf", (1.0, MAX, MAX), rf(1.0, MAX, MAX))
nan("elliprf", (-1.0, 1.0, 1.0))
nan("elliprc", (-1.0, 2.0))  # x < 0 with y > 0
ROWS.append(("elliprf", (0.0, 0.0, 1.0), "inf", float("inf")))

# --- incomplete elliptic integrals, m > 1: the guard is m sin^2(phi)
for phi, m in ((1e-300, 1e300), (0.5, 4.0), (0.3, 10.0), (0.1, 99.0), (1e-10, 1e18), (-0.5, 4.0), (0.0, 7.0)):
    val("ellipkinc", (phi, m), ellipf(phi, m))
    val("ellipeinc", (phi, m), ellipe(phi, m))
for phi, m in ((1.0, 4.0), (1.6, 1.5), (3.0, 2.0), (1e-3, 1e8)):
    nan("ellipkinc", (phi, m))  # m sin^2(phi) > 1 (or |phi| > pi/2): not real
    nan("ellipeinc", (phi, m))

# --- pmv: the prefactor of lpmv0 overflows before the result does
val("pmv", (100.0, 150.0, 0.5), pmv(100, 150, 0.5))
val("pmv", (100.0, 200.0, 0.3), pmv(100, 200, 0.3))
val("pmv", (120.0, 130.0, -0.2), pmv(120, 130, -0.2))
nan("pmv", (1.0, 2.5, 2.0))  # |x| > 1
nan("pmv", (0.5, 2.0, 0.5))  # non-integer order

# --- Chebyshev T and Gegenbauer C of integer degree
for n, x in ((0, MAX), (1, MAX), (1, -MAX), (0, -MAX), (3, 1e100), (2, 1e150)):
    val("eval_chebyt_int", (float(n), x, 0.0), chebyt(n, x))
for n, x in ((2, 1e200), (3, MAX), (2, -MAX), (3, -MAX), (5, 1e100)):
    # beyond f64: infinity of the sign of the polynomial
    t = chebyt(n, x)
    if abs(t) > MAX:
        ROWS.append(("eval_chebyt_int", (float(n), x, 0.0), "inf", float("inf") if t > 0 else float("-inf")))
    else:
        val("eval_chebyt_int", (float(n), x, 0.0), t)
for n, a, x in ((2, -0.5, 0.5), (3, -0.5, 0.3), (3, -1.5, 0.7), (4, -1.5, -0.2), (4, -1.5, 3.0), (5, -2.5, 0.4), (3, -1.0, 0.5)):
    if 2 * a <= -1 and 2 * a >= 1 - n:
        val("eval_gegenbauer_int", (float(n), a, x), gegen(n, a, x))
nan("eval_gegenbauer_int", (2.0, float("nan"), 0.5))
nan("eval_chebyt_int", (5.0, float("inf"), 0.0))  # SciPy: NaN

# --- zeta: every term underflows
for q in (2.0, 10.0, 1e5, 1e7):
    val("zeta", (1e100, q), mp.mpf(0))
val("zeta", (700.0, 2.0), zeta(700, 2))
ROWS.append(("zeta", (1.0, 2.0), "inf", float("inf")))
nan("zeta", (0.5, 2.0))
nan("zeta", (0.5, -1.5))

hdr = "# generated by scripts/gen_finite_values_61.py on %s\n# mpmath %s, python %s\n# columns: function,a0,a1,a2,kind,truth\n" % (
    datetime.date.today().isoformat(), mp.__version__, sys.version.split()[0])
out = os.path.join(os.path.dirname(__file__), "..", "crates", "tsci-specials", "tests", "data", "finite_values.csv")
with open(out, "w") as fh:
    fh.write(hdr)
    for name, args, kind, truth in ROWS:
        a = list(args) + [None] * (3 - len(args))
        fh.write(",".join([name] + ["" if v is None else repr(float(v)) for v in a] + [kind, "" if truth is None else repr(truth)]) + "\n")
print(len(ROWS), "rows")
