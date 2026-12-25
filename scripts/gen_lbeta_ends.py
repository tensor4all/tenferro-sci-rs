# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mpmath==1.3.0"]
# ///
"""Generate and check `crates/tsci-specials/tests/data/lbeta_ends.csv`, the
references for `lbeta`, `beta`, `binom`, `poch`, `elliprd` and `elliprg` at
large arguments and at the ends of the range (tensor4all/tenferro-sci-rs#318).

    uv run scripts/gen_lbeta_ends.py          # write the table
    uv run scripts/gen_lbeta_ends.py --check  # compare with the committed one

Gamma functions: mpmath `loggamma` and `digamma`. Carlson integrals: the
duplication theorems of DLMF 19.26(ii) with the series of DLMF 19.36, written
here because mpmath's exponent range makes this valid at any spread, and
checked against `mpmath.elliprd` / `elliprg` where the arguments are moderate.
Every value is computed at two precisions, which must agree.

Tolerances, fixed before the Rust code ran (`eps` is 2^-52 for f64 and 2^-104
for Df64, `k` = |a d/da ln|B|| + |b d/db ln|B||, the condition number):

* lbeta: absolute error at most C (1 + |ln|B|| + k), C = 16 eps (f64), 2e-29
  (Df64). Each method adds terms bounded by a small multiple of that sum
  (Stirling: all of one sign; small b: ln G(b) - [ln G(a+b) - ln G(a)];
  negative arguments: the reflection formula, DLMF 5.5.3). In f64 xsf's sum
  of three ln Gamma is kept where its terms stay below 32 |ln|B||.
  In f64, where |a|, |b| and |a + b| are all at most Gamma^-1(MAX), B is
  xsf's quotient of gamma functions, unchanged: there the bound is at least the
  documented 1e-13, absolute below |ln|B|| = 1. That floor was added after the
  first run: rows next to zeros of ln|B|, on the unchanged quotient, missed
  16 eps (1 + k).
* beta: the same quantity, as a relative error (B = exp(ln B)).
* binom (f64; C = 1 / ((n + 1) B(1 + n - k, 1 + k))): relative error at most
  max(1e-13, 16 eps (1 + |ln|B|| + k_C)), with the condition number
  k_C = |n d/dn ln|C|| + |k d/dk ln|C||; 1e-13 is the bound of reference.rs.
* poch: relative 5e-13 (f64), 1e-29 (Df64), the bounds of reference.rs.
* elliprd, elliprg: relative 1e-15 (f64), 1e-30 (Df64), those of reference.rs.

Columns: function, type, a0, a1, a2 (unused empty), ref_hi, ref_lo, tol. `tol`
is relative to the reference; subnormal references are compared in units of
2^-1074 (`refdata::error`).
"""
import argparse
import datetime
import math
import platform
import sys
from fractions import Fraction
from pathlib import Path

import mpmath
from mpmath import mp, mpf

DEST = Path(__file__).resolve().parent.parent / "crates/tsci-specials/tests/data/lbeta_ends.csv"
MAX = sys.float_info.max
TINY = 2.0**-1074
INF = math.inf
EPS = 2.0**-52
MAXGAM = 171.624376956302725

rows = []
problems = []


def up(x):
    return math.nextafter(x, INF)


def down(x):
    return math.nextafter(x, -INF)


def around(x):
    return [down(x), x, up(x)]


def to_dd(v):
    """The double-double nearest the mpf `v`, as a normalised pair."""
    if mp.isinf(v) or abs(v) > mpf(MAX):
        return (INF if v > 0 else -INF, 0.0)
    if abs(v) < mpf(2) ** -1022:
        # Round to the subnormal grid through the exact rational.
        sign, man, exp, _ = v._mpf_
        q = Fraction(int(man)) * Fraction(2) ** int(exp)
        return (float(-q if sign else q), 0.0)
    hi = float(v)
    lo = float(v - mpf(hi))
    total = hi + lo
    return (total, lo - (total - hi))


def precision(args, extra):
    """Bits that keep every sum of the arguments exact, plus `extra`."""
    es = [math.frexp(x)[1] for x in args if x != 0]
    return extra + max(es + [0]) - min(es + [0])


def two_precisions(f, args):
    out = []
    for extra in (200, 320):
        with mp.workprec(precision(args, extra)):
            out.append(f(*[mpf(a) for a in args]))
    with mp.workprec(200):
        a, b = [+v for v in out[1]], [+v for v in out[0]]
        for x, y in zip(a, b):
            if not (x == y or abs(x - y) <= mpf(10) ** -34 * max(abs(x), abs(y))):
                problems.append(f"precisions disagree for {args}: {x} {y}")
    return a


def emit(name, kind, args, ref, tol):
    cells = [repr(a) for a in args] + [""] * (3 - len(args))
    hi, lo = to_dd(ref)
    rows.append(",".join([name, kind, *cells, repr(hi), repr(lo), repr(float(tol))]))


# ---- beta


def gamma_sign(x):
    return 1 if x > 0 or int(mp.floor(x)) % 2 == 0 else -1


def beta_parts(a, b):
    """(ln|B|, sign, condition number)."""
    s = a + b
    if s <= 0 and s == mp.floor(s):
        return (mpf("-inf"), 1, 0)
    lg = lambda x: mp.re(mp.loggamma(x))
    v = lg(a) + lg(b) - lg(s)
    ps = mp.digamma(s)
    k = abs(a * (mp.digamma(a) - ps)) + abs(b * (mp.digamma(b) - ps))
    return (v, gamma_sign(a) * gamma_sign(b) * gamma_sign(s), k)


def lbeta_row(a, b, kinds=("f64", "df64"), name="lbeta"):
    v, sign, k = two_precisions(lambda x, y: beta_parts(x, y), [a, b])
    with mp.workprec(200):
        for kind in kinds:
            c = 16 * EPS if kind == "f64" else 2e-29
            floor = 0
            if kind == "f64" and max(abs(a), abs(b), abs(a + b)) <= MAXGAM:
                floor = 1e-13 * max(1, abs(v))
            bound = max(c * (1 + abs(v) + k), floor)
            if mp.isinf(v):
                emit(name, kind, [a, b], v if name == "lbeta" else mpf(0), 0.0)
            elif name == "lbeta":
                emit(name, kind, [a, b], v, bound / abs(v))
            else:
                emit(name, kind, [a, b], sign * mp.exp(v), bound)


def gen_beta():
    # The reported inputs.
    for a, b in [(1e3, 9e8), (1e5, 5e10), (100.0, 1e7), (5.0, 1e6), (1e10, 3e13), (1.65e-230, -171.5)]:
        lbeta_row(a, b)
        lbeta_row(b, a, ("f64",))
    # a + b across MAXGAM (gamma quotient / logarithms), small and large b.
    for b in [5e-324, 1e-310, 1e-300, 1e-8, 0.3, 1.0, 5.0, down(20.0), 20.0, 85.0]:
        for a in around(MAXGAM - b) if b >= 1e-8 else around(MAXGAM):
            lbeta_row(a, b, ("f64",))
    # b across 20 (difference of ln Gamma / three Stirling series).
    for a in [172.0, 1e4, 9e5, 1e7, 5e15]:
        for b in around(20.0) + [3e-5, 2.5]:
            lbeta_row(a, b)
    # a across 1e6 b and 1e6 (xsf's asymptotic expansion).
    for b in [0.5, 7.0, 3000.0, -7.5]:
        for a in around(1e6 * max(abs(b), 1.0)):
            lbeta_row(a, b)
    # b across 1e10 (two huge arguments).
    for b in around(1e10):
        lbeta_row(3e13, b)
    # Huge and tiny.
    for a, b in [(1e300, 30.0), (MAX, 19.0), (MAX, 1e-300), (1e300, 5e-324), (200.0, 5e-324),
                 (5e-324, 5e-324), (1e-308, 3e-308), (1e5, 1e-320), (1e-310, 100.0), (MAX, 1e8)]:
        lbeta_row(a, b)
    # Zeros of ln|B| with a + b beyond MAXGAM.
    for a, b in [(200.0, 0.2715), (1e5, 0.0875), (1e4, 0.109)]:
        lbeta_row(a, b)
    # Negative arguments: a + b > 0, a + b < 0 with b > 0, both negative;
    # inside and beyond MAXGAM, next to poles.
    for a, b in [
        (200.0, -0.5), (200.25, -100.5), (1000.0, -999.5), (5e4, -0.001), (1e5, -1e-300),
        (171.5, -1e-5), (180.0, -179.75), (3e5, -2.5),
        (-171.5, 1.65e-230), (-200.5, 3.25), (-500.25, 100.0), (-1e6 - 0.5, 4.0), (-300.5, 1e-310),
        (-1007160044872.5076, 1.303153147122777e-253), (-200.5, 200.25), (-172.5, down(172.5)),
        (-200.5, -0.5), (-500.25, -300.75), (-1e5 - 0.25, -7.5), (-250.5, -1e-20),
        (-67609133852.453445, -7.95856837961578e-78), (-3e9 - 0.5, -2e9 - 0.25),
        (-up(MAXGAM), 0.5), (-down(MAXGAM), 0.5), (-down(MAXGAM), -0.5), (-up(MAXGAM), -0.5),
        (up(MAXGAM), -0.5), (down(MAXGAM), -0.5),
        (-171.5, -5e-324), (-170.5, -1.1), (-2.5, 1e-310), (-1.0000000000000002, -170.7),
        # a + b rounds to a non-positive integer although the exact sum is not one.
        (-2.5, 0.5 - 2.0**-54), (-200.5, 0.5 - 2.0**-54),
        # The rounding of a + b next to a pole.
        (-23.999999999988702, -2.860755554134842e-16), (-53.99999999934134, 2.2133241391419165e-20),
    ]:
        lbeta_row(a, b)
    # 1 - a alone rounds from 2^52 on: the reflection takes 1 - (a + b) exactly.
    for a, b in [(-4503599627370495.5, 4503599627370495.0), (-4503599627370495.5, 4503599627370496.0),
                 (-2251799813685248.5, 2251799813685248.0)]:
        lbeta_row(a, b)
        lbeta_row(a, b, name="beta")
    # beta: the same reductions.
    for a, b in [(1.65e-230, -171.5), (1e3, 9e2), (5.0, 1e6), (100.0, 1e3), (200.0, -0.5),
                 (-171.5, 0.5), (-200.5, 3.25), (-200.5, -0.5), (200.25, -100.5), (-2.5, 0.5 - 2.0**-54)]:
        lbeta_row(a, b, name="beta")
    # The quotient leaves the normal range although a + b is below Gamma^-1(MAX).
    for a, b in [(91.136880305876, 80.34062777261013), (57.412717261236125, 114.03387367602886)]:
        lbeta_row(a, b, ("f64",))
        lbeta_row(a, b, ("f64",), name="beta")
    for a, b in [(-53.99999999934134, 2.2133241391419165e-20), (-23.999999999988702, -2.860755554134842e-16)]:
        lbeta_row(a, b, name="beta")
    # Subnormal B (Df64 returned 0).
    for a, b in [(242.51005945888858, 1560.7679255954304), (711.0283948204441, 397.363757960345)]:
        lbeta_row(a, b, name="beta")


def cancellation_switch(a):
    """The b where ln Gamma(a) = 32 |ln B(a, b)|, the switch between xsf's sum
    and the forms without cancellation."""
    lo, hi = 1e-3, a
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        with mp.workprec(200):
            v, _, _ = beta_parts(mpf(a), mpf(mid))
            if -32 * v < mp.loggamma(a):
                lo = mid
            else:
                hi = mid
    return lo


def gen_switches():
    for a in [200.0, 1e4]:
        b = cancellation_switch(a)
        for x in [b * 0.999, down(b), b, up(b), b * 1.001]:
            lbeta_row(a, x, ("f64",))
    # A gamma value of the quotient next to the 2^-1030 limit.
    for a in [-171.5, -172.5, -173.5, -174.5]:
        lbeta_row(a, 10.0, ("f64",), name="beta")


# ---- binom


def binom_value(n, k):
    a, b = 1 + n - k, 1 + k
    pn, pa, pb = mp.digamma(n + 1), mp.digamma(a), mp.digamma(b)
    cond = abs(n * (pn - pa)) + abs(k * (pa - pb))
    ln_b = mp.re(mp.loggamma(a) + mp.loggamma(b) - mp.loggamma(a + b))
    value = gamma_sign(n + 1) * gamma_sign(a) * gamma_sign(b)
    value *= mp.exp(mp.re(mp.loggamma(n + 1) - mp.loggamma(a) - mp.loggamma(b)))
    return [value, ln_b, cond]


def binom_row(n, k):
    value, ln_b, cond = two_precisions(binom_value, [n, k])
    with mp.workprec(200):
        bound = max(mpf("1e-13"), 16 * EPS * (1 + abs(ln_b) + cond))
    emit("binom", "f64", [n, k], value, bound)


def gen_binom():
    # The rounding of 1 + n - k and 1 + k: large k or n, negative arguments.
    for n, k in [
        (13.649662923675663, 141721928.41050297), (-31.03734001997554, 50195865.87445422),
        (-10.97834572487921, 28032480.5954553), (14.257270191892475, 8963311.5269994),
        (30.48271442539142, 24411481.98349163), (-59.45544058589344, 975496.5029371621),
        (18.14954217864909, 866327211.8710847), (-36.14050919589622, 392634369.3115412),
        (42.82424731378836, 34891373.8680509), (-10624545128.450947, -26.911990188793233),
        (-21.440519852081984, 361191.7749158614), (-975.9995530361664, 0.12230041950563675),
        (76.98800174070756, 58629.96363672071), (-0.036422118026814804, 567658.2607155854),
        (59.54015710439956, 1146287.6253234933), (1e5, 60.5), (250.5, 1e-10), (1000.3, 0.7),
        # Small n: n + 1 is rounded too.
        (1e-10, 30.3), (-1e-10, 40.7), (0.1, 25.25), (-0.9999999999, 33.5),
        # Next to a pole of Gamma(1 + n - k): the exact distance.
        (20.3, 99.30000000001), (20.3, 99.29999999999), (-5.7, 300.3000000001),
        (100.1, 1234.1000000001), (7.0 + 2.0**-49, 50.0),
        # Next to a pole of Gamma(1 + k) and of Gamma(n + 2).
        (10.5, -30.000000001), (-30.000000001, 5.5), (-200.0000000001, -0.3),
        # A zero of 1 / B at the rounded arguments: its sign stays xsf's.
        (-129.94471261405153, -4503599627370495.5),
    ]:
        binom_row(n, k)


# ---- poch


def poch_value(a, m):
    s = a + m
    lg = lambda x: mp.re(mp.loggamma(x))
    a_pole = a <= 0 and a == mp.floor(a)
    s_pole = s <= 0 and s == mp.floor(s)
    if a_pole and s_pole:
        n = int(m)
        return [(-1) ** (n % 2) * mp.gamma(1 - a) / mp.gamma(1 - a - n)]
    if a_pole:
        return [mpf(0)]
    if s_pole:
        return [mpf("inf")]
    return [gamma_sign(s) * gamma_sign(a) * mp.exp(lg(s) - lg(a))]


def poch_row(a, m):
    (v,) = two_precisions(poch_value, [a, m])
    emit("poch", "f64", [a, m], v, 5e-13)
    emit("poch", "df64", [a, m], v, 1e-29)


def gen_poch():
    for a, m in [(1.09e-114, 177.5), (1.2184e-320, 102.5)]:
        poch_row(a, m)
    # The product of the reduction next to the overflow threshold.
    for a in [1e-300, 1e-150, 1e-20, 0.3]:
        for m in [170.5, 171.5, 172.5, 200.5]:
            poch_row(a, m)
    # The remaining factor next to the underflow range: a tiny.
    for a in [5e-324, 1e-320, down(2.0**-1022), 2.0**-1022, 1e-305, 1e-200, down(1e-200), up(1e-200)]:
        for m in [0.5, 7.25, 150.75, 250.5, -0.5]:
            poch_row(a, m)
    # A pole of Gamma(a + m) reached through an underflowing product.
    for a, m in [(-391.5, -391.5), (-386.5, -386.5), (-399.5, -399.5),
                 (-999999.9999999999, 999999.9999999999)]:
        poch_row(a, m)
    # Negative arguments and poles.
    for a, m in [(-170.5, 180.25), (-2.0**-1074, 200.5), (-1e-300, 175.5), (-150.0 - 2.0**-40, 320.5),
                 (-3.0, 400.0), (-200.5, 390.0), (0.5, -200.0), (1e-300, -1.5), (300.5, -300.0),
                 (10000.0, 80.5), (up(10000.0), 80.5), (1e300, 1.5), (1e-310, 1.0 - 2.0**-53)]:
        poch_row(a, m)


# ---- Carlson


def rf(x, y, z):
    while True:
        a = (x + y + z) / 3
        if max(abs(a - x), abs(a - y), abs(a - z)) < a * mpf(10) ** -8:
            xx, yy = (a - x) / a, (a - y) / a
            zz = -xx - yy
            e2, e3 = xx * yy - zz * zz, xx * yy * zz
            return (1 - e2 / 10 + e3 / 14 + e2 * e2 / 24 - 3 * e2 * e3 / 44) / mp.sqrt(a)
        sx, sy, sz = mp.sqrt(x), mp.sqrt(y), mp.sqrt(z)
        lam = sx * sy + sy * sz + sz * sx
        x, y, z = (x + lam) / 4, (y + lam) / 4, (z + lam) / 4


def rd(x, y, z):
    total, fac = mpf(0), mpf(1)
    while True:
        a = (x + y + 3 * z) / 5
        if max(abs(a - x), abs(a - y), abs(a - z)) < a * mpf(10) ** -8:
            xx, yy = (a - x) / a, (a - y) / a
            zz = -(xx + yy) / 3
            e2 = xx * yy - 6 * zz * zz
            e3 = (3 * xx * yy - 8 * zz * zz) * zz
            e4 = 3 * (xx * yy - zz * zz) * zz * zz
            e5 = xx * yy * zz**3
            p = (1 - mpf(3) / 14 * e2 + e3 / 6 + mpf(9) / 88 * e2 * e2 - mpf(3) / 22 * e4
                 - mpf(9) / 52 * e2 * e3 + mpf(3) / 26 * e5)
            return 3 * total + fac * p / a / mp.sqrt(a)
        sx, sy, sz = mp.sqrt(x), mp.sqrt(y), mp.sqrt(z)
        lam = sx * sy + sy * sz + sz * sx
        total += fac / sz / (z + lam)
        fac /= 4
        x, y, z = (x + lam) / 4, (y + lam) / 4, (z + lam) / 4


def rg(x, y, z):
    """DLMF 19.21.10 with the middle argument last: every term is positive."""
    x, z, y = sorted([x, y, z])
    if z == 0:
        return mp.sqrt(y) / 2
    return (z * rf(x, y, z) - (x - z) * (y - z) * rd(x, y, z) / 3 + mp.sqrt(x * y / z)) / 2


def carlson_row(name, args, kinds=("f64", "df64")):
    f = {"elliprd": rd, "elliprg": rg}[name]
    # The series error is (10^-8)^8 = 10^-64: far below both precisions.
    (v,) = two_precisions(lambda *a: [f(*a)], args)
    es = [math.frexp(a)[1] for a in args if a != 0]
    if es and max(es) - min(es) < 60 and abs(max(es)) < 60:
        with mp.workprec(300):
            other = getattr(mpmath, name)(*[mpf(a) for a in args])
            if abs(other - v) > mpf(10) ** -30 * v:
                problems.append(f"formulas disagree for {name}{args}: {v} {other}")
    for kind in kinds:
        emit(name, kind, args, v, 1e-15 if kind == "f64" else 1e-30)


def gen_carlson():
    big = 2.0**300
    wide = 2.0**-120
    # elliprd
    carlson_row("elliprd", [1e308, 1e308, 0.5])
    for a in [
        [MAX, MAX, 0.5], [MAX, MAX, 2.0**-1022], [1e308, 2.0, 1e-300], [MAX, 1e-300, 1e300],
        [1.5e308, 1.5e308, 1.5e308], [1e-300, 1e-300, 1e-300], [2e-205, 3e-205, 4e-205],
        [2.6e-302, 5.7e-76, 4.5e305], [1e300, 1e300, 1e-200], [1.0, 2.0, 1e300],
        [1.8e-301, 6.3e-302, 2.8e-302], [MAX, 5e-324, 1.0], [1e308, 1e308, 4.5e-308],
        [1e-308, 1.0, MAX], [1e-200, 1e-200, 1e100],
        # xsf: finite and off by 2e-3.
        [1.1883781373189648e-305, 4.033818235420124e-305, 7.70547690584055e+205],
    ]:
        carlson_row("elliprd", a)
    # f64 elliprd where xsf's denominators overflow (normal and subnormal values).
    for a in [
        [1.7353601671540928e204, 1.1867112840602662e75, 2.9024141320487017e205],
        [2.4621382456315613e101, 8.41619270296629e140, 3.3678290138614485e206],
        [8.072255067584542e94, 1.7018696403614887e182, 8.739478158844843e206],
        [4.6530009375045693e-07, 1.8503141385154698e126, 2.381086818053711e207],
        [2.0**683, 2.0**683, 2.0**683], [2.0**690, 1.0, 2.0**690],
    ]:
        carlson_row("elliprd", a, ("f64",))
    # Both sides of 16 / (eps MAX), below which xsf's value is not kept:
    # R_D(a, a, a) = a^-1.5 and two unequal arguments.
    edge = 16 / MAX / EPS
    a0 = edge ** (-2 / 3)
    for a in [a0 * 0.999, *around(a0), a0 * 1.001]:
        carlson_row("elliprd", [a, a, a], ("f64",))
    for f in [0.99, 0.999999, 1.000001, 1.01]:
        carlson_row("elliprd", [1.0, a0 * f, a0 * f], ("f64",))
    # Df64 above 1e-292, its documented range.
    for a in [[a0 * 0.9, a0 * 0.9, a0 * 0.9], [1.0, a0 * 0.01, a0 * 0.01], [1e-200, 1e-200, 1e193]]:
        carlson_row("elliprd", a, ("df64",))
    # Arguments all next to the top of the range: R_D underflows, and the means
    # of the wide form must not overflow.
    for t in [MAX, down(MAX), *around(2.0**1000), 2.0**1023]:
        carlson_row("elliprd", [t, t, t])
    carlson_row("elliprd", [MAX, MAX, 2.0**1000])
    carlson_row("elliprd", [2.0**1000, MAX, MAX])
    # elliprg
    carlson_row("elliprg", [0.5, 1e308, 1e308])
    for a in [
        [MAX, MAX, MAX], [1261.5, 3.9e307, 9e306], [3.3e76, 46.9, 2.2e238],
        [1.56e-307, 5.6e-292, 7.3e307], [0.0, 1e308, MAX], [1.9e-300, 3.4e302, 6e-319],
        [1.88e-125, 7.17e304, 3.26e307], [2.0**-1022, 2.0**-1022, 1.0], [MAX, 1e-308, 1e-308],
        [3e-308, 4e-308, 6e-308], [1e-301, 1.0, 2.0],
    ]:
        carlson_row("elliprg", a)
    # Across 2^300 (scaling), 2^-120 (the limits) and a spread of 2^600.
    for z in around(big):
        carlson_row("elliprg", [1.0, 2.0, z])
    for y in around(2.0 * big * wide):
        carlson_row("elliprg", [1.0, y, 2.0 * big])
    for x in around(big * wide * wide):
        carlson_row("elliprg", [x, big * wide, 2.0 * big])
    for x in around(1.0 / big):
        carlson_row("elliprg", [x, 1.0, big])
        carlson_row("elliprd", [x, 1.0, big])
        carlson_row("elliprd", [1.0, big, x])
    # The two width switches (ratios of 2^-120), at the scales 2^±301.
    for s in [2.0**301, 2.0**-301, 2.0**1000]:
        for y in around(wide * s):
            carlson_row("elliprg", [y / 3, y, s])
        for x in around(wide * s * 0.75):
            carlson_row("elliprg", [x, 0.75 * s, s])
    # The threshold 2^300 of the extreme region.
    for z in around(big) + around(2 * big):
        carlson_row("elliprg", [1.0, 2.0, z])
        carlson_row("elliprg", [1.0, z / 3, z])


def generate():
    rows.clear()
    gen_beta()
    gen_switches()
    gen_binom()
    gen_poch()
    gen_carlson()
    if problems:
        raise SystemExit("\n".join(problems))
    head = [
        "# Generated by scripts/gen_lbeta_ends.py; do not edit.",
        f"# Python {platform.python_version()}, mpmath {mpmath.__version__},"
        f" {datetime.date.today().isoformat()}.",
        "# function,type,a0,a1,a2,ref_hi,ref_lo,tol",
    ]
    return "\n".join(head + rows) + "\n"


def body(text):
    return [line for line in text.splitlines() if not line.startswith("#")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    text = generate()
    if check:
        if body(text) != body(DEST.read_text()):
            raise SystemExit(f"{DEST} differs from the generated table")
        print(f"{DEST.name}: {len(rows)} rows match")
    else:
        DEST.write_text(text)
        print(f"wrote {len(rows)} rows")


if __name__ == "__main__":
    main()
