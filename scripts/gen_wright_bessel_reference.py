# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "scipy==1.16.3"]
# ///
"""Wright's generalized Bessel function references for #20 (SciPy 1.16.3 names
wright_bessel and log_wright_bessel).

uv run scripts/gen_wright_bessel_reference.py [--check]

Each row holds the arguments (double-double pairs), Phi and ln Phi as double-doubles, the size
S = |k* ln x| + |ln Gamma(k*+1)| + |ln Gamma(a k* + b)| of the parts of the logarithm of the
largest term (x + |ln Gamma(b)| for a = 0), and SciPy's two values.

Oracle: the defining series (DLMF 10.46.1), every term around the largest one, one by one, at
two working precisions that must agree (the Rust code strides over the terms or uses xsf's
branches). Where that is too long: Wright's large-argument expansion with its first correction
(huge Z), or -ln Gamma(b) where the other terms cannot show. The series is also checked here
against two other routes: the modified Bessel function at a = 1 (DLMF 10.46.2) and Hankel's
contour integral for 1/Gamma summed with the series, int exp(t + x t^-a) t^-b dt / (2 pi i).
"""

import argparse
import datetime
import math
import multiprocessing
import os
from pathlib import Path
import platform
import random
import sys

import mpmath as mp
import scipy
from scipy import special as sc

DATA = Path(__file__).resolve().parents[1] / "crates/tsci-specials/tests/data/wright_bessel.csv"
INF = float("inf")
EXTRA_DIGITS = (40, 60)
FULL_SUM_PEAK = 30000
# ln(f64::MAX)
LN_MAX = "709.782712893383996732"


def peak(a, b, x):
    """The index of the largest term, in f64."""
    def slope(k):
        y = a * k + b
        if y == 0:
            return INF
        if y == INF:
            return -INF
        with mp.workdps(20):
            # a psi(y) with psi(y) = -1/y - gamma + O(y): psi itself leaves f64 for a tiny y.
            a_psi = -(a / y) - a * 0.5772156649015329 if y < 1e-8 else a * float(mp.digamma(y))
            return math.log(x) - float(mp.digamma(k + 1)) - a_psi

    if b > 0 and slope(0.0) <= 0:
        return 0.0
    lo, hi = 0.0, 1.0
    while slope(hi) > 0 and hi < 1e307:
        lo, hi = hi, hi * 16
    while hi - lo > max(0.25, 1e-15 * hi):
        mid = math.sqrt(lo * hi) if 0 < lo < hi / 4 else (lo + hi) / 2
        lo, hi = (mid, hi) if slope(mid) > 0 else (lo, mid)
    return lo


def lg(v):
    return mp.loggamma(v)


def term_log(a, b, lx, k):
    y = a * k + b
    return -mp.inf if y == 0 else k * lx - lg(k + 1) - lg(y)


def size_of(a, b, x):
    """S of the module documentation, to a few digits."""
    with mp.workdps(30):
        a_, b_, x_ = mp.mpf(a), mp.mpf(b), mp.mpf(x)
        if x == 0:
            return abs(lg(b_)) if b else mp.mpf(0)
        if a == 0:
            return x_ + (abs(lg(b_)) if b else 0)
        k = math.floor(peak(a, b, x))
        lx = mp.log(x_)
        if b == 0:
            k = max(k, 1)
        k = mp.mpf(k)
        if term_log(a_, b_, lx, k + 1) > term_log(a_, b_, lx, k):
            k += 1
        y = a_ * k + b_
        return abs(k * lx) + abs(lg(k + 1)) + abs(lg(y))


def ln_phi(args, extra):
    """ln Phi with about `extra` significant digits beyond the cancellation."""
    a, al, b, bl, x, xl = args
    S = size_of(a, b, x)
    # Where the k = 0 term dominates, ln Phi can be the next term alone, whose logarithm then
    # sets the digits needed.
    with mp.workdps(30):
        following = abs(lg(mp.mpf(a) + mp.mpf(b))) if a and b + a > 0 else 0
    digits = extra + int(mp.log10(S + following + 10))
    with mp.workdps(digits):
        A, B, X = mp.mpf(a) + mp.mpf(al), mp.mpf(b) + mp.mpf(bl), mp.mpf(x) + mp.mpf(xl)
        if x == 0 or a == 0:
            if b == 0:
                return -mp.inf
            return (X if a == 0 else 0) - lg(B)
        k0 = peak(a, b, x)
        lx = mp.log(X)
        if a < 1e-60 and b < 1e-60 and A * X + B < mp.mpf("1e-70"):
            # 1/Gamma(y) = y to 70 digits for y = a k + b, and sum x^k (a k + b) / k! = e^x (a x + b).
            return X + mp.log(A * X + B)
        if a < 1e-60 and A * X < mp.mpf("1e-70") and (b == 0 or b >= 1e-3):
            # To first order in a: e^x / Gamma(b), or a x e^x at b = 0.
            return X - lg(B) if b else mp.log(A) + lx + X
        if k0 > FULL_SUM_PEAK:
            Z = (A * X) ** (1 / (1 + A))
            if Z > mp.mpf("1e13") and B * B < Z * mp.mpf("1e-14") and a < 100:
                c1 = -((2 * A + 1) * (A + 2) - 12 * B * (1 + A - B)) / (24 * (1 + A))
                return (mp.mpf(1) / 2 - B) * mp.log(Z) + (1 + A) / A * Z - mp.log(2 * mp.pi * (1 + A)) / 2 + mp.log1p(c1 / Z)
            if b > 1 and X * mp.exp(-A * mp.log(B)) < abs(lg(B)) * mp.mpf("1e-45"):
                return -lg(B)
            assert k0 / (1 + a) < 4e6, ("no oracle", args, k0)
        k0 = int(math.floor(k0))
        if b == 0:
            k0 = max(k0, 1)
        if term_log(A, B, lx, k0 + 1) > term_log(A, B, lx, k0):
            k0 += 1
        top = term_log(A, B, lx, k0)
        if top == -mp.inf:
            return top
        cut = -(extra - 2) * mp.log(10)
        rest = []
        for ks in (range(k0 - 1, -1, -1), range(k0 + 1, 10**9)):
            for k in ks:
                t = term_log(A, B, lx, k) - top
                if t > -mp.inf:
                    rest.append(mp.exp(t))
                if t < cut:
                    break
        return top + mp.log1p(mp.fsum(rest))


def dd(v):
    if mp.isinf(v):
        return (INF if v > 0 else -INF, 0.0)
    hi = float(v)
    if math.isinf(hi) or hi == 0.0:
        return (hi, 0.0)
    lo = float(v - mp.mpf(hi))
    s = hi + lo
    return (s, (hi - s) + lo)


def reference(args):
    with mp.workdps(100):
        low, high = (ln_phi(args, e) for e in EXTRA_DIGITS)
        if mp.isfinite(high):
            assert abs(low - high) <= mp.mpf("1e-34") * abs(high), (args, low, high)
        else:
            assert low == high, (args, low, high)
    digits = 60 + int(mp.log10(abs(high) + 10)) if mp.isfinite(high) else 60
    with mp.workdps(digits):
        if high == -mp.inf:
            value = mp.mpf(0)
        elif high > mp.mpf(LN_MAX):
            value = mp.inf
        elif high < -800:
            value = mp.mpf(0)
        else:
            value = mp.exp(high)
    with mp.workdps(100):
        parts = [*dd(value), *dd(high)]
    a, b, x = args[0], args[2], args[4]
    parts.append(float(size_of(a, b, x)))
    parts.append(float(sc.wright_bessel(a, b, x)))
    parts.append(float(sc.log_wright_bessel(a, b, x)))
    return ",".join(repr(v) for v in [*args, *parts])


def self_test():
    """The series oracle against the Bessel function and against the contour integral."""
    zero = (0.0, 0.0, 0.0)
    for b, x in ((0.0, 2.0), (0.5, 1e-3), (1.0, 7.0), (2.5, 300.0), (30.0, 1e4), (170.0, 1e5)):
        args = (1.0, 0.0, b, 0.0, x, 0.0)
        with mp.workdps(60):
            B, X = mp.mpf(b), mp.mpf(x)
            nu = B - 1 if b else mp.mpf(1)
            power = (1 - B) / 2 if b else mp.mpf(1) / 2
            want = power * mp.log(X) + mp.log(mp.besseli(nu, 2 * mp.sqrt(X), maxterms=10**6))
            assert abs(ln_phi(args, 45) - want) <= mp.mpf("1e-40") * max(1, abs(want)), args
    for a, b, x in ((0.5, 1.5, 3.0), (0.2, 0.0, 10.0), (0.9, 4.0, 40.0)):
        args = (a, 0.0, b, 0.0, x, 0.0)
        with mp.workdps(40):
            A, B, X = mp.mpf(a), mp.mpf(b), mp.mpf(x)
            # The contour: the circle |t| = r, and both sides of the negative axis beyond it.
            r = max(mp.mpf(1), X ** (1 / (1 + A)))

            def f(t):
                return mp.exp(t + X * mp.power(t, -A)) * mp.power(t, -B)

            circle = mp.quad(lambda p: f(r * mp.expj(p)) * r * mp.expj(p), [-mp.pi, -mp.pi / 2, 0, mp.pi / 2, mp.pi]) / (2 * mp.pi)

            def ray(s):
                za, zb = X * mp.power(s, -A), mp.power(s, -B)
                return mp.exp(-s + za * mp.cospi(A)) * zb * mp.sin(za * mp.sinpi(A) + mp.pi * B)

            line = mp.quad(ray, [r, r + 10, r + 40, r + 120]) / mp.pi
            want = mp.exp(ln_phi(args, 30))
            assert abs(mp.re(circle) + line - want) <= mp.mpf("1e-25") * want, (args, circle, line, want)
    print("self-test passed: a = 1 against I_nu, three points against the contour integral")
    return zero


def step(v, n=1):
    for _ in range(abs(n)):
        v = math.nextafter(v, INF if n > 0 else -INF)
    return v


def around(v):
    return (step(v, -1), v, step(v, 1))


def points():
    out = []

    def add(a, b, x, al=0.0, bl=0.0, xl=0.0):
        out.append((float(a), al, float(b), bl, float(x), xl))

    # xsf's region boundaries: the series in a = 0.
    for a in around(1e-3):
        add(a, 3.0, 5.0)
    for a in around(1e-4):
        add(a, 60.0, 50.0)
    for a in around(1e-5):
        add(a, 100.0, 500.0)
    for b in around(50.0):
        add(5e-4, b, 5.0)
    for b in around(70.0):
        add(5e-5, b, 50.0)
    for b in around(170.0):
        add(5e-6, b, 500.0)
    for x in around(9.0):
        add(5e-4, 3.0, x)
    for x in around(100.0):
        add(5e-5, 3.0, x)
    for x in around(709.782712893384):
        add(5e-6, 3.0, x)
    for x in around(1e3):
        add(5e-6, 100.0, x)
    for a, xs in ((5e-6, (1.0, 10.0, 100.0)), (5e-5, (1e-2, 1.0, 10.0)), (5e-4, (1e-5, 1e-1, 1.0))):
        for x in xs:
            for b in (0.0, 2.0):
                add(a, b, x)
                add(a, b, step(x))
    for b in around(1e-3):
        add(5e-4, b, 2.5)
    # The Taylor series in x.
    for x in (*around(1.0), *around(2.0)):
        add(0.3, 0.0, x)
        add(2.5, 3.5, x)
    # Large a, and the position of the largest term where it is left to the series.
    for a in around(5.0):
        add(a, 2.0, 50.0)
    for a in around(10.0):
        add(a, 2.0, 1e12)
    for a in (6.0, 30.0):
        x = math.exp((1 + a) * math.log(12.5) + a * math.log(a))
        for v in (x * 0.999, x * 1.001):
            add(a, 1.5, v)
    add(5.0, 20.0, 1e10)
    # f64: the series from k = 0 gives up where a k + b passes 170, where x^k/k! leaves the
    # range, and where the sum is below 1e-280.
    for b in (60.0, 100.0, 140.0, 168.0):
        add(1.5, b, 500.0)
    add(0.1, 10.0, 709.782712893384)
    add(0.1, 20.0, 709.782712893384)
    for b in (165.0, 175.0):
        add(0.5, b, 3.0)
    # a = 0: tiny b, and results towards the subnormal range.
    for b in around(1e-17):
        add(0.0, b, 5.0)
    add(0.0, 3.6e-310, 1.4e-33)
    add(0.0, 177.8470041890016, 0.18410167685266066)
    # The second term as a product up to a + b = 256.
    for b in around(106.0):
        add(150.0, b, 2.0)
    for b in around(150.0):
        add(0.0, b, 300.0)
    # A far peak whose two logarithms cancel.
    add(4.291918803374047e-58, 2.517606043795504e-107, 1.5340488074724885e290)
    # e^x / Gamma(b) is finite although e^x, or the numerator of its Lanczos form, is not.
    for b, x in ((0.01, 712.0), (1e-5, 720.0), (0.1, 710.0), (1e-3, 711.0), (0.4, 709.782712893384),
                 (1e-10, 725.0), (1e-17, 745.0), (0.6, 709.79)):
        add(0.0, b, x)
    add(1e-5, 0.01, 709.78)
    add(1e-5, 1.5, 709.79)
    for a in (2e-307, 1e-100, 1e-20):
        add(a, 1.0, 709.782712893384)
    add(1e-6, 0.002, 709.782)
    # Subnormal b and a x in the series in a = 0: e^x scales their rounding up.
    for a, b, x in ((5e-324, 0.0, 700.1), (1e-320, 0.0, 100.1), (1e-318, 0.0, 700.1), (5e-324, 5e-324, 700.1),
                    (1e-320, 1e-320, 9.5), (0.0, 1e-320, 700.0), (3e-310, 1e-312, 50.0), (1e-300, 1e-305, 1e-12),
                    (1e-315, 0.0, 1e-5), (1e-220, 0.0, 690.0), (2e-160, 1e-250, 1e-90)):
        add(a, b, x)
    # The ratio of the second term to the first for a tiny b, where x / b overflows.
    for a, b, x in ((1e-310, 1e-310, 0.1), (1e-310, 1e-310, 0.01), (5e-324, 5e-324, 0.2), (1e-320, 1e-310, 0.15),
                    (1e-310, 1e-320, 1e-12), (1e-305, 1e-305, 0.1), (0.0, 1e-310, 0.1), (3.0, 1e-310, 2.0),
                    (0.5, 1e-320, 0.5), (1e-290, 1e-310, 1e-22), (200.0, 5e-324, 1e3)):
        add(a, b, x)
    add(1e-310, 1e-310, 0.1, 0.0, 0.0, math.ulp(0.1) / 3)
    # a k + b at the largest term below 2^-960, where its low word is subnormal (double-double),
    # or itself subnormal at the nodes between the integers.
    add(1.921421037035e-312, 2.57947e-319, 598590.0538990104)
    for a, b in ((5e-324, 0.0), (5e-324, 5e-324), (2e-312, 2.6e-319), (7e-318, 1e-310),
                 (1e-300, 1e-310), (1e-297, 0.0), (1e-295, 3e-294)):
        for x in (1.0, 17.3, 750.0, 598590.0538990104, 1e8):
            add(a, b, x)
    # The same for a + b in the ratio of the second term to the first.
    for a, b, x in ((3e-300, 1e-300, 0.1), (1.7e-300, 1.1e-298, 0.3), (1e-295, 3e-321, 1e-40), (2e-310, 7e-295, 0.2)):
        add(a, b, x)
    for a, b in ((0.5, 1.0), (1.0, 0.0), (2.5, 10.0), (4.9, 3.0)):
        x = (3.0 * (14 + b * b / (2 * (1 + a)))) ** (1 + a) / a
        for v in (x * (1 - 1e-12), x * (1 + 1e-12)):
            add(a, b, v)
    # The limit of the Rust a, b of xsf.
    for v in around(178.47241115886637):
        add(v, 1.0, 3.0)
        add(1.0, v, 3.0)
    # a = 0 and its path switches.
    for x in (*around(700.0), 1e-300, 5.0, 710.0):
        add(0.0, 2.0, x)
    for b in around(170.0):
        add(0.0, b, 300.0)
    add(0.0, 200.0, 800.0)
    add(0.0, 1e-300, 1e-300)
    add(0.0, 0.0, 3.0)
    add(0.0, 2.5, 1e300)
    add(0.0, 1e300, 1e300)
    # x = 0.
    for b in (0.0, 5e-324, 1e-300, 0.5, 1.0, 2.0, 10.0, 171.0, 200.0, 1e5):
        add(0.7, b, 0.0)
    # The series of the Rust code: its step changes where the width is 16.
    for a, b in ((0.5, 1.0), (1.5, 0.0), (4.0, 40.0)):
        k = 256 * (1 + a)
        for f in (0.9, 1.1):
            x = math.exp(math.log(k * f) + a * math.log(a * k * f + b))
            if x < 1e308:
                add(a, b, x)
    # Laplace beyond 1/sqrt(eps): f64 near 6.7e7, double-double near 4.5e15.
    for f in (0.99, 1.01):
        k = f * 6.7108864e7
        add(30.0, 2.0, math.exp(math.log(k) + 30 * math.log(30 * k)))
        k = f * 4.503599627370496e15
        add(1.5, 2.0, math.exp(math.log(k) + 1.5 * math.log(1.5 * k)))
    # g(k*) with the logarithms combined beyond 1e15.
    for f in (0.99, 1.01):
        add(1.0, 0.5, f * 1e30)
    # Extremes of every argument.
    for a in (5e-324, 1e-300, 1e-20, 1.0, 100.0, 1e5, 1e20, 1e300):
        for b in (0.0, 5e-324, 1e-300, 1.0, 100.0):
            for x in (5e-324, 1e-300, 1.0, 1e3):
                if (a, b, x) == (1.0, 100.0, 1e3) or random.Random(f"{a}{b}{x}").random() < 0.3:
                    add(a, b, x)
    for x in (1e10, 1e100, 1e308):
        for a in (1e-300, 0.5, 1.0, 5.0, 50.0, 1e300):
            if a == 1e-300 and x > 1e100:
                continue
            add(a, 1.0, x)
            add(a, 0.0, x)
    add(1.0, 1e300, 1e5)
    add(1.0, 1e40, 1e5)
    add(2.0, 1e6, 1e15)
    add(0.5, 1e5, 1e6)
    add(1.0, 1e5, 1e10)
    # Where ln Phi is near zero.
    add(100.0, 1.0, 1.5)
    add(100.0, step(1.0, -1), 2.5)
    add(10.0, step(1.0, -1), 3.63e-10)
    add(1e-4, 1.0, 1e-10)
    add(20.0, 1.0, 2.5)
    # The overflow edge, and b = 0 where the leading term vanishes.
    for x in (1.2e5, 1.3e5):
        add(1.0, 1.0, x)
    for a in (135.0, 176.0):
        add(a, 0.0, 0.5)
        add(a, 0.0, 30.0)
    add(1e-145, 0.0, 812.0)
    # SciPy's NaN region, and cases where its integral representation fails.
    for a, b, x in ((0.5, 100.0, 1e5), (1.0, 150.0, 1e5), (1.8, 100.0, 1e6), (1.044, 78.03, 2.4e5),
                    (4.864, 93.15, 5.5e14), (2.119, 105.8, 2.08e8), (2.415e-4, 45.68, 814.0),
                    (4.054, 154.2, 1.631e10), (0.2173, 162.1, 1.709e4), (4.946, 9.55e-241, 1.955e6)):
        add(a, b, x)
    # SciPy's test_wright_bessel.py: the grid of less accurate points.
    for a, b, x in ((0.1, 100.0, 709.7827128933841), (0.5, 10.0, 709.7827128933841), (0.5, 10.0, 1000.0),
                    (0.5, 100.0, 1000.0), (1.0, 20.0, 1e5), (1.0, 100.0, 1e5), (1.0000000000000222, 20.0, 1e5),
                    (1.5, 0.0, 500.0), (1.5, 2.220446049250313e-14, 500.0), (1.5, 1e-10, 500.0),
                    (1.5, 1e-5, 500.0), (1.5, 0.1, 500.0), (1.5, 20.0, 1e5), (1.5, 100.0, 1e5)):
        add(a, b, x)
    # Double-double arguments with a nonzero low part.
    for a, b, x in ((0.3, 0.7, 2.5), (1.5, 0.1, 500.0), (7.0, 2.0, 1e6), (0.5, 30.0, 4e4), (3.0, 0.0, 0.1)):
        add(a, b, x, math.ulp(a) / 3, math.ulp(b) / 3, -math.ulp(x) / 3)
    # Random points over the whole domain.
    r = random.Random(20)

    def pick(lo, hi):
        return 10 ** r.uniform(lo, hi)

    for _ in range(320):
        a = r.choice([pick(-300, -5), pick(-6, -3), pick(-3, 0), r.uniform(0, 5), r.uniform(0, 5),
                      r.uniform(5, 20), pick(1.3, 2.25), r.uniform(0.3, 2)])
        b = r.choice([0.0, pick(-300, -3), r.uniform(0, 2), r.uniform(0, 10), r.uniform(0, 50), r.uniform(50, 178),
                      pick(2.3, 4)])
        x = r.choice([pick(-300, 0), r.uniform(0, 2), r.uniform(2, 100), pick(2, 3), pick(3, 6), pick(6, 12),
                      pick(12, 300)])
        if a > 0 and peak(a, b, x) > 3000:
            # Keep the run short; the far peaks have their own rows above.
            x = r.uniform(2, 100)
        add(a, b, x)
    seen = set()
    return [p for p in out if not (p in seen or seen.add(p))]


COLUMNS = "a,a_lo,b,b_lo,x,x_lo,value_hi,value_lo,ln_hi,ln_lo,size,scipy,scipy_log"


def header():
    return (
        "# Wright's generalized Bessel function: series oracle of scripts/gen_wright_bessel_reference.py\n"
        f"# generated {datetime.date.today().isoformat()} with Python {platform.python_version()}, "
        f"mpmath {mp.__version__}, SciPy {scipy.__version__}\n"
        f"# {COLUMNS}\n"
    )


def same(old, new):
    """Equal values; SciPy's may differ by the platform's libm."""
    o, n = old.split(","), new.split(",")
    if len(o) != len(n) or o[:11] != n[:11]:
        return False
    for u, v in zip(o[11:], n[11:]):
        u, v = float(u), float(v)
        if not (u == v or (math.isnan(u) and math.isnan(v)) or abs(u - v) <= 1e-9 * abs(v)):
            return False
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    self_test()
    args = points()
    with multiprocessing.Pool(min(4, os.cpu_count() or 1)) as pool:
        rows = pool.map(reference, args, chunksize=1)
    if not check:
        DATA.write_text(header() + "\n".join(rows) + "\n")
        print(f"{len(rows)} rows written")
        return
    old = [line for line in DATA.read_text().splitlines() if not line.startswith("#")]
    bad = [(o, n) for o, n in zip(old, rows) if not same(o, n)]
    if len(old) != len(rows) or bad:
        sys.exit(f"{DATA.name}: {len(old)} rows, {len(rows)} computed; first differences: {bad[:5]}")
    print(f"{len(rows)} rows match")


if __name__ == "__main__":
    main()
