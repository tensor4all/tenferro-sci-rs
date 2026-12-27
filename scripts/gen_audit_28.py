# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mpmath==1.3.0"]
# ///
"""Generate and check `crates/tsci-specials/tests/data/audit_28.csv`, the
references for the remaining defects of tensor4all/tenferro-sci-rs#28.

    uv run scripts/gen_audit_28.py          # write the table
    uv run scripts/gen_audit_28.py --check  # compare with the committed one

Every argument is a double-double `hi + lo` (`f64` rows have `lo = 0`). Each
reference is computed with mpmath (or in exact rational arithmetic) from the
exact sum of the two words at two precisions, which must give the same
double-double, and, where one exists, by a second independent formula.

Columns: function, type, a0_hi, a0_lo, ..., a3_hi, a3_lo (unused arguments
empty), ref_hi, ref_lo, tol. `tol` is the relative tolerance, fixed before the
Rust code ran; subnormal references are compared in units of 2^-1074
(`refdata::error`).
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

DEST = Path(__file__).resolve().parent.parent / "crates/tsci-specials/tests/data/audit_28.csv"
MAX = sys.float_info.max
EPS = 2.0**-52
INF = math.inf

rows = []
problems = []


def up(x):
    return math.nextafter(x, INF)


def down(x):
    return math.nextafter(x, -INF)


def pair(a):
    return a if isinstance(a, tuple) else (float(a), 0.0)


def exact(a):
    return mpf(a[0]) + mpf(a[1])


def frac(a):
    return Fraction(a[0]) + Fraction(a[1])


def to_dd(v):
    """The double-double nearest the mpf `v`, as a normalised pair."""
    if mp.isinf(v) or abs(v) > mpf(MAX):
        return (INF if v > 0 else -INF, 0.0)
    hi = float(v)
    if abs(v) < mpf(2) ** -1022:
        # mpmath rounds to 53 bits before the subnormal rounding: go through
        # the exact rational instead.
        sign, man, exp, _ = v._mpf_
        q = Fraction(int(man)) * Fraction(2) ** int(exp)
        hi = float(-q if sign else q)
        return (hi, 0.0)
    lo = float(v - mpf(hi))
    # `lo` can round to half a unit of `hi`: renormalise the pair.
    total = hi + lo
    return (total, lo - (total - hi))


def same(a, b, scale=None):
    if mp.isinf(a) or mp.isinf(b):
        return a == b
    return abs(a - b) <= mpf(10) ** -34 * max(abs(a), abs(b), scale or 0)


def evaluate(f, args, dps, check=None):
    """`f(*args)` at `dps[0]` and `dps[1]` digits, and `check` at `dps[1]`."""
    values = []
    for d in dps:
        mp.dps = d
        values.append(f(*args))
    mp.dps = dps[1]
    if not same(values[0], values[1]):
        problems.append(f"precisions disagree for {args}: {values}")
    if check is not None:
        other = check(*args)
        if not same(values[1], other):
            problems.append(f"formulas disagree for {args}: {values[1]} {other}")
    return to_dd(values[1])


def add(name, kind, args, ref, tol):
    args = [pair(a) for a in args]
    cells = []
    for i in range(4):
        cells += [repr(args[i][0]), repr(args[i][1])] if i < len(args) else ["", ""]
    rows.append(",".join([name, kind, *cells, repr(ref[0]), repr(ref[1]), repr(tol)]))


def row(name, kind, args, f, tol, dps=(60, 90), check=None):
    args = [pair(a) for a in args]
    add(name, kind, args, evaluate(f, args, dps, check), tol)


def both(name, args, f, tol64, toldd=1e-29, **kw):
    row(name, "f64", args, f, tol64, **kw)
    row(name, "df64", args, f, toldd, **kw)


# ---- ellipj


def am_landen(u, m):
    """am(u | m) by the descending Landen transformation (DLMF 22.20(ii))."""
    a, g, c = [mpf(1)], mp.sqrt(1 - m), [mp.sqrt(m) if m >= 0 else None]
    n = 0
    while abs(c[n]) > mp.eps * 16:
        an, cn = (a[n] + g) / 2, (a[n] - g) / 2
        g = mp.sqrt(a[n] * g)
        a.append(an)
        c.append(cn)
        n += 1
    phi = mpf(2) ** n * a[n] * u
    for k in range(n, 0, -1):
        phi = (phi + mp.asin(c[k] / a[k] * mp.sin(phi))) / 2
    return phi


def am_value(u, m):
    u, m = exact(u), exact(m)
    if m == 0:
        return u
    if m < 0:
        # DLMF 22.17(i): the positive parameter m1 = -m / (1 - m).
        p = 1 - m
        v, m1 = mp.sqrt(p) * u, -m / p
        ph1 = am_landen(v, m1)
        ph0 = mp.atan2(mp.sin(ph1), mp.sqrt(p) * mp.cos(ph1))
        return ph0 + mp.pi * mp.nint((ph1 - ph0) / mp.pi)
    return am_landen(u, m)


def jac(kind):
    def f(u, m):
        if kind == "ph":
            return am_value(u, m)
        u, m = exact(u), exact(m)
        if m == 0:
            return {"sn": mp.sin(u), "cn": mp.cos(u), "dn": mpf(1)}[kind]
        value = mp.ellipfun(kind, u, m=m)
        if abs(mp.im(value)) > mpf(10) ** -60:
            raise SystemExit(f"complex {kind}({u}, {m}): {value}")
        return mp.re(value)

    def check(u, m):
        ph = am_value(u, m)
        if kind == "sn":
            return mp.sin(ph)
        if kind == "cn":
            return mp.cos(ph)
        return mp.sqrt(1 - exact(m) * mp.sin(ph) ** 2)

    return f, (None if kind == "ph" else check)


def ellipj_rows(kind, u, m, tol):
    for c in ("sn", "cn", "dn", "ph"):
        f, check = jac(c)
        row(f"ellipj_{c}", kind, [u, m], f, tol, dps=(90, 130), check=check)


def gen_ellipj():
    # Df64: phases beyond the range of xprec's sin and cos. Phase error
    # 24 * 2^-105 * |u| is the documented bound.
    for u, m in [
        (4e9, 0.0),
        (1e15, 0.25),
        (-1e15, 0.25),
        (1e12, 0.5),
        (1e15, -2.0),
        (3e22, 0.75),
    ]:
        ellipj_rows("df64", u, m, max(1e-29, 24 * 2.0**-105 * abs(u) * 4))
    b = 2.0**30
    for u in [down(b), b, up(b), (b, -(2.0**-40)), (b, 2.0**-40)]:
        for m in [0.0, 0.3]:
            ellipj_rows("df64", u, m, 1e-21)
    # f64: small |m| with |m u| not small. References to the accuracy of the
    # f64 result; 8 eps relative (sn and cn are not near a zero here).
    for u, m in [(1e12, 1e-10), (-1e12, 1e-10), (1e12, -1e-10), (1e6, 5e-10), (1e17, 1e-12), (3000.0, 9e-10)]:
        ellipj_rows("f64", u, m, 8 * EPS)
    # The switch at |m u| = 2^-25.
    for u in [down(64.0), 64.0, up(64.0)]:
        for m in [2.0**-31, -(2.0**-31)]:
            # Below the switch a negative m goes through xsf's transformation,
            # which rounds u sqrt(1 - m) (at most |u| eps / 2 of phase).
            ellipj_rows("f64", u, m, (8 + (64 if m < 0 else 0)) * EPS)


# ---- ellipkinc, elliprc


def ellipk_direct(phi, m):
    """F(phi | m) from R_F on the reduced amplitude (DLMF 19.25.5, 19.2.10)."""
    phi, m = exact(phi), exact(m)
    j = mp.nint(phi / mp.pi)
    r = phi - j * mp.pi
    s, c = mp.sin(r), mp.cos(r)
    value = s * mp.elliprf(c * c, 1 - m * s * s, 1)
    if j:
        value += 2 * j * mp.ellipk(m)
    return value


def gen_ellipkinc():
    h = math.pi / 2
    m1 = down(1.0)
    cases = [(h, m1), (up(h), m1), (down(h), m1), (3 * h, m1), (-3 * h, m1), (5 * h, m1), (h, 1 - 1e-12), (101 * h, m1)]
    # The switch at 1 - m sin^2 phi = 0.01 past the first quarter period.
    edge = math.pi - math.acos(math.sqrt((0.01 - 0.001) / 0.999))
    cases += [(x, 0.999) for x in (edge - 1e-9, edge, edge + 1e-9)]
    for phi, m in cases:
        row("ellipkinc", "f64", [phi, m], ellipk_direct, 8 * EPS, dps=(60, 90),
            check=lambda p, q: mp.ellipf(exact(p), exact(q)))

    def odd_at_one(phi, m):
        phi = exact(phi)
        if abs(phi) >= mp.pi / 2:
            return mp.inf * mp.sign(phi)
        return mp.atanh(mp.sin(phi))

    for phi in [-2.0, 2.0, -h, down(-h), up(-h)]:
        row("ellipkinc", "f64", [phi, 1.0], lambda p, q: (mp.inf * mp.sign(exact(p))) if abs(p[0]) >= h else odd_at_one(p, q), 8 * EPS, dps=(90, 130))
    for phi in [-2.0, 2.0, -h, h, (-h, -6.123233995736766e-17)]:
        row("ellipkinc", "df64", [phi, 1.0], odd_at_one, 1e-29, dps=(90, 130))


def rc_closed(x, y):
    x, y = exact(x), exact(y)
    if y < 0:
        return mp.atanh(mp.sqrt(x / (x - y))) / mp.sqrt(x - y)
    if x == y:
        return 1 / mp.sqrt(x)
    if x < y:
        return mp.atan(mp.sqrt((y - x) / x)) / mp.sqrt(y - x)
    return mp.atanh(mp.sqrt((x - y) / x)) / mp.sqrt(x - y)


def gen_elliprc():
    for x, y in [(1.0, 1e308), (1.0, 1.7e308), (1e-300, 1e308), (1.0, 2.0**1020), (1.0, up(2.0**1020))]:
        row("elliprc", "df64", [x, y], rc_closed, 1e-29, dps=(700, 1000))
        row("elliprc", "f64", [x, y], rc_closed, 8 * EPS, dps=(700, 1000))
    # y < 0: x / (x - y) below the normal range.
    both("elliprc", [1e-300, -1e100], rc_closed, 8 * EPS, dps=(700, 1000))
    y = -(2.0**332)
    for x in [down(2.0**-690), 2.0**-690, up(2.0**-690), 2.0**-800]:
        both("elliprc", [x, y], rc_closed, 8 * EPS, dps=(700, 1000))
    # The Df64 switch at x / (x - y) = 2^-900.
    for x in [down(2.0**-568), 2.0**-568, up(2.0**-568)]:
        row("elliprc", "df64", [x, y], rc_closed, 1e-29, dps=(700, 1000))
    # R_F and R_D with a spread wider than the range that can be scaled away.
    rf = lambda x, y, z: mp.elliprf(exact(x), exact(y), exact(z))
    rd = lambda x, y, z: mp.elliprd(exact(x), exact(y), exact(z))
    for args in [[1e-300, MAX, 1e300], [1.0, 2.0**1020, 2.0**1020], [1e-300, 1e308, 1.0]]:
        both("elliprf", args, rf, 8 * EPS, dps=(700, 1000))
    for args in [[1.0, 1e308, 1e308], [1e-300, 1.7e308, 1.0]]:
        both("elliprd", args, rd, 8 * EPS, dps=(700, 1000))


# ---- gamma, digamma, digammainv, beta, binom, poch


def gen_gamma():
    edge = 5.562684646268003e-309  # about 1 / MAX
    for x in [1e-310, -1e-310, down(edge), edge, up(edge), -edge, 5e-324, 1e-308, -1e-308]:
        row("gamma", "df64", [x], lambda a: mp.gamma(exact(a)), 4 * 2.0**-52 if abs(x) < 2.0**-960 else 1e-29, dps=(400, 500))
    b = 2.0**-1000
    for x in [down(b), b, up(b), (b, -(2.0**-1060)), -b]:
        row("gamma", "df64", [x], lambda a: mp.gamma(exact(a)), 1e-15, dps=(400, 500))


def gen_digamma():
    for x in [up(-1.0), up(-2.0), up(-100.0), -0.999999999999, down(-1.0), -1.5, down(-1.5), up(-1.5), -7.75]:
        row("digamma", "f64", [x], lambda a: mp.digamma(exact(a)), 4 * EPS,
            check=lambda a: mp.digamma(1 - exact(a)) - mp.pi / mp.tan(mp.pi * exact(a)))
    b = 2.0**900
    for x in [1e308, MAX, down(b), b, up(b), (b, -(2.0**840)), (1e308, -1e290)]:
        row("digamma", "df64", [x], lambda a: mp.digamma(exact(a)), 1e-30, dps=(400, 500))
    for x in [1e-310, -1e-310]:
        row("digamma", "df64", [x], lambda a: mp.digamma(exact(a)), 1e-15, dps=(400, 500))


def digammainv_value(y):
    y = exact(y)
    # psi(x) = -1/x - gamma + zeta(2) x - ... : Newton from -1/(y + gamma).
    x = -1 / (y + mp.euler)
    for _ in range(8):
        x -= (mp.digamma(x) - y) / mp.zeta(2, x) if x > mpf(10) ** -40 else 0
    return x


def gen_digammainv():
    edge = -(2.0**512)
    for y in [-1.0000000000000001e155, -1.3e154, down(edge), edge, up(edge), -1e200, -1e290, -1e300, -MAX]:
        row("digammainv", "f64", [y], digammainv_value, 4 * EPS, dps=(400, 500))
    for y in [-1.0000000000000001e155, -1.3e154, (edge, 2.0**450), (edge, -(2.0**450)), edge, -1e200]:
        row("digammainv", "df64", [y], digammainv_value, 1e-29, dps=(400, 500))
    for y in [-1e300, -MAX]:
        row("digammainv", "df64", [y], digammainv_value, 4 * EPS, dps=(400, 500))


def lbeta_value(a, b):
    a, b = exact(a), exact(b)
    return mp.loggamma(a) + mp.loggamma(b) - mp.loggamma(a + b)


def gen_lbeta():
    b = 2.0**1000
    for a, c in [(1e308, 1e308), (1e308, 30.0), (1e308, 2.5), (30.0, 1e308), (1e308, 1e300), (MAX, 100.0), (b, 30.0), (up(b), 30.0), (down(b), 30.0)]:
        row("lbeta", "df64", [a, c], lbeta_value, 1e-29, dps=(700, 1000))


def binom_gamma(n, k):
    n, k = exact(n), exact(k)
    return mp.gammaprod([n + 1], [k + 1, n - k + 1])


def binom_exact(n, k):
    """prod_{j < k} (n - j) / (j + 1) in rationals, for an integer k."""
    n, k = frac(n), int(k[0])
    value = Fraction(1)
    for j in range(k):
        value *= (n - j) / (j + 1)
    return mpf(value.numerator) / mpf(value.denominator)


def gen_binom():
    # Integer k: the exact product is the second formula.
    for n, k in [
        (down(20.0), 99.0),
        (up(20.0), 99.0),
        (19.999999999, 171.0),
        (19.999999, 99.0),
        (20.0 + 2.0**-20, 99.0),
        (up(1.0), 150.0),
        (up(-3.0), 99.0),
        (down(-3.0), 120.0),
        (-2.5, 99.0),
    ]:
        row("binom", "f64", [n, k], binom_gamma, 1e-13, dps=(100, 150), check=binom_exact)
    # Non-integer k next to the same pole.
    for n, k in [(up(0.5), 99.5), (down(0.5), 99.5), (down(20.5), 99.5)]:
        row("binom", "f64", [n, k], binom_gamma, 1e-13, dps=(100, 150))
    for n, k in [((20.0, -(2.0**-100)), 171.0), ((20.0, 2.0**-100), 171.0), (down(20.0), 171.0), ((-3.0, 2.0**-100), 150.0)]:
        row("binom", "df64", [n, k], binom_gamma, 5e-29, dps=(100, 150), check=binom_exact)


def poch_exact(a, m):
    a, m = frac(a), int(m[0])
    value = Fraction(1)
    if m >= 0:
        for j in range(m):
            value *= a + j
    else:
        for j in range(1, -m + 1):
            value /= a - j
    q = mpf(value.numerator) / mpf(value.denominator)
    return q


def gen_poch():
    d = 2.0**-1050
    for a, m in [
        ((-172.0, d), 344.0),
        ((-172.0, -d), 344.0),
        ((-172.0, 2.0**-1000), 344.0),
        ((-172.0, 2.0**-60), 344.0),
        ((-200.0, d), 380.0),
        ((172.0, d), -344.0),
        ((-171.0, d), 343.0),
        (1.5, 165.0),
        (1.5, 400.0),
        ((-300.0, d), 302.0),
    ]:
        row("poch", "df64", [a, m], poch_exact, 1e-29, dps=(400, 500))


# ---- stirling2


def stirling_int(n, k):
    """S(n, k) as an exact integer."""
    j = n - k
    c = math.comb
    if j == 0:
        return 1
    if j == 1:
        return c(n, 2)
    if j == 2:
        return c(n, 3) + 3 * c(n, 4)
    if j == 3:
        return c(n, 4) + 10 * c(n, 5) + 15 * c(n, 6)
    total = sum((-1) ** i * c(k, i) * (k - i) ** n for i in range(k + 1))
    return total // math.factorial(k)


def stirling_value(n, k):
    return mpf(stirling_int(int(frac(n)), int(frac(k))))


def gen_stirling2():
    # Temme region (n > 219), documented as about 1e-6 relative.
    for n, k in [(223, 73), (252, 126), (311, 202), (322, 215), (560, 474), (222, 73), (224, 73), (561, 474), (230, 100)]:
        row("stirling2", "f64", [n, k], stirling_value, 2e-6, dps=(400, 500))
    # Closed forms and the near-diagonal sum where an intermediate overflows.
    for j, n in [(1, 1.4e154), (1, 1.8e154), (1, 1.9e154), (2, 1.6e77), (2, 1.8e77), (3, 4.0e51), (3, 4.2e51)]:
        k = (float(n), -float(j))
        row("stirling2", "df64", [n, k], stirling_value, 1e-29, dps=(400, 500))
    # f64: exactly representable n - k, near the overflow of the result.
    for n, k in [(300, 297), (2.0**40, 2.0**40 - 30), (2.0**40, 2.0**40 - 40)]:
        if int(n) - int(k) > 3:
            continue
        row("stirling2", "f64", [n, k], stirling_value, 1e-14, dps=(400, 500))


# ---- zeta, gen_harmonic


def zeta_negative(s, q):
    """zeta(s, q) for integer s >= 2 and non-integer q < 0 by the reflection of
    the polygamma function (DLMF 5.15.6): zeta(s, q) = (-1)^s psi^(s-1)(q) / (s-1)!."""
    s, q = int(exact(s)), exact(q)
    n = s - 1
    cot = mp.diff(lambda t: mp.pi * mp.cot(mp.pi * t), q, n)
    psi = (-1) ** n * mp.polygamma(n, 1 - q) - cot
    return (-1) ** s * psi / mp.factorial(n)


def zeta_shift(s, q):
    """Direct sum of the negative-side terms, for moderate |q|."""
    s, q = int(exact(s)), exact(q)
    n = int(mp.ceil(-q))
    return mp.fsum((q + i) ** -s for i in range(n)) + mp.zeta(s, q + n)


def gen_zeta():
    z = lambda s, q: mp.zeta(exact(s), exact(q))
    b = 2.0**512
    for s, q in [(3.0, 1e155), (3.0, down(b)), (3.0, b), (3.0, up(b)), (2.0, 1e308), (3.0, 1.5e154), (4.0, 1e80), (3.0, (b, -(2.0**450)))]:
        row("zeta", "df64", [s, q], z, 1e-15, dps=(400, 500),
            check=lambda s, q: (lambda s, a: a ** (1 - s) / (s - 1) + a**-s / 2 + s * a ** (-s - 1) / 12)(exact(s), exact(q)))
    # Next to the trivial zeros, and at the switch |s - 2n| = 1/8.
    for s in [up(-2.0), down(-2.0), up(-4.0), down(-20.0), -2.0 + 1e-10, -1.875, down(-1.875), up(-1.875), -2.125, down(-30.0)]:
        both("zeta", [s, 1.0], z, 1e-14, dps=(90, 130),
             check=lambda s, q: 2 * (2 * mp.pi) ** (exact(s) - 1) * mp.sin(mp.pi * exact(s) / 2) * mp.gamma(1 - exact(s)) * mp.zeta(1 - exact(s)))
    # Large negative q. Far side of the switch at q = -1024: constant work.
    small = [(2.0, -1024.5), (3.0, -1024.5), (2.0, down(-1024.0)), (2.0, up(-1024.0)), (3.0, down(-1024.0)), (7.0, -1500.5), (3.0, -2000.25), (3.0, -2000.75), (4.0, -1500.75), (5.0, -1500.4999999)]
    for s, q in small:
        both("zeta", [s, q], zeta_shift, 1e-13, dps=(90, 130), check=zeta_negative)
    # Above the switch, at an odd s next to a half-integer q, the direct sum
    # cancels: its error is eps times sum |term| / |value| = 3.5e7. The paired
    # sum of #318 is far more accurate (gen_zeta_half_integers.py).
    both("zeta", [3.0, -1023.5], zeta_shift, 3.5e7 * EPS, toldd=3.5e7 * 2.0**-105, dps=(90, 130), check=zeta_negative)
    for q in [(-1024.0, -(2.0**-60)), (-1024.0, 2.0**-60)]:
        row("zeta", "df64", [3.0, q], zeta_shift, 1e-29, dps=(90, 130), check=zeta_negative)
    for s, q in [(2.0, -999999999999.5), (3.0, -999999999999.5), (3.0, -1000000.25), (2.0, -1e15 - 0.5)]:
        both("zeta", [s, q], zeta_negative, 1e-14, dps=(90, 130))


def gen_harmonic_rows():
    def powers(n, a):
        n, a = int(exact(n)), exact(a)
        return mp.fsum(mpf(i) ** -a for i in range(1, n + 1))

    def by_zeta(n, a):
        n, a = exact(n), exact(a)
        return mp.zeta(a) - mp.zeta(a, n + 1)

    def squares(n, a):
        n = int(exact(n))
        return mpf(n * (n + 1) * (2 * n + 1) // 6)

    for a in [-1023.99, -1023.9999, -1023.88, -1023.89, -1024.0]:
        both("gen_harmonic", [2.0, a], powers, 4 * EPS, 1e-27)
    for n in [128.0, 129.0, 1e6, 2.0**20]:
        row("gen_harmonic", "f64", [n, -2.0], squares, 2 * EPS)
    row("gen_harmonic", "f64", [1e5, 0.5], powers, 4 * EPS, dps=(40, 60), check=by_zeta)
    row("gen_harmonic", "f64", [2.0**20, 1.0], lambda n, a: mp.harmonic(exact(n)), 4 * EPS)


# ---- leftovers found in review


def zeta_far_large_s(s, q):
    """zeta(s, q) for large integer s and q <= -1024: the first terms of each
    side of the shift decide it (the rest are below 1e-100 relative)."""
    s, q = int(exact(s)), exact(q)
    r = q - mp.floor(q)
    v = 1 - r
    return mp.fsum((r + i) ** -s + (-1) ** s * (v + i) ** -s for i in range(6))


def gen_review_zeta():
    # Odd s at a half-integer: the two sides cancel exactly.
    for s, q in [(2001.0, -1024.5), (2001.0, -2000.5), (1000000001.0, -1024.5)]:
        both("zeta", [s, q], zeta_far_large_s, 1e-14, dps=(90, 130))
    # Next to it, with powers that overflow. The bound is 2 s eps, the error of
    # an s-th power.
    step = 2.0**-42
    for s in [1031.0, 2001.0]:
        for q in [-1024.5 - step, -1024.5 + step, -1024.4999999, -1024.5000001]:
            both("zeta", [s, q], zeta_far_large_s, 2 * s * EPS / 2, toldd=2 * s * 2.0**-105, dps=(90, 130))
    for q in [(-1024.5, -(2.0**-60)), (-1024.5, 2.0**-60)]:
        row("zeta", "df64", [1091.0, q], zeta_far_large_s, 2 * 1091 * 2.0**-105, dps=(90, 130))
    # Even s: all terms are positive.
    for s in [1020.0, 2000.0]:
        both("zeta", [s, -1024.5], zeta_far_large_s, 2 * s * EPS / 2, toldd=2 * s * 2.0**-105, dps=(90, 130))


def gen_review_digamma():
    psi = lambda a: mp.digamma(exact(a))
    gamma = lambda a: mp.gamma(exact(a))
    points = [-1.5936989600241002e-301, -4.09e-301, -8.84e-301, -1.67e-300, -3.73e-300]
    b = 2.0**-900
    points += [1.5936989600241002e-301, 3.73e-300, -down(b), -b, -up(b), down(b), b, up(b), -1e-280, -1e-290, 1e-290]
    points += [(-b, 2.0**-954), (-b, -(2.0**-954))]
    for x in points:
        row("digamma", "df64", [x], psi, 1e-29, dps=(400, 500))
        row("gamma", "df64", [x], gamma, 1e-29, dps=(400, 500))


def gen_review_beta():
    for n, k in [(-38.49896330867615, 129.0), (-12.74587668207807, 154.0), (-41.21740521990619, 125.0),
                 (-38.5, 120.0), (-60.25, 101.0), (-12.5, 160.0), (-3.75, 165.0)]:
        row("binom", "df64", [n, k], binom_gamma, 5e-29, dps=(100, 150), check=binom_exact)
    value = lambda a, b: mp.gammaprod([exact(a), exact(b)], [exact(a) + exact(b)])
    for a, b in [(-152.5, 130.0), (-155.5, 130.0), (-157.5, 130.0), (-159.5, 130.0), (-166.5, 130.0),
                 (130.0, -166.5), (-165.75, 155.0), (-165.25, -2.5), (-158.5, 1.25), (-169.5, 0.75)]:
        row("beta", "df64", [a, b], value, 5e-29, dps=(100, 150))


def gen_review_lbeta():
    b = 1e10
    for a, c in [(3.671645851096364e289, 2.5558346253026245e295), (1.3055e264, 1.3088e268), (4.077e271, 1.886e269),
                 (1e101, 3e105), (2e10, 3e14), (1e50, 1e50), (5e99, 2e105)]:
        row("lbeta", "f64", [a, c], lbeta_value, 8 * EPS, dps=(700, 1000))
    # The switch at both arguments above 1e10. Below it xsf's sum is kept; with
    # arguments of like size it is within the documented 1e-13.
    for a in [down(b), b, up(b)]:
        row("lbeta", "f64", [a, 2e10], lbeta_value, 1e-13, dps=(700, 1000))


def gen_review_ellipj():
    f, check = jac("dn")
    # dn for a large phase. The phase carries |u| eps, which dn sees times m.
    for u, m in [(14708237752.914776, 2.447907520537601e-07), (-14708237752.914776, 2.447907520537601e-07),
                 (3e9, 1e-4), (1e8, -1e-3), (123456.75, 1e-6)]:
        row("ellipj_dn", "f64", [u, m], f, 8 * EPS + abs(m * u) * EPS, dps=(90, 130), check=check)
    # The switch at a phase of 1000; below it the documented 100 eps.
    for u in [999.0, down(1000.0), 1000.0, up(1000.0), 1001.0]:
        row("ellipj_dn", "f64", [u, 2.5e-7], f, 100 * EPS, dps=(90, 130), check=check)


def gen_review_beta_cancel():
    """B(a, b) with a + b at or next to a pole of Gamma, where one of
    Gamma(a)/Gamma(a+b) and Gamma(b)/Gamma(a+b) leaves the range."""
    value = lambda a, b: mp.gammaprod([exact(a), exact(b)], [exact(a) + exact(b)])
    log_value = lambda a, b: mp.log(abs(value(a, b)))
    deltas = [5e-324, 1e-310, 1e-295, 1e-290, 1e-250, 1e-200, 1e-160, 1e-148, 1e-135, 1e-100, 1e-20]
    for h in [0.5, 20.5, 100.5, 150.5, 160.5, 165.5, 169.5]:
        for d in deltas:
            for delta in [d, -d]:
                # a + b = delta, in both orders.
                a, b = (-h, 0.0), (h, delta)
                row("beta", "df64", [a, b], value, 5e-29, dps=(400, 450))
                row("beta", "df64", [b, a], value, 5e-29, dps=(400, 450))
                # a + b = -3 + delta.
                c = (h - 3.0, delta) if h > 3.0 else (-h - 3.0, delta)
                a = (-h, 0.0) if h > 3.0 else (h, 0.0)
                row("beta", "df64", [a, c], value, 5e-29, dps=(400, 450))
            row("lbeta", "df64", [(-h, 0.0), (h, d)], log_value, 5e-29, dps=(400, 450))
    # binom = 1 / ((n + 1) B) with B next to the underflow range.
    for n, k in [((-2.0, 2.4452312203720935e-298), -168.21274754377248),
                 ((-2.0, -2.4452312203720935e-298), -168.21274754377248),
                 ((-2.0, 1e-295), -164.75), ((-5.0, 1e-292), -160.25)]:
        row("binom", "df64", [n, k], binom_gamma, 5e-29, dps=(400, 450))


def gen_review_poch_pole():
    """(a)_m with a, or a + m, at a tiny distance from a pole of Gamma."""
    value = lambda a, m: mp.gammaprod([exact(a) + exact(m)], [exact(a)])
    for n in [1.0, 20.0, 100.0, 163.0, 256.0]:
        for d in [5e-324, 1e-322, 1e-310, 1e-300, 1e-290]:
            for delta in [d, -d]:
                for m in [0.5, 20.5, 73.5, 99.5, -0.5]:
                    row("poch", "df64", [(-n, delta), m], value, 1e-29, dps=(400, 450))
                # a + m = -n + delta.
                row("poch", "df64", [-4.5, (4.5 - n, delta)], value, 1e-29, dps=(400, 450))
    for n, k in [((-90.5, -3.1170823773e-314), 73.5), ((-128.5, 2.5e-322), 128.5),
                 ((-78.5, 5.592191271584477e-304), 34.5)]:
        row("binom", "df64", [n, k], binom_gamma, 5e-29, dps=(400, 450))


def generate():
    for g in (gen_ellipj, gen_ellipkinc, gen_elliprc, gen_gamma, gen_digamma, gen_digammainv,
              gen_lbeta, gen_binom, gen_poch, gen_stirling2, gen_zeta, gen_harmonic_rows,
              gen_review_zeta, gen_review_digamma, gen_review_beta, gen_review_lbeta, gen_review_ellipj,
              gen_review_beta_cancel, gen_review_poch_pole):
        g()
        print(f"{g.__name__}: {len(rows)} rows", file=sys.stderr, flush=True)
    if problems:
        raise SystemExit("\n".join(problems))
    head = (
        f"# generated by scripts/gen_audit_28.py on {datetime.date.today().isoformat()}; mpmath {mpmath.__version__}; "
        f"python {platform.python_version()}\n"
        "# function,type,a0_hi,a0_lo,a1_hi,a1_lo,a2_hi,a2_lo,a3_hi,a3_lo,ref_hi,ref_lo,tol\n"
    )
    return head + "\n".join(rows) + "\n"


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
