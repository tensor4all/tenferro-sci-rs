# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "scipy==1.16.3"]
# ///
"""Non-central distribution references for #98: chndtr, nctdtr, ncfdtr (SciPy 1.16.3 names).

uv run scripts/gen_noncentral_reference.py [--check]

Each row holds the lower tail F, the upper tail 1 - F (both computed directly, never by
subtraction), the condition number kappa (rounding of the argument, of the shapes and, for
nctdtr, of nc), the SciPy value and the oracle used. Every value is computed at two working
precisions, which must agree, and lower + upper must be one.

Oracles (none is the algorithm of the Rust code at the same parameters):
* chndtr, ncfdtr: Poisson mixture of incomplete gamma / beta functions, every term, at high
  precision; checked by integrating the density (or the normal convolution) on a subset.
  Huge nc with 1 or 3 numerator degrees of freedom: the closed forms in Phi and phi.
* nctdtr, t > 0: F = Phi(-nc) + int_0^inf phi(w - nc) Q(df/2, df w^2/(2 t^2)) dw and
  1 - F = int phi(w - nc) P(...) dw; checked by Lenth's series on a subset. For df >= 1e5 the
  mixture over S = sqrt(V/df) instead, checked by the normal approximation.
* nctdtr at a tiny df: Phi(-nc) plus the integral of phi(w - nc) Q over w, with mpmath's own
  incomplete gamma function (E1 below 1e-28) and tanh-sinh quadrature.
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
import time

import mpmath as mp
import scipy
from scipy import special as sc

DATA = Path(__file__).resolve().parents[1] / "crates/tsci-specials/tests/data/noncentral.csv"
INF = float("inf")
BITS = (170, 260)


def eps():
    return mp.mpf(2) ** (-mp.mp.prec)


# Incomplete gamma and beta, written here so that huge shapes are reliable.


_GAUSS = {}


def quad(f, points, rel=None):
    """Composite 20-point Gauss-Legendre over the intervals between points, halving each until
    the halves reproduce it to rel (default 1e-24) of the whole integral."""
    key = mp.mp.prec
    if key not in _GAUSS:
        _GAUSS[key] = mp.gauss_quadrature(20, "legendre")
    nodes = list(zip(*_GAUSS[key]))
    rel = rel or mp.mpf("1e-24")

    def rule(lo, hi):
        mid, half = (lo + hi) / 2, (hi - lo) / 2
        return half * mp.fsum(w * f(mid + half * x) for x, w in nodes)

    points = [mp.mpf(p) for p in points]
    todo = [(lo, hi, rule(lo, hi), 0) for lo, hi in zip(points, points[1:])]
    scale = abs(mp.fsum(t[2] for t in todo))
    total = mp.mpf(0)
    while todo:
        lo, hi, whole, depth = todo.pop()
        mid = (lo + hi) / 2
        left, right = rule(lo, mid), rule(mid, hi)
        scale = max(scale, abs(total + left + right))
        if abs(left + right - whole) <= rel * scale + mp.mpf(10) ** -400:
            total += left + right
        else:
            assert depth < 90, ("quadrature does not converge", lo, hi)
            todo.append((lo, mid, left, depth + 1))
            todo.append((mid, hi, right, depth + 1))
    return total


def gamma_drop(a, y):
    """y^a e^-y / Gamma(a + 1)."""
    return mp.exp(a * mp.log(y) - y - mp.loggamma(a + 1))


def tiny_bits(*shapes):
    """Bits lost when a tail of the size of a tiny shape is formed as 1 - the other."""
    smallest = min(shapes)
    return int(-2 * mp.log(smallest, 2)) if 0 < smallest < mp.mpf("1e-20") else 0


def gamma_pq(a, y):
    """(P(a, y), Q(a, y)), the smaller one to relative accuracy."""
    if a == 0:
        return mp.mpf(1), mp.mpf(0)
    if y == 0:
        return mp.mpf(0), mp.mpf(1)
    if a > 10**7:
        return gamma_quad(a, y)
    if y > a + 10 * mp.sqrt(a) + 10:
        # Modified Lentz on DLMF 8.9.2.
        lead = mp.exp(a * mp.log(y) - y - mp.loggamma(a))
        tiny = mp.mpf("1e-10000")
        b = y + 1 - a
        c, d = 1 / tiny, 1 / b
        h = d
        n = 0
        while True:
            n += 1
            an = -n * (n - a)
            b += 2
            d = an * d + b
            d = 1 / (d if d != 0 else tiny)
            c = b + an / c
            c = c if c != 0 else tiny
            delta = d * c
            h *= delta
            if abs(delta - 1) < 8 * eps():
                break
        q = lead * h
        return 1 - q, q
    with mp.extraprec(200 + tiny_bits(a)):
        lead = gamma_drop(a, y)
        term, total, k = mp.mpf(1), mp.mpf(1), 0
        while True:
            k += 1
            term *= y / (a + k)
            total += term
            if y < a + k + 1 and term < total * eps() * (1 - y / (a + k + 1)):
                break
        p = lead * total
        q = 1 - p
    return +p, +q


def gamma_quad(a, y):
    """(P, Q) for huge a: the density integrated over the smaller side. Beyond 60 sqrt(a) from
    a it is below e^-1000."""
    with mp.extraprec(60):
        root = mp.sqrt(a)
        lg = mp.loggamma(a)
        dens = lambda t: mp.exp((a - 1) * mp.log(t) - t - lg)
        lower_side = y < a
        if lower_side:
            lo, hi = min(a - 60 * root, y - 60 * root), y
        else:
            lo, hi = y, max(a + 60 * root, y + 60 * root)
        points = {lo, hi} | {a + k * root for k in (-30, -16, -8, -4, -2, 0, 2, 4, 8, 16, 30)}
        points |= {hi - k * root for k in (1, 3, 8)} if lower_side else {
            lo + k * root for k in (1, 3, 8)}
        small = quad(dens, sorted(p for p in points if lo <= p <= hi))
        pair = (small, 1 - small) if lower_side else (1 - small, small)
    return +pair[0], +pair[1]


def beta_series(a, b, x):
    """I_x(a, b) by the positive series DLMF 8.17.8."""
    lead = mp.exp(
        a * mp.log(x) + b * mp.log1p(-x) - mp.log(a)
        + mp.loggamma(a + b) - mp.loggamma(a) - mp.loggamma(b)
    )
    term, total, n = mp.mpf(1), mp.mpf(1), 0
    while True:
        term *= (a + b + n) / (a + 1 + n) * x
        total += term
        n += 1
        r = max((a + b + n) / (a + 1 + n) * x, x)
        if r < 1 and term * r < eps() * total * (1 - r):
            return lead * total


def beta_pq(a, b, x, xc):
    """(I_x(a, b), 1 - I_x(a, b)) with xc = 1 - x."""
    if x == 0:
        return mp.mpf(0), mp.mpf(1)
    # At a huge shape and a tiny argument only the series in that argument converges quickly;
    # the extra bits keep the complement.
    huge_b = b > 10**6 and b * x < 3000
    huge_a = a > 10**6 and a * xc < 3000
    extra = 200 + tiny_bits(a, b) + int(3 * (b * x if huge_b else a * xc if huge_a else 0))
    with mp.extraprec(extra):
        if huge_b or (not huge_a and x <= (a + 1) / (a + b + 2)):
            p = beta_series(a, b, x)
            q = 1 - p
        else:
            q = beta_series(b, a, xc)
            p = 1 - q
    return +p, +q


def mixture(lam, a, pq, drop):
    """Sum of w_j G(a + j): (lower, upper, x f(x)).

    pq(A) is the pair at shape A; drop(A) = G(A) - G(A + 1) > 0. The lower tail is summed
    downwards from the top and the upper tail upwards from j = 0, so all additions are of
    positive numbers."""
    top = int(2 * lam + 60 * mp.sqrt(lam) + 80)
    while True:
        w = [mp.exp(-lam)]
        for j in range(1, top + 1):
            w.append(w[-1] * lam / j)
        d = [drop(a)]
        for j in range(1, top + 1):
            # Not a + j - 1: a tiny a would be lost against j.
            d.append(drop.step(d[-1], a + (j - 1)))
        low = pq(a + top)[0]
        lower = w[top] * low
        deriv = w[top] * d[top] * (a + top)
        last = lower
        for j in range(top - 1, -1, -1):
            low += d[j]
            lower += w[j] * low
            deriv += w[j] * d[j] * (a + j)
        up = pq(a)[1]
        upper = w[0] * up
        for j in range(1, top + 1):
            up += d[j - 1]
            upper += w[j] * up
        # The terms left out: at most 2 w_top in each tail.
        if 2 * w[top] < mp.mpf(10) ** -40 * min(lower, upper) or w[top] < mp.mpf(10) ** -400:
            return lower, upper, deriv
        assert last is not None
        top *= 2


class GammaDrop:
    def __init__(self, y):
        self.y = y

    def __call__(self, a):
        return gamma_drop(a, self.y)

    def step(self, previous, a):
        """drop(a + 1) from drop(a)."""
        return previous * self.y / (a + 1)


class BetaDrop:
    def __init__(self, b, x, xc):
        self.b, self.x, self.xc = b, x, xc

    def __call__(self, a):
        b = self.b
        return mp.exp(
            a * mp.log(self.x) + b * mp.log(self.xc) - mp.log(a)
            + mp.loggamma(a + b) - mp.loggamma(a) - mp.loggamma(b)
        )

    def step(self, previous, a):
        return previous * self.x * (a + self.b) / (a + 1)


def chndtr_sum(x, df, nc):
    x, df, nc = map(mp.mpf, (x, df, nc))
    y = x / 2
    if nc == 0:
        a = df / 2
        p, q = gamma_pq(a, y)
        return p, q, gamma_drop(a, y) * a
    return mixture(nc / 2, df / 2, lambda s: gamma_pq(s, y), GammaDrop(y))


def phi(z):
    return mp.npdf(z)


def chndtr_closed(x, df, nc):
    x, nc = mp.mpf(x), mp.mpf(nc)
    with mp.extraprec(200):
        s, m = mp.sqrt(x), mp.sqrt(nc)
        low = mp.ncdf(s - m) - mp.ncdf(-s - m)
        up = mp.ncdf(m - s) + mp.ncdf(-s - m)
        dens = (phi(s - m) + phi(s + m)) / (2 * s)
        if df == 3:
            low -= (phi(s - m) - phi(s + m)) / m
            up += (phi(s - m) - phi(s + m)) / m
            dens = (phi(s - m) - phi(s + m)) / (2 * m)
        else:
            assert df == 1
    return +low, +up, x * dens


def closed_density_check():
    """The density term of the closed forms against the derivative of their lower tail, which
    it does not use. No point has x = 1 or nc = 1, where a wrong power of either would hide."""
    with mp.workprec(BITS[0]):
        for df in (1, 3):
            for x, nc in ((0.25, 4), (7, 3), (30, 25)):
                x = mp.mpf(x)
                want = x * mp.diff(lambda t: chndtr_closed(t, df, nc)[0], x)
                got = chndtr_closed(x, df, nc)[2]
                assert abs(got / want - 1) < mp.mpf("1e-18"), ("closed density", x, df, nc, got, want)


def chndtr_check(x, df, nc, lower):
    """A second method, to 1e-18."""
    x, df, nc = map(mp.mpf, (x, df, nc))
    m = mp.sqrt(nc)
    s = mp.sqrt(x)
    if df > 1:
        # (Z + sqrt(nc))^2 + chi2(df - 1).
        lo, hi = max(-s - m, -40), min(s - m, 40)
        f = lambda z: phi(z) * gamma_pq((df - 1) / 2, (x - (z + m) ** 2) / 2)[0]
        other = quad(f, mp.linspace(lo, hi, 9), mp.mpf("1e-20"))
    else:
        nu = df / 2 - 1
        f = lambda u: (
            u * mp.exp(-(u * u + nc) / 2) * (u * u / nc) ** (nu / 2) * mp.besseli(nu, m * u)
        )
        # u = v^(1/df) removes the singularity at zero.
        g = lambda v: f(v ** (1 / df)) * v ** (1 / df - 1) / df
        other = quad(g, mp.linspace(0, s ** df, 9), mp.mpf("1e-20"))
    assert abs(other / lower - 1) < mp.mpf("1e-18"), ("chndtr check", x, df, nc, other, lower)


def ncf_args(dfn, dfd, nc, f):
    n, d, nc, f = map(mp.mpf, (dfn, dfd, nc, f))
    s = d + n * f
    return n / 2, d / 2, nc / 2, n * f / s, d / s


def ncfdtr_sum(dfn, dfd, nc, f):
    a, b, lam, x, xc = ncf_args(dfn, dfd, nc, f)
    if lam == 0:
        p, q = beta_pq(a, b, x, xc)
        return p, q, BetaDrop(b, x, xc)(a) * a
    return mixture(lam, a, lambda s: beta_pq(s, b, x, xc), BetaDrop(b, x, xc))


def ncfdtr_closed(dfn, dfd, nc, f):
    """dfn = 1 or 3, huge nc: average the chi-square closed form over the denominator."""
    b, f = mp.mpf(dfd) / 2, mp.mpf(f)
    centre = (dfn + mp.mpf(nc)) / (dfn * f)  # where V / dfd crosses
    sd = 1 / mp.sqrt(b)

    def part(i):
        def g(u):
            v = mp.exp(u)
            dens = mp.exp(b * mp.log(b * v) - b * v - mp.loggamma(b))
            return dens * chndtr_closed(dfn * f * v, dfn, nc)[i]

        points = [mp.log(centre) + k * sd / 2 for k in (-24, -12, -6, -3, 0, 3, 6, 12, 24)]
        points += [k * sd for k in (-24, -8, -3, 0, 3, 8, 24)]
        # The numerator's step in u = ln v has the width 2/sqrt(nc).
        points += [mp.log(centre) + k / mp.sqrt(nc) for k in (-80, -24, -8, -2, 2, 8, 24, 80)]
        if b < 10:
            # The density is below e^-110 beneath u = -110/b.
            points += [-110 / b, -60 / b, -20 / b, 6]
        return quad(g, sorted(set(points)))

    def density(u):
        v = mp.exp(u)
        dens = mp.exp(b * mp.log(b * v) - b * v - mp.loggamma(b))
        return dens * chndtr_closed(dfn * f * v, dfn, nc)[2]

    points = {mp.log(centre) + k * sd for k in (-24, -8, -3, 0, 3, 8, 24)} | {0}
    points |= {mp.log(centre) + k / mp.sqrt(nc) for k in (-80, -24, -8, -2, 2, 8, 24, 80)}
    points = sorted(points)
    return part(0), part(1), quad(density, points, mp.mpf("1e-8"))


def ncfdtr_degenerate(dfn, dfd, nc, f):
    """Huge nc where the numerator over dfn does not vary: F = Q(dfd/2, dfd top/(2 f))."""
    n, d, nc, f = map(mp.mpf, (dfn, dfd, nc, f))
    top = (n + nc) / n
    # Its relative variance against that of the denominator.
    assert 2 * (n + 2 * nc) / (n + nc) ** 2 < mp.mpf("1e-24") * 2 / d, "numerator varies"
    b = d / 2
    y = b * top / f
    low, up = gamma_pq(b, y)
    return up, low, gamma_drop(b, y) * b


def ncfdtr_check(dfn, dfd, nc, f, lower):
    n, d, nc, f = map(mp.mpf, (dfn, dfd, nc, f))
    a, b, lam = n / 2, d / 2, nc / 2

    def dens(t):
        return (
            mp.exp(-lam) * (n / d) ** a * t ** (a - 1) * (1 + n * t / d) ** (-a - b)
            / mp.beta(a, b) * mp.hyp1f1(a + b, a, lam * n * t / (d + n * t))
        )

    g = lambda v: dens(v ** (1 / a)) * v ** (1 / a - 1) / a
    other = quad(g, mp.linspace(0, f ** a, 9), mp.mpf("1e-20"))
    assert abs(other / lower - 1) < mp.mpf("1e-18"), ("ncfdtr check", dfn, dfd, nc, f, other, lower)


# Non-central t.


def nct_points(a, t, nc, i):
    """Interval ends for int phi(w - nc) G(a w^2/t^2) dw, G = P (i = 0) or Q (i = 1): the
    features of both factors and of their product, found by a coarse search."""
    lo, hi = max(mp.mpf(0), nc - 45), max(nc, 0) + 45
    pts = {lo, hi} | {nc + k for k in (-24, -12, -6, -3, 0, 3, 6, 12, 24)}
    for k in (-40, -20, -10, -5, -2, 0, 2, 5, 10, 20, 40):
        x = a + k * mp.sqrt(max(a, 1))
        if x > 0:
            pts.add(t * mp.sqrt(x / a))
    pts |= {t / 1000, t / 30, t / 4, mp.mpf("1e-16"), mp.mpf("1e-8"), mp.mpf("1e-4"),
            mp.mpf("0.01"), mp.mpf("0.1"), mp.mpf(1)}
    with mp.workprec(60):

        def log_g(w):
            g = gamma_pq(a, a * (w / t) ** 2)[i]
            return -((w - nc) ** 2) / 2 + mp.log(g) if g > 0 else -mp.inf

        grid = sorted({p for p in pts if lo < p < hi} | set(mp.linspace(lo, hi, 62)[1:-1]))
        values = [log_g(w) for w in grid]
        k = max(range(len(grid)), key=values.__getitem__)
        left, right = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
        for _ in range(40):
            m1, m2 = left + (right - left) / 3, right - (right - left) / 3
            if log_g(m1) < log_g(m2):
                left = m1
            else:
                right = m2
        peak = (left + right) / 2
        step = max(peak, mp.mpf("1e-30")) / 1000
        curve = (2 * log_g(peak) - log_g(peak - step) - log_g(peak + step)) / step**2
        width = 1 / mp.sqrt(curve) if curve > 0 else mp.mpf(1)
    pts |= {peak + k * width for k in (-12, -6, -3, -1, 0, 1, 3, 6, 12)}
    return sorted(p for p in pts if lo <= p <= hi)


def nct_quad(df, nc, t):
    """(lower, upper) for t > 0."""
    a = df / 2

    def integral(i):
        return quad(lambda w: phi(w - nc) * gamma_pq(a, a * (w / t) ** 2)[i],
                    nct_points(a, t, nc, i))

    # P(S > w/t) = Q weights the lower tail.
    return mp.ncdf(-nc) + integral(1), integral(0)


def s_points(df, nc, t):
    a = df / 2
    pts = set()
    for k in (-40, -20, -10, -5, -2, 0, 2, 5, 10, 20, 40):
        x = a + k * mp.sqrt(max(a, 1))
        if x > 0:
            pts.add(mp.sqrt(x / a))
        if t != 0 and (nc + k) / t > 0:
            pts.add((nc + k) / t)
    lo, hi = max(mp.mpf(0), 1 - 45 / mp.sqrt(df)), 1 + 45 / mp.sqrt(df)
    return [lo] + sorted(p for p in pts if lo < p < hi) + [hi]


def nct_mix(df, nc, t):
    """(lower, upper) over S = sqrt(V/df), for large df."""
    a = df / 2
    logc = mp.log(2) + a * mp.log(a) - mp.loggamma(a)

    def dens(s):
        return mp.exp(logc + (df - 1) * mp.log(s) - a * s * s)

    pts = s_points(df, nc, t)
    out = []
    for sign in (1, -1):
        out.append(quad(lambda s: dens(s) * mp.ncdf(sign * (t * s - nc)), pts))
    return out


def nct_tiny(df, nc, t):
    """(lower, upper, |t dF/dt| + |nc dF/dnc| bound) at a small df, where the mass of S is near
    zero: F = Phi(-nc) + int_0^inf phi(w - nc) Q(df/2, df w^2/(2 t^2)) dw for t > 0, with
    mpmath's own incomplete gamma function and tanh-sinh quadrature."""
    if t < 0:
        lower, upper, deriv = nct_tiny(df, -nc, -t)
        return upper, lower, deriv
    a = df / 2
    g = mp.gamma(a)
    # Q(a, y) = a E1(y) (1 + O(a ln y)) at a small a, and E1 is much faster.
    small = a < mp.mpf("1e-28")

    def integrand(w):
        # Over a: mp.quad stops at an absolute error.
        y = a * (w / t) ** 2
        return phi(w - nc) * (mp.e1(y) if small else mp.gammainc(a, y) / g / a)

    end = max(nc, 0) + 45
    points = {mp.mpf(0), mp.mpf("1e-6"), mp.mpf(1), end} | {nc + k for k in (-12, -5, 0, 5, 12)}
    total = mp.quad(integrand, sorted(p for p in points if 0 <= p <= end), maxdegree=8)
    lower = mp.ncdf(-nc) + a * total
    return lower, 1 - lower, df * mp.ncdf(nc) + abs(nc) * phi(nc)


def nct_pair(df, nc, t):
    if t == 0:
        return mp.ncdf(-nc), mp.ncdf(nc)
    if df >= 1e5:
        return nct_mix(df, nc, t)
    if t > 0:
        return nct_quad(df, nc, t)
    lower, upper = nct_quad(df, -nc, -t)
    return upper, lower


def nct_kappa(df, nc, t):
    """|t dF/dt| + |nc dF/dnc| = E[(|t| S + |nc|) phi(t S - nc)], to a few digits."""
    with mp.workprec(60):
        a = df / 2
        logc = mp.log(2) + a * mp.log(a) - mp.loggamma(a)

        def f(u):
            s = mp.exp(u)
            return mp.exp(logc + df * u - a * s * s) * (abs(t) * s + abs(nc)) * phi(t * s - nc)

        width = 1 / mp.sqrt(df)
        pts = {k * width for k in (-40, -12, -4, -1, 0, 1, 4, 12)}
        if t != 0:
            for k in (-30, -8, -2, 0, 2, 8, 30):
                if (nc + k) / t > 0:
                    pts.add(mp.log((nc + k) / t))
            pts |= {-mp.log(abs(t)) - k for k in (0, 4, 12, 40)}
        if df < 1:
            pts |= {-mp.mpf(k) / df for k in (1, 10, 100)}
        pts |= {min(pts) - 100, min(mp.log(60 * width + 3), mp.mpf(8))}
        top = max(pts)
        return quad(f, sorted(p for p in pts if p <= top), mp.mpf("1e-5"))


def nct_lenth(df, nc, t):
    """Lenth (1989), lower tail for t > 0."""
    lam = nc * nc / 2
    x = t * t / (t * t + df)
    xc = df / (t * t + df)
    total = mp.ncdf(-nc)
    j = 0
    p = mp.exp(-lam)
    q = nc / mp.sqrt(2) * mp.exp(-lam) / mp.gamma(mp.mpf(3) / 2)
    while True:
        term = p * beta_pq(j + mp.mpf(1) / 2, df / 2, x, xc)[0]
        term += q * beta_pq(mp.mpf(j + 1), df / 2, x, xc)[0]
        total += term / 2
        j += 1
        p *= lam / j
        q *= lam / (j + mp.mpf(1) / 2)
        if j > 2 * lam + 20 and p + abs(q) < mp.mpf(10) ** -60:
            return total


def nct_check(df, nc, t, lower, upper):
    if df >= 1e5:
        s = 1 if t > 0 else -1
        z = (t * (1 - 1 / (4 * mp.mpf(df))) - nc) / mp.sqrt(1 + t * t / (2 * mp.mpf(df)))
        assert s and abs(mp.ncdf(z) / lower - 1) < 100 * (1 + abs(z)) ** 6 / mp.mpf(df) ** 2 * (
            1 + abs(t)
        ) ** 4, ("nct normal check", df, nc, t)
        return
    with mp.workprec(mp.mp.prec + 300):
        df, nc, t = map(mp.mpf, (df, nc, t))
        value = nct_lenth(df, nc, t) if t > 0 else 1 - nct_lenth(df, -nc, -t)
    assert abs(value / lower - 1) < mp.mpf("1e-18"), ("nct check", df, nc, t, value, lower)


# One row.


def compute(name, args, method):
    if name == "chndtr":
        x, df, nc = args
        if method == "closed":
            return chndtr_closed(x, df, nc)
        return chndtr_sum(x, df, nc)
    if name == "ncfdtr":
        if method == "closed":
            return ncfdtr_closed(*args)
        if method == "degenerate":
            return ncfdtr_degenerate(*args)
        return ncfdtr_sum(*args)
    df, nc, t = map(mp.mpf, args)
    if method == "tiny":
        return nct_tiny(df, nc, t)
    lower, upper = nct_pair(df, nc, t)
    return lower, upper, None


def reference(name, args, method, check):
    values = []
    for bits in BITS:
        with mp.workprec(bits):
            values.append(compute(name, args, method))
    lower, upper, deriv = values[1]
    tiny = mp.mpf(2) ** -1100
    for i, v in enumerate((lower, upper)):
        assert abs(values[0][i] - v) <= mp.mpf("1e-22") * v + tiny, (
            "precision", name, args, values[0][i], v)
    with mp.workprec(BITS[1]):
        slack = mp.mpf("1e-22")
        assert abs(lower + upper - 1) < slack, ("tails", name, args, lower, upper)
        if name == "nctdtr" and method != "tiny":
            df, nc, t = map(mp.mpf, args)
            deriv = nct_kappa(df, nc, t)
        small = min(lower, upper)
        kappa = deriv / small if small > tiny else mp.mpf(0)
        if check:
            if name == "chndtr":
                chndtr_check(*args, lower)
            elif name == "ncfdtr":
                ncfdtr_check(*args, lower)
            else:
                nct_check(*args, lower, upper)
    return lower, upper, kappa


def cases():
    """(name, args, method, check)."""
    out = []

    def add(name, rows, method="sum", check=False):
        out.extend((name, tuple(map(float, r)), method, check) for r in rows)

    # chndtr(x, df, nc)
    add("chndtr", [(3, 2, 1), (350, 300, 10), (20, 2, 107), (25, 20, 400), (0.01, 8, 40),
                   (7, 0.5, 3), (0.3, 1.5, 0.2), (60, 5, 30)], check=True)
    add("chndtr", [
        # nc = 0 and tiny nc
        (3, 2, 0), (1e-300, 1, 0), (5, 3, 1e-300), (5, 3, 1e-12), (1e-5, 0.1, 1e-3),
        # df below one, df = 0
        (1, 1e-10, 1), (1e-10, 1e-10, 100), (5, 0.001, 10), (2, 0, 3), (40, 0, 30),
        (1e-30, 1e-5, 5),
        # the stride switch near j* = 400
        (810, 2, 799), (810, 2, 801), (790, 2, 800), (830, 2, 800), (400, 1, 800),
        (1600, 3, 800), (100, 1, 800), (2000, 5, 900),
        # large nc and x, both tails
        (10000, 3, 10000), (9000, 3, 10000), (11000, 3, 10000), (5000, 2, 10000),
        (100300, 7.5, 1e5), (99000, 7.5, 1e5),
        # large df
        (1000, 1000, 5), (900, 1000, 0.5), (1001000, 1e6, 100), (999000, 1e6, 3),
        (10000200000.0, 1e10, 7), (9999600000.0, 1e10, 20), (20, 1000, 4), (5, 100, 1000),
        # huge x, huge tails, subnormal results
        (1500, 2, 1), (1490, 2, 3), (1e-200, 3, 2), (1e-150, 4, 1), (1e-100, 6, 100),
        (1, 1, 1450), (2, 4, 1480), (1e-3, 200, 1), (100, 1, 2500), (1e4, 2, 4),
        (1e6, 5, 5), (1, 2, 1500),
    ])
    for df in (1, 3):
        for nc in (1e6, 1e10, 1e16, 1e24):
            m = math.sqrt(nc)
            for z in (-37, -5, 0, 1, 4):
                x = (m + z) ** 2
                if z == 0:
                    x = nc + df
                add("chndtr", [(x, df, nc)], method="closed")
    add("chndtr", [(1e6 + 1, 1, 1e6), (25, 3, 1e4), (1e4, 1, 25)], method="closed")

    # ncfdtr(dfn, dfd, nc, f)
    add("ncfdtr", [(2, 3, 1.5, 0.5), (5, 10, 4, 2), (1, 1, 1, 1), (4, 6, 20, 1),
                   (3, 8, 0.5, 0.1), (10, 2, 7, 9)], check=True)
    add("ncfdtr", [
        (2, 3, 0, 1.5), (2, 3, 1e-300, 1.5), (7, 9, 1e-10, 0.3),
        (100, 100, 0.01, 0.01), (1, 100, 100, 0.1), (100, 0.01, 0.1, 0.01),
        (0.1, 0.1, 1, 1), (100, 100, 0.1, 10), (1, 0.1, 100, 10),
        (1e-10, 5, 3, 2), (5, 1e-10, 3, 2), (1e-3, 1e-3, 1e-3, 1e3),
        # huge shapes
        (5, 1e10, 3, 1), (1e6, 1e6, 10, 1.001), (1e5, 7, 50, 2), (3, 1e16, 4, 2),
        # stride switch and large nc
        (4, 9, 799, 100), (4, 9, 801, 230), (4, 9, 1000, 60), (2, 500, 1000, 520),
        (6, 4, 1e4, 1e3), (6, 4, 1e4, 1e5), (3, 2000, 1e5, 33000),
        # tails, tiny and huge f
        (2, 30, 5, 1e-300), (8, 3, 5, 1e-80), (2, 3, 1, 1e300), (6, 7, 2, 1e200),
        (1, 50, 1400, 1e-3), (5, 5, 1000, 1), (4, 2000, 1, 900), (1, 1, 1, 1e-320),
        (1e-3, 2, 1, 1e-320), (2, 3, 1.5, 1e16),
    ])
    for dfn in (1, 3):
        for dfd, nc, z in ((2, 1e10, 0.5), (7, 1e16, 2.0), (40, 1e10, 1.0), (1, 1e24, 0.3),
                           (1000, 1e10, 1.05)):
            add("ncfdtr", [(dfn, dfd, nc, z * (nc + dfn) / dfn)], method="closed")

    # Huge nc on both sides of the switches at nc = 2^90 and dfd = 1e18.
    switch = 2.0**90
    for dfn, k in ((1, -30), (3, 0.5)):
        for nc in (math.nextafter(switch, 0), switch):
            for dfd in (math.nextafter(1e18, 0), 1e18):
                f = (nc + dfn) / dfn * (1 + k * math.sqrt(2 / dfd))
                add("ncfdtr", [(dfn, dfd, nc, f)], method="closed")
    for nc in (math.nextafter(switch, 0), switch):
        add("ncfdtr", [(1, 1e22, nc, nc * (1 - 3 * math.sqrt(2 / 1e22)))], method="closed")
    for dfn, dfd, nc, z in ((1, 7, switch, 2.0), (3, 7, 1e40, 0.7), (1, 1000, 1e100, 1.05)):
        add("ncfdtr", [(dfn, dfd, nc, z * (nc + dfn) / dfn)], method="closed")
    for df in (1, 3):
        for nc in (math.nextafter(switch, 0), switch):
            for z in (-30, 4):
                add("chndtr", [((math.sqrt(nc) + z) ** 2, df, nc)], method="closed")
    # (dfn + nc)/dfn or its square overflows.
    for dfn, dfd, nc, k in ((1e-150, 1e20, 1e50, -3), (1e-150, 1e20, 1e50, 2),
                            (1e-100, 1e19, 1e60, 0.5), (1e-200, 1e30, 1e70, -10)):
        f = nc / dfn * (1 + k * math.sqrt(2 / dfd))
        add("ncfdtr", [(dfn, dfd, nc, f)], method="degenerate")
    add("ncfdtr", [(1e-280, 2e-10, 1e30, 1e300), (1e-300, 1e-40, 1e40, 1e300),
                   (1e-300, 6e-40, 1e40, 1e300)], method="degenerate")

    # Tiny degrees of freedom, where the j = 0 term of a mixture stands apart from the rest.
    add("ncfdtr", [(1e-30, 1e-30, 200, 1), (1e-100, 1e-100, 500, 1), (1e-250, 1e-250, 1000, 100)])
    pairs = [(1e-300, 1e-300), (1e-100, 1e-100), (1e-30, 1e-30), (1e-10, 1e-10), (1e-3, 1e-3),
             (1e-30, 1.0), (1.0, 1e-30), (0.1, 0.5), (0.5, 0.1), (1e-300, 0.5), (0.5, 1e-300),
             (1e-20, 1e-5)]
    spots = (1e-6, 0.5, 1 - 1e-6)
    for i, (dfn, dfd) in enumerate(pairs):
        for j, nc in enumerate((1e-3, 10.0, 200.0, 1400.0, 1600.0)):
            z = spots[(i + j) % 3]
            f = float(f"{z / (1 - z) * dfd / dfn:.6g}")
            if f < 1e307:
                add("ncfdtr", [(dfn, dfd, nc, f)])
    for i, df in enumerate((1e-300, 1e-100, 1e-30, 1e-10, 1e-3, 0.5)):
        for j, nc in enumerate((1e-3, 200.0, 1600.0)):
            x = (1e-6, float(f"{df + nc:.6g}"), 30.0)[(i + j) % 3]
            add("chndtr", [(x, df, nc)])
    add("nctdtr", [(1e-3, 5, 40), (1e-5, 1, -20)])
    add("nctdtr", [(1e-10, -1, 0.5), (1e-10, 3, 1e8), (1e-30, 2, 3), (1e-30, -3, -2),
                   (1e-200, 1, 1), (1e-200, 40, 1), (1e-300, 38, 5), (1e-300, -38, -5),
                   (3e-308, 2, 7)], method="tiny")

    # A subnormal degree of freedom, and both sides of 2^-1021. At fixed dfd/f the value is
    # proportional to a tiny dfd; at fixed f it is not.
    floor = 2.0**-1021
    add("ncfdtr", [(1, 1e-308, 1, 1), (3, 2e-309, 10, 1e10), (0.5, 1e-310, 100, 1e-5)])
    dfds = (2e-320, 1e-310, 2e-309, 1e-308, math.nextafter(floor, 0), floor, 1e-307)
    fs = (1e-300, 1e-5, 1.0, 1e10, 1e300, 1.7e308)
    for i, dfd in enumerate(dfds):
        for j, f in enumerate(fs):
            dfn = (0.5, 1.0, 3.0, 1e-280, 1e5)[(i + 2 * j) % 5]
            nc = (1.0, 10.0, 100.0)[(i + j) % 3]
            add("ncfdtr", [(dfn, dfd, nc, f)])
    # A subnormal dfn, also where dfn f / 2^-1021 is below the smallest normal number.
    add("ncfdtr", [(1e-310, 1, 5, 1), (5e-324, 3, 200, 1e300), (1e-310, 1, 10, 1e-320),
                   (3e-309, 1e-200, 20, 1e100), (1e-310, 1e16, 10, 1e308),
                   (2e-320, 0.5, 1, 1.7e308)])
    # Both tiny, where the terms j >= 1 matter (exp(-nc/2) underflows) or nearly do.
    add("ncfdtr", [(1e-310, 1e-300, 1600, 1), (1e-300, 1e-310, 1600, 1e10),
                   (2e-309, 3e-309, 200, 1), (1e-310, 1e-292, 1500, 1e200),
                   (1e-292, 2e-320, 1400, 1e300), (3e-320, 1e-308, 1450, 1e-10)])
    # A subnormal degree of freedom at a huge nc.
    add("ncfdtr", [(1e-310, 1e-40, 1e30, 1e300), (5e-324, 4e-43, 2.0**90, 1e308),
                   (1, 1e-310, 1e30, 1e30), (3, 2e-309, 1e28, 1e10), (1, 2e-320, 1e40, 3e39),
                   (2e-310, 1e-310, 1e300, 1e300)], method="degenerate")

    # nctdtr(df, nc, t)
    add("nctdtr", [(3, 5, -2), (5, 1, 2), (10, -2, 1), (2, 3, 4), (7, -4, -6), (0.7, 2, 3),
                   (30, 6, 5), (4, 0.5, 0.01)], check=True)
    add("nctdtr", [
        (1000, 10, 1), (10, 20, 0.15), (3000, 3, 0.1), (1e-5, -6, 2),
        (0.98, 38, 1.5), (9.8, 38, 15), (0.98, -3.8, 15), (980, 38, 1.5), (980, 3.8, 0.0015),
        (98, 38, 0.0015), (98, 38, 15), (980, 38, 15), (3, 40, -1), (5, -40, 1), (2, 37, -0.5),
        (5, 3, 0), (5, 3, 1e-300), (5, 3, -1e-300), (5, 1e-300, 2), (1, 2, 1e8), (1, -2, -1e8),
        (0.01, 1, 5), (1e-3, 2, 1e3), (1e-3, -1, -1e10), (0.5, 0, 1), (5, 1, 1e200),
        (0.5, 1, -1e100), (3, 10, 10), (20, 30, 25), (1.5, 8, 50),
        (50, 100, 105), (10, 1000, 900), (1000, 10000, 10100), (100, -200, -190),
        (1, 40, 1e-3), (200, -5, -20), (8, 0, -30),
    ])
    add("nctdtr", [(df, nc, t) for df in (1e6, 1e10, 1e16)
                   for nc, t in ((1, 1), (5, -3), (-3, -10), (20, 22), (30, 0.5))])

    # ncf with tail shape; fixed-seed sweep
    rng = random.Random(98)

    def logu(lo, hi):
        return float(f"{10 ** rng.uniform(math.log10(lo), math.log10(hi)):.6g}")

    for _ in range(60):
        df, nc = logu(0.01, 1e3), logu(1e-3, 3e3)
        x = max(df + nc + rng.uniform(-6, 6) * math.sqrt(2 * (df + 2 * nc)), logu(1e-4, 1))
        add("chndtr", [(float(f"{x:.6g}"), df, nc)])
    for _ in range(60):
        dfn, dfd, nc = logu(0.1, 300), logu(0.5, 1e4), logu(1e-2, 2e3)
        f = (dfn + nc) / dfn * logu(0.2, 5)
        add("ncfdtr", [(dfn, dfd, nc, float(f"{f:.6g}"))])
    for _ in range(60):
        df, nc = logu(0.2, 500), rng.choice((-1, 1)) * logu(0.01, 30)
        t = nc + rng.uniform(-6, 6) * math.sqrt(1 + nc * nc / (2 * df))
        add("nctdtr", [(df, float(f"{nc:.6g}"), float(f"{t:.6g}"))])
    return out


def scipy_value(name, args):
    with sc.errstate(all="ignore"):
        return float(getattr(sc, name)(*args))


def row(case):
    name, args, method, check = case
    started = time.monotonic()
    lower, upper, kappa = reference(name, args, method, check)
    print(f"{name} {args} {time.monotonic() - started:.1f}s", file=sys.stderr, flush=True)
    with mp.workprec(BITS[1]):
        values = [repr(a) for a in args] + [""] * (4 - len(args))
        values += [mp.nstr(lower, 20), mp.nstr(upper, 20), mp.nstr(kappa, 4)]
        values += [repr(scipy_value(name, args)), method]
    return ",".join([name] + values)


def render():
    closed_density_check()
    lines = [
        "# chndtr, ncfdtr, nctdtr references; written by scripts/gen_noncentral_reference.py",
        f"# mpmath {mp.__version__}, SciPy {scipy.__version__}, Python {platform.python_version()}, "
        f"{datetime.date.today().isoformat()}; working precisions {BITS[0]} and {BITS[1]} bits",
        "# name,p1,p2,p3,p4,lower,upper,kappa,scipy,oracle",
    ]
    with multiprocessing.Pool(min(4, os.cpu_count() or 1)) as pool:
        lines += pool.map(row, cases(), chunksize=1)
    return "\n".join(lines) + "\n"


def same_number(a, b, tol):
    if a == b:
        return True
    try:
        a, b = float(a), float(b)
    except ValueError:
        return False
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= tol * max(abs(a), abs(b))


def check_file(text):
    old = DATA.read_text().splitlines()
    new = text.splitlines()
    assert len(old) == len(new), f"row count {len(old)} != {len(new)}"
    for a, b in zip(old, new):
        if a.startswith("#"):
            continue
        u, v = a.split(","), b.split(",")
        # SciPy's last digits differ between hosts; the references do not.
        ok = u[:8] == v[:8] and u[9] == v[9] and same_number(u[8], v[8], 1e-9)
        assert ok, f"stale reference:\n{a}\n{b}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    text = render()
    if opts.check:
        check_file(text)
        print("noncentral references are up to date")
    else:
        DATA.write_text(text)


if __name__ == "__main__":
    main()
