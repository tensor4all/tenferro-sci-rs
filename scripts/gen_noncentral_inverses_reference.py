# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "scipy==1.16.3"]
# ///
"""References for the inverses of the non-central distributions (#98).

uv run scripts/gen_noncentral_inverses_reference.py [--check] [--only NAME]

Every name is SciPy 1.16.3's, with its argument order. A row holds the arguments, the exact
root `ref` of F(theta) = p for the binary64 arguments, the interval [lo, hi] that a result
must lie in, SciPy's value and the forward oracle.

The interval follows from the documented error of the forward function, fixed before the
inverses are written: with t = min(p, 1 - p), F the matching tail, eps = 2^-52 and x dF/dx the
derivative in the rounded argument (for nctdtr the sum over t and nc),

    E = t (c0 + eps c1 |ln t|) + 8 eps |x dF/dx| + 64 * 2^-1074,

(c0, c1) = (5e-13, 64) for chndtr, (8e-13, 128) for ncfdtr, (2e-13, 64) for nctdtr, and
[lo, hi] are the roots of F(theta) = p -+ E. Where E / |dF/dtheta| is below 1e-6 |theta| the
interval is linearised, else both ends are solved for. An end that does not exist is the end of
the parameter's range. The test adds 4 eps |theta| and 4 subnormal units.

Forward values: `sum` is the Poisson mixture of incomplete gamma or beta functions, `closed`
the normal closed forms (huge nc, 1 or 3 degrees of freedom), `nct` the integral over the
normal variable of an incomplete gamma function, `nct-s` the integral over S = sqrt(V/df)
confirmed at the root by Lenth's series or by `nct`, all from gen_noncentral_reference.py. The
crate's chndtr and ncfdtr also sum the Poisson mixture, so every `sum` root with moderate
parameters is certified by a second formula: quadrature of the density with the hypergeometric
functions 0F1 and 1F1. `nct` roots are certified on a subset by Lenth's series. The root is
found at 110 bits and its sign change is confirmed at 150 bits.

Where the distribution function is not monotone in a degrees-of-freedom argument, the
reference is the smallest root. For every row of nctdtridf, ncfdtridfd and ncfdtridfn a scan of
SciPy's distribution function looks below the root for another one (a row built from a solution
need not be built from the smallest), which is then solved for in mpmath. For the rows of
NONMONOTONE a second scan in mpmath confirms that there is no smaller root.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_noncentral_reference as G  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "crates/tsci-specials/tests/data/noncentral_inverses.csv"
BITS = (110, 150)
# The quadratures of gen_noncentral_reference.py stop at 1e-20 of the integral here (1e-24
# there): a root needs about ten forward values, and 1e-20 is far below the 1e-16 tolerance.
_QUAD = G.quad
G.quad = lambda f, points, rel=None: _QUAD(f, points, rel or mp.mpf("1e-20"))
CONSTANTS = {"chndtr": ("5e-13", 64), "ncfdtr": ("8e-13", 128), "nctdtr": ("2e-13", 64)}

# name: (forward function, argument names of the inverse, position of the unknown in the
# forward arguments, forward arguments from the inverse's arguments).
# chndtr(x, df, nc), nctdtr(df, nc, t), ncfdtr(dfn, dfd, nc, f).
INVERSES = {
    "chndtrix": ("chndtr", "p df nc", 0),
    "chndtridf": ("chndtr", "x p nc", 1),
    "chndtrinc": ("chndtr", "x df p", 2),
    "nctdtrit": ("nctdtr", "df nc p", 2),
    "nctdtridf": ("nctdtr", "p nc t", 0),
    "nctdtrinc": ("nctdtr", "df p t", 1),
    "ncfdtri": ("ncfdtr", "dfn dfd nc p", 3),
    "ncfdtridfd": ("ncfdtr", "dfn p nc f", 1),
    "ncfdtridfn": ("ncfdtr", "p dfd nc f", 0),
    "ncfdtrinc": ("ncfdtr", "dfn dfd p f", 2),
}


def forward_args(name, args, theta):
    """The forward arguments at theta, and p."""
    _, names, slot = INVERSES[name]
    rest = list(args)
    p = rest.pop(names.split().index("p"))
    rest.insert(slot, theta)
    return rest, p


def method_for(kind, args):
    if kind == "nctdtr":
        return "tiny" if args[0] < 1e-6 else "nct"
    nc = args[2]
    first = args[1] if kind == "chndtr" else args[0]
    return "closed" if nc >= 1e5 and first in (1, 3) else "sum"


def forward(kind, args, fast=False):
    """(lower, upper, x dF/dx). `fast` (nctdtr only) integrates over S = sqrt(V/df), many
    times cheaper than the integral over the normal variable; `row` certifies the root."""
    method = method_for(kind, args)
    if fast and method == "nct" and 2 <= args[0] < 1e5:
        lower, upper = G.nct_mix(*map(mp.mpf, args))
        deriv = 0
    else:
        lower, upper, deriv = G.compute(kind, tuple(map(mp.mpf, args)), method)
    if kind == "nctdtr" and method != "tiny":
        df, nc, t = map(mp.mpf, args)
        deriv = G.nct_kappa(df, nc, t)
    return lower, upper, deriv


class Problem:
    """F(theta) - p on the smaller tail, increasing in F."""

    def __init__(self, name, args):
        self.name, self.args = name, args
        self.kind = INVERSES[name][0]
        _, p = forward_args(name, args, 0)
        self.upper = p > 0.5
        self.t = 1 - mp.mpf(p) if self.upper else mp.mpf(p)
        self.cache = {}
        # Deep tails have their mass outside the range of the fast integral.
        self.fast = self.kind == "nctdtr" and self.t > 1e-8
        # The relative step of derivatives: small against the width of the distribution (which
        # is 1e-12 of its mean at nc = 1e24), large against the oracle's error.
        self.step = mp.mpf("1e-9") if self.kind == "nctdtr" else mp.mpf("1e-18")

    def value(self, theta):
        key = (mp.mp.prec, theta)
        if key not in self.cache:
            at = forward_args(self.name, self.args, theta)[0]
            self.cache[key] = forward(self.kind, at, self.fast)
        return self.cache[key]

    def residual(self, theta):
        lower, upper, _ = self.value(theta)
        return self.t - upper if self.upper else lower - self.t


# Roots.


def signed(theta):
    """True where theta may have either sign."""
    return theta in ("nctdtrit", "nctdtrinc")


def solve(problem, guess, target, tol):
    """The theta with F(theta) = p + target near guess, or the end of the range if there is none.

    A bracket is grown from the guess in the direction the local slope gives, then refined by
    the Anderson-Bjorck rule."""
    either = signed(problem.name)
    # The value wanted for the smaller tail, compared in logarithms so that the deep tails are
    # as well conditioned as the middle.
    goal = problem.t - target if problem.upper else problem.t + target

    def g(theta):
        lower, upper, _ = problem.value(theta)
        tail = upper if problem.upper else lower
        if goal <= 0:
            value = mp.mpf(10) ** 9
        elif tail <= 0:
            value = -mp.mpf(10) ** 9
        else:
            value = mp.log(tail / goal)
        return -value if problem.upper else value

    a = mp.mpf(guess)
    fa = g(a)
    if fa == 0:
        return a
    h = max(abs(a), mp.mpf("1e-20") if either else mp.mpf("1e-330")) * problem.step
    slope = g(a + h) - fa
    for _ in range(12):
        if slope != 0:
            break
        h *= 1000
        slope = g(a + h) - fa
    assert slope != 0, ("flat", problem.name, problem.args, a)
    direction = 1 if (slope > 0) == (fa < 0) else -1
    step = max(h, tol * max(abs(a), mp.mpf("1e-320")))
    for _ in range(400):
        b = a + direction * step
        if not either and b <= 0:
            b = a / 8
            if b < mp.mpf(2) ** -1100:
                return mp.mpf(0)
        if abs(b) > mp.mpf("1e305"):
            return mp.inf
        fb = g(b)
        if fb == 0:
            return b
        if (fb < 0) != (fa < 0):
            break
        a, fa = b, fb
        step *= 8
    else:
        raise AssertionError(("no bracket", problem.name, problem.args, guess))
    for i in range(400):
        width = abs(b - a)
        if width <= tol * max(abs(a), abs(b)) or width <= mp.mpf("1e-340"):
            break
        geometric = a > 0 and b > 0 and (a > 4 * b or b > 4 * a)
        c = mp.sqrt(a * b) if geometric else b - fb * (b - a) / (fb - fa)
        if not min(a, b) < c < max(a, b):
            c = (a + b) / 2
        fc = g(c)
        if fc == 0:
            return c
        if (fc < 0) != (fb < 0):
            a, fa = b, fb
        else:
            m = 1 - fc / fb
            fa *= m if m > 0 else mp.mpf("0.5")
        b, fb = c, fc
    return (a + b) / 2


# Certificates by a second formula.


def density_chndtr(x, df, nc, upper):
    x, df, nc = map(mp.mpf, (x, df, nc))
    a, y, lam = df / 2, x / 2, nc / 2
    central = G.gamma_pq(a, y)[1 if upper else 0] * mp.exp(-lam)

    def rest(u):
        # s = u^2; 0F1(; a; z) - 1 = z/a 1F2(1; 2, a + 1; z).
        s = u * u
        if s == 0:
            return mp.mpf(0)
        z = nc * s / 4
        with mp.extraprec(40):
            more = z / a * mp.hyp1f2(1, 2, a + 1, z)
        return 2 / u * mp.exp(-s / 2 - lam + a * mp.log(s / 2) - mp.loggamma(a)) * more

    sd = mp.sqrt(2 * (df + 2 * nc))
    top = (mp.sqrt(max(x, df + nc)) + 14) ** 2
    lo, hi = (x, top) if upper else (mp.mpf(0), x)
    points = {lo, hi} | {df + nc + k * sd for k in (-8, -4, -2, 0, 2, 4, 8, 16)}
    points = [mp.sqrt(s) for s in sorted(points) if lo <= s <= hi]
    return central + G.quad(rest, points, mp.mpf("1e-20"))


def density_ncfdtr(dfn, dfd, nc, f, upper):
    a, b, lam, z, zc = G.ncf_args(dfn, dfd, nc, f)
    central = G.beta_pq(a, b, z, zc)[1 if upper else 0] * mp.exp(-lam)
    norm = mp.loggamma(a + b) - mp.loggamma(a) - mp.loggamma(b) - lam

    def rest(s, sc_):
        if s == 0 or lam == 0:
            return mp.mpf(0)
        w = lam * s
        with mp.extraprec(40):
            # 1F1(a + b; a; w) - 1.
            more = (a + b) / a * w * mp.hyp2f2(a + b + 1, 1, a + 1, 2, w)
        return mp.exp(norm + (a - 1) * mp.log(s) + (b - 1) * mp.log(sc_)) * more

    mean = (a + lam) / (a + lam + b)
    sd = mp.sqrt(mean * (1 - mean) / (a + b + lam + 1))
    marks = [mean + k * sd for k in (-8, -4, -2, 0, 2, 4, 8)]
    if not upper:
        points = sorted({mp.mpf(0), z} | {m for m in marks if 0 < m < z})
        # s = u^2 smooths the end at zero.
        g = lambda u: 2 * u * rest(u * u, 1 - u * u)
        return central + G.quad(g, [mp.sqrt(s) for s in points], mp.mpf("1e-20"))
    # v = (1 - s)^b removes the singularity at one.
    k = min(b, 1)
    points = sorted({mp.mpf(0), zc**k} | {(1 - m) ** k for m in marks if z < m < 1})

    def g(v):
        if v == 0:
            return mp.mpf(0)
        u = v ** (1 / k)
        return rest(1 - u, u) * u ** (1 - k) / k

    return central + G.quad(g, points, mp.mpf("1e-20"))


def certify(problem, args):
    """Compare the tail at the root with a second formula."""
    kind = problem.kind
    with mp.workprec(120):
        lower, upper, _ = problem.value_at(args)
        mine = upper if problem.upper else lower
        if kind == "chndtr":
            other = density_chndtr(*args, problem.upper)
        elif kind == "ncfdtr":
            other = density_ncfdtr(*args, problem.upper)
        else:
            df, nc, t = map(mp.mpf, args)
            with mp.workprec(420):
                value = G.nct_lenth(df, nc, t) if t > 0 else 1 - G.nct_lenth(df, -nc, -t)
                other = 1 - value if problem.upper else value
        assert abs(other / mine - 1) < mp.mpf("1e-15"), (
            "certificate", problem.name, args, mp.nstr(mine, 25), mp.nstr(other, 25))


def can_certify(kind, args):
    args = [float(a) for a in args]
    if kind == "chndtr":
        x, df, nc = args
        return 1e-8 <= df <= 1e3 and nc <= 1e3 and 1e-30 < x < 3e3
    if kind == "ncfdtr":
        dfn, dfd, nc, f = args
        return 1e-6 <= min(dfn, dfd) and max(dfn, dfd) <= 300 and nc <= 500 and 1e-8 < f < 1e8
    df, nc, t = args
    return 0.5 <= df <= 100 and abs(nc) <= 8 and 0.05 <= abs(t) <= 20


# The degrees of freedom of t and F.
SMALLEST = ("nctdtridf", "ncfdtridfd", "ncfdtridfn")


def smaller_root(name, args, ref):
    """The first interval of a grid (factor 2^(1/8), from 2^-30) below ref in which SciPy's
    distribution function crosses p, or None. Differences from p below 1e-10 of the smaller
    tail are ignored: near a limit they are rounding."""
    kind = INVERSES[name][0]
    function = getattr(sc, kind)
    _, p = forward_args(name, args, 0)
    previous = None
    steps = int(8 * (math.log2(float(ref)) + 30))
    for k in range(steps, 0, -1):
        theta = float(ref) * 2 ** (-k / 8)
        with sc.errstate(all="ignore"):
            d = float(function(*forward_args(name, args, theta)[0])) - p
        if not abs(d) > 1e-10 * min(p, 1 - p):
            continue
        if previous is not None and (d < 0) != (previous[1] < 0):
            return previous[0], theta
        previous = (theta, d)
    return None


# One row.


# SciPy 1.16.3 does not return from these calls (more than 60 s): not evaluated.
SCIPY_HANGS = {("nctdtrinc", (1.0, 0.6826894921370859, -1e8))}


def scipy_value(name, args):
    if (name, args) in SCIPY_HANGS:
        return "hang"
    with sc.errstate(all="ignore"):
        return repr(float(getattr(sc, name)(*args)))


def row(case):
    name, args, guess, check = case
    started = time.monotonic()
    either = signed(name)
    with mp.workprec(BITS[0]):
        problem = Problem(name, args)
        kind, t = problem.kind, problem.t
        ref = solve(problem, guess, 0, mp.mpf("1e-19"))
        assert mp.isfinite(ref) and (either or ref > 0), ("no root", name, args, ref)
        below = smaller_root(name, args, ref) if name in SMALLEST else None
        if below is not None:
            ref = solve(problem, mp.sqrt(mp.mpf(below[0]) * below[1]), 0, mp.mpf("1e-19"))
            assert below[0] <= ref <= below[1], ("smaller root", name, args, below, ref)
            print(f"smaller root {name} {args}: {mp.nstr(ref, 8)}", file=sys.stderr)
        h = max(abs(ref), mp.mpf("1e-320")) * problem.step
        if either and ref == 0:
            h = mp.mpf("1e-20")
        _, _, xdx = problem.value(ref)
        slope = (problem.residual(ref + h) - problem.residual(ref)) / h
        eps = mp.mpf(2) ** -52
        c0, c1 = CONSTANTS[kind]
        bound = (t * (mp.mpf(c0) + eps * c1 * abs(mp.log(t))) + 8 * eps * abs(xdx)
                 + 64 * mp.mpf(2) ** -1074)
        width = bound / abs(slope)
        if width <= mp.mpf("1e-6") * abs(ref):
            lo, hi = ref - width, ref + width
        else:
            ends = [solve(problem, ref, s * bound, mp.mpf("1e-4")) for s in (-1, 1)]
            lo, hi = min(ends), max(ends)
        if check == "smallest":
            # No sign change below the root.
            signs = {mp.sign(problem.residual(ref * mp.mpf(10) ** (-k / mp.mpf(8))))
                     for k in range(1, 49)}
            assert len(signs) == 1, ("not the smallest root", name, args, ref)
    with mp.workprec(BITS[1]):
        # The second precision: the residual changes sign around the root.
        d = max(max(abs(ref), mp.mpf("1e-320")) * mp.mpf("1e-17"), (hi - lo) / 100)
        if not either:
            d = min(d, ref / 2)
        low, high = problem.residual(ref - d), problem.residual(ref + d)
        assert low * high <= 0, ("precision", name, args, ref, low, high)
    if check is True:
        at = forward_args(name, args, ref)[0]
        assert can_certify(kind, at), ("not certifiable", name, args, at)
    at = forward_args(name, args, ref)[0]
    if can_certify(kind, at) and (kind != "nctdtr" or check is True):
        problem.value_at = lambda a: forward(kind, a)
        certify(problem, at)
    method = method_for(kind, at)
    if problem.fast and method == "nct" and 2 <= at[0] < 1e5:
        method = "nct-s"
        with mp.workprec(BITS[0]):
            # A different formula at the root: Lenth's series, or where it converges slowly
            # the integral over the normal variable.
            df, nc, t = map(mp.mpf, at)
            if abs(nc) <= 10 and t * t < 99 * df:
                with mp.workprec(420):
                    low = G.nct_lenth(df, nc, t) if t > 0 else 1 - G.nct_lenth(df, -nc, -t)
                    lower, upper = +low, 1 - low
            else:
                lower, upper, _ = forward(kind, at)
            tail = upper if problem.upper else lower
            assert abs(tail - problem.t) <= bound, ("certificate", name, args, tail, problem.t)
    with mp.workprec(BITS[1]):
        values = [repr(a) for a in args] + [""] * (4 - len(args))
        values += [mp.nstr(ref, 20), mp.nstr(lo, 20), mp.nstr(hi, 20)]
        values += [scipy_value(name, args), method]
    print(f"{name} {args} {time.monotonic() - started:.1f}s", file=sys.stderr, flush=True)
    return ",".join([name] + values)


# Cases.


def at(name, rest, theta, check=False):
    """A case built from a solution: p = F(theta), rounded."""
    _, names, _ = INVERSES[name]
    args = [float(a) for a in rest]
    with mp.workprec(BITS[0]):
        full = list(args)
        full.insert(INVERSES[name][2], float(theta))
        p = float(forward(INVERSES[name][0], full)[0])
    assert 0 < p < 1, ("p rounds to an end", name, rest, theta, p)
    args.insert(names.split().index("p"), p)
    return (name, tuple(args), float(theta), check)


def given(name, args, guess, check=False):
    """A case with p given."""
    return (name, tuple(map(float, args)), float(guess), check)


def constructed():
    """(name, the other arguments in SciPy order without p, theta)."""
    out = []

    def add(name, *rows):
        out.extend((name, r[:-1], r[-1]) for r in rows)

    # chndtrix(p, df, nc) -> x
    add("chndtrix",
        (2, 1, 3), (300, 10, 350), (0.5, 3, 7), (1.5, 0.2, 0.3),
        # nc = 0 and tiny, tiny and subnormal df
        (3, 0, 2), (3, 1e-300, 2), (1e-300, 3, 2), (1e-310, 10, 5), (1e-10, 100, 1e-10),
        (0.001, 10, 5),
        # large
        (3, 1e4, 9000), (1e6, 100, 1001000), (1e10, 7, 10000200000.0), (1, 1e6, 999000),
        (1, 1e16, 1.0000000200000000e16), (3, 1e24, 1e24),
        # deep lower tail (p down to subnormal) and p next to one
        (2, 4, 1e-150), (200, 1, 1e-1), (2, 1, 70), (6, 100, 1e-90), (2, 1, 1e-305),
        (2, 4, 4e-310))
    # chndtridf(x, p, nc) -> df
    add("chndtridf",
        (3, 1, 2), (350, 10, 300), (7, 3, 0.5), (60, 30, 5), (2, 0, 3), (3, 1e-300, 2),
        (10000, 10000, 3), (1e-3, 1, 1e-3), (100, 1, 200), (1e6, 100, 1e6), (5, 10, 1e-10),
        (1e-100, 6, 1e-3), (60, 2, 20), (1, 1450, 0.5), (50, 1, 1e-6), (1e10, 7, 1e10))
    # chndtrinc(x, df, p) -> nc
    add("chndtrinc",
        (3, 2, 1), (350, 300, 10), (20, 2, 107), (7, 0.5, 3), (5, 3, 1e-3), (5, 3, 1e-10),
        (1, 1e-10, 1), (5, 1e-300, 10), (10000, 3, 10000), (100, 1, 800), (100, 200, 1),
        (1, 1, 1450), (60, 2, 1), (1e6 + 1, 1, 1e6), (1e16, 3, 1e16), (1e-200, 3, 2))
    # nctdtrit(df, nc, p) -> t
    add("nctdtrit",
        (3, 5, 2), (5, 1, -0.5), (10, -2, -3), (2, 3, 4), (0.7, 2, 3), (30, 6, 5),
        (1e6, 1, 1.5), (1e10, 5, 3), (10, 1000, 900), (100, 200, 205), (0.5, 0, 1),
        (5, 1e-300, 2), (5, 3, 0.25), (0.01, 1, 5), (1e-3, -1, -1e10), (5, 3, 1e-6),
        (3, 2, -5), (50, 3, -4), (4, 1, 500), (100, -5, -20), (8, 0, -30))
    # nctdtrinc(df, p, t) -> nc
    add("nctdtrinc",
        (3, 0.5, 1.5), (3, 1.5, 1.5), (10, -2, 1), (0.98, 3.8, 15), (1e-3, 2, 1e3),
        (1e6, 5, 3), (10, 1000, 900), (5, 2, 0), (5, 1e-6, 2), (1, -1e8, -1e8), (30, 10, -2),
        (2, 30, 50), (1e-10, -1, 0.5), (1e-300, 2, 3))
    # nctdtridf(p, nc, t) -> df; one root in every row (see the non-monotone rows below)
    add("nctdtridf",
        (0.5, 1, 3), (1, 1, 0.5), (2, -1, 7), (0.25, 1, 100), (1.5, 2, 0.001),
        (-1, 2, 5), (0.5, -1.5, 30), (-2, -1, 2), (2, 1.5, 4), (0, 2.5, 0.05))
    # ncfdtri(dfn, dfd, nc, p) -> f
    add("ncfdtri",
        (2, 3, 1.5, 0.5), (5, 10, 4, 2), (1, 1, 1, 1), (4, 6, 20, 1), (3, 8, 0.5, 0.1),
        (100, 100, 0.01, 0.01), (1, 0.1, 100, 10), (1e-3, 2, 1, 1e3), (5, 1e10, 3, 1),
        (1e6, 1e6, 10, 1.001), (4, 9, 1000, 60), (6, 4, 1e4, 1e3), (2, 3, 0, 1.5),
        (7, 9, 1e-300, 0.3), (2, 30, 5, 1e-100), (8, 3, 5, 1e-40), (2, 3, 1, 1e8),
        (6, 7, 2, 1e4), (1e-10, 5, 3, 2), (1, 50, 1400, 1e-3))
    # ncfdtridfd(dfn, p, nc, f) -> dfd
    add("ncfdtridfd",
        (1, 1, 1, 3), (2, 0.25, 15, 1), (2, 0.25, 15, 2), (2, 0.25, 15, 3), (5, 3, 2, 10),
        (100, 10, 3, 30), (1, 0, 4, 0.5), (0.5, 100, 800, 7), (3, 5, 4, 1e-3),
        (2, 1e-300, 10, 2), (10, 1, 3, 100), (1.5, 2, 30, 1e3))
    # ncfdtridfn(p, dfd, nc, f) -> dfn
    add("ncfdtridfn",
        (2, 0.25, 15, 0.1), (2, 0.25, 15, 1), (2, 0.25, 15, 2), (2, 0.25, 15, 3),
        (2, 0.25, 15, 1e4), (10, 4, 2, 5), (100, 0, 1.5, 3), (1, 1, 30, 0.5), (50, 100, 3, 20),
        (30, 1e-10, 2, 8), (7, 200, 40, 2))
    # ncfdtrinc(dfn, dfd, p, f) -> nc
    add("ncfdtrinc",
        (2, 3, 15, 0.5), (2, 3, 15, 1.5), (2, 3, 15, 2), (5, 10, 2, 4), (1, 1, 1, 1),
        (4, 9, 100, 800), (6, 4, 1e3, 1e4), (3, 2000, 33000, 1e5), (7, 9, 0.3, 1e-8),
        (100, 100, 0.01, 1e-2), (5, 1e-10, 2, 3), (1, 50, 1e-3, 30), (1e-3, 2, 1e3, 5),
        (1, 3, 2e6, 1e6))

    rng = random.Random(983)

    def logu(a, b):
        return float(f"{10 ** rng.uniform(math.log10(a), math.log10(b)):.6g}")

    for _ in range(5):
        df, nc = logu(0.05, 300), logu(1e-2, 500)
        x = float(f"{max(df + nc + rng.uniform(-3, 3) * math.sqrt(2 * (df + 2 * nc)), 0.3):.6g}")
        add("chndtrix", (df, nc, x))
        add("chndtridf", (x, nc, df))
        add("chndtrinc", (x, df, nc))
        dfn, dfd, nc = logu(0.3, 100), logu(1, 300), logu(0.1, 100)
        f = float(f"{(dfn + nc) / dfn * logu(0.4, 3):.6g}")
        add("ncfdtri", (dfn, dfd, nc, f))
        add("ncfdtrinc", (dfn, dfd, f, nc))
        df, nc = logu(0.5, 100), float(f"{rng.uniform(-6, 6):.6g}")
        t = float(f"{nc + rng.uniform(-3, 3):.6g}")
        add("nctdtrit", (df, nc, t))
        add("nctdtrinc", (df, t, nc))
    return out


# SciPy's own inputs (test_cdflib.py: gh-2158 with R's values, gh-19896 with SciPy 1.11's).
GH2158 = [
    27.63103493142305, 35.25728589950540, 39.97396073236288, 43.88033702110538,
    47.35206403482798, 50.54112500166103, 53.52720257322766, 56.35830042867810,
    59.06600769498512, 61.67243118946381, 64.19376191277179, 66.64228141346548,
    69.02756927200180, 71.35726934749408, 73.63759723904816, 75.87368842650227,
    78.06984431185720, 80.22971052389806, 82.35640899964173, 84.45263768373256,
]
GH19896 = list(zip(
    [0.001, 0.98, 9.8, 98, 980, 10000, 98, 9.8, 0.98, 0.001],
    [0.001, 0.1, 0.3, 0.8, 0.999, 0.001, 0.1, 0.3, 0.8, 0.999],
    [0.0015, 0.15, 1.5, 15, 300, 0.0015, 0.15, 1.5, 15, 300],
    [3.090232306168629, 1.406141304556198, 2.014225177124157, 13.727067118283456,
     278.9765683871208, 3.090232306168629, 1.4312427877936222, 2.014225177124157,
     3.712743137978295, -3.086951096691082],
))


def named():
    """Cases with p given: SciPy's inputs and p next to the ends."""
    out = [given("chndtrix", (0.999999, 2, i + 1e-6), GH2158[i]) for i in range(0, 20, 4)]
    out += [given("nctdtrinc", (df, p, t), nc) for df, p, t, nc in GH19896]
    top, bottom = 1 - 2.0**-53, 5e-320
    out += [
        given("chndtrix", (top, 3, 2), 90), given("chndtrix", (bottom, 2, 1), 3e-319),
        given("chndtrix", (0.9999, 1e-3, 1e-3), 1),
        given("nctdtrit", (5, 1, top), 2000), given("nctdtrit", (5, 1, 1e-300), -1e60),
        given("ncfdtri", (3, 7, 2, top), 1e5), given("ncfdtri", (3, 7, 2, 1e-200), 1e-133),
        given("chndtrinc", (100, 3, 1e-300), 2000), given("chndtrinc", (5, 3, 0.8), 0.1),
        given("chndtridf", (10, 1e-300, 1), 320),
    ]
    return out


# Degrees of freedom in which the function is not monotone (extrema confirmed with mpmath):
# (name, the other arguments, theta on the first monotone piece). The reference is the
# smallest root.
NONMONOTONE = [
    ("nctdtridf", (2.436447054049129, 0.4052057412188537), 0.1),
    ("ncfdtridfd", (0.02436268820882556, 15.743265026856482, 2.0162495955621758), 0.002),
    ("ncfdtridfn", (13.098654330558062, 132.4689719465682, 0.08020692361381954), 0.01),
]


def cases(only):
    specs = [s for s in constructed() if only is None or s[0] == only]
    with multiprocessing.Pool(workers()) as pool:
        built = pool.map(build, specs, chunksize=1)
    failed = [c for c in built if isinstance(c, str)]
    assert not failed, "\n".join(failed)
    built += [at(n, r, th, "smallest") for n, r, th in NONMONOTONE if only in (None, n)]
    return built + [c for c in named() if only is None or c[0] == only]


# nctdtr rows certified by Lenth's series.
LENTH = [((3, 5), 2), ((5, 1), -0.5), ((10, -2), -3), ((2, 3), 4), ((5, 3), 0.25)]


def build(spec):
    try:
        name, rest, theta = spec
        return at(name, rest, theta, name == "nctdtrit" and (rest, theta) in LENTH)
    except AssertionError as error:
        return str(error)


def workers():
    return min(8, os.cpu_count() or 1)


def render(only):
    lines = [
        "# inverses of chndtr, nctdtr, ncfdtr; written by "
        "scripts/gen_noncentral_inverses_reference.py",
        f"# mpmath {mp.__version__}, SciPy {scipy.__version__}, Python {platform.python_version()}, "
        f"{datetime.date.today().isoformat()}; working precisions {BITS[0]} and {BITS[1]} bits",
        "# name,p1,p2,p3,p4,ref,lo,hi,scipy,oracle",
    ]
    # Grouped by name, so that the outputs of --only for every name concatenate to the file.
    todo = sorted(cases(only), key=lambda c: list(INVERSES).index(c[0]))
    with multiprocessing.Pool(workers()) as pool:
        built = pool.map(try_row, todo, chunksize=1)
    failed = [r for r in built if r.startswith("FAILED")]
    assert not failed, "\n".join(failed)
    lines += built
    return "\n".join(lines) + "\n"


def try_row(case):
    try:
        return row(case)
    except AssertionError as error:
        print(f"FAILED {case[0]} {case[1]}: {error}", file=sys.stderr, flush=True)
        return f"FAILED {case[0]} {case[1]}: {error}"


def check_file(text):
    old = DATA.read_text().splitlines()
    new = text.splitlines()
    assert len(old) == len(new), f"row count {len(old)} != {len(new)}"
    for a, b in zip(old, new):
        if a.startswith("#"):
            continue
        u, v = a.split(","), b.split(",")
        # SciPy's last digits differ between hosts; the references do not.
        ok = u[:8] == v[:8] and u[9] == v[9] and G.same_number(u[8], v[8], 1e-9)
        assert ok, f"stale reference:\n{a}\n{b}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--only", help="one inverse, printed to standard output")
    opts = parser.parse_args()
    text = render(opts.only)
    if opts.only:
        print(text, end="")
    elif opts.check:
        check_file(text)
        print("inverse non-central references are up to date")
    else:
        DATA.write_text(text)


if __name__ == "__main__":
    main()
