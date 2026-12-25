# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "scipy==1.16.3"]
# ///
"""References for `bdtrin`, `nbdtrin` and `fdtridfd` (#98), in SciPy 1.16.3's argument order.

    uv run scripts/gen_n_dfd_inverse_reference.py            # write the table
    uv run scripts/gen_n_dfd_inverse_reference.py --check    # recompute it

Each row holds the arguments, the exact root `ref` for the binary64 arguments (the smallest one
for `fdtridfd`; NaN where there is none), the interval [lo, hi] that a result must lie in, and
SciPy's value. Without a root [lo, hi] is [NaN, NaN], or [lo, inf] where the limit of `fdtr` at
infinite `dfd` is within the forward error of `p`, so that a large result is as good as NaN. `k` is real: `bdtr(k, n, p) = 1 - I_p(k + 1, n - k)` and
`nbdtr(k, n, p) = I_p(n, k + 1)`, as `bdtrik` and `nbdtrik` continue them.

The interval follows from the documented error of the forward function, fixed before the
inverses were written: with t = min(prob, 1 - prob), F the matching tail and eps = 2^-52,

    E = t (4e-13 + 64 eps |ln t|) + eps R + 64 * 2^-1074,

R = 8 (|min(p, 1 - p) dF/dp| + |(k + 1) dF/dk|) for `bdtrin` and `nbdtrin` and
16 |x dF/dx| for `fdtridfd` (the rounding of its argument), and [lo, hi] are the roots of
F = prob -+ E. Where E / |dF/dtheta| is below 1e-6 of the shape solved for, the interval is
linearised, else both ends are solved for. The test adds 4 eps |theta| and 4 subnormal units.

Forward values are those of `gen_parameter_inverse_reference.py` (closed forms, the series of
DLMF 8.17.8, a quadrature of the density, the gamma limit). Roots are bracketed at 130 bits and
the sign change is verified at 210. For `fdtridfd` with `dfn > 2`, where F is not monotone in
`dfd`, the smallest root is found by a scan of the mpmath function in steps of 2^(1/2) from
`2^-60 min(x, 1)`, with a search for the maximum where no point of the grid reaches `p`.
Huge shapes, where the spread is below the spacing of f64, have the root of the mean
(`huge_cases`).

SciPy is parity only; `--check` compares it to rounding, everything else exactly.
"""

from __future__ import annotations

import argparse
import datetime
import math
import multiprocessing
import platform
import random
from pathlib import Path

import mpmath as mp
import scipy
from scipy import special as sc

from gen_parameter_inverse_reference import beta_density, beta_tail, illinois, same

DATA = Path(__file__).resolve().parents[1] / "crates/tsci-specials/tests/data"
TABLE = DATA / "n_dfd_inverses.csv"
INF, NAN, TINY = math.inf, math.nan, math.ulp(0.0)
MAX = 1.7976931348623157e308
HEADER = "# name,a1,a2,a3,ref,lo,hi,scipy\n"
EPS = mp.mpf(2) ** -52


class Problem:
    """`F(u) = prob` in the shape `u` solved for; `theta = offset + u`."""

    def __init__(self, name, args):
        self.name = name
        a1, a2, a3 = (mp.mpf(v) for v in args)
        if name == "fdtridfd":
            self.dfn, prob, self.x = a1, a2, a3
            self.offset = mp.mpf(0)
        else:
            self.k, prob, self.p = a1, a2, a3
            self.offset = self.k if name == "bdtrin" else mp.mpf(0)
        self.upper = prob > 0.5
        self.t = 1 - prob if self.upper else prob

    def tail(self, u, upper):
        """F, or 1 - F if `upper`, at `u > 0`."""
        if self.name == "bdtrin":
            return beta_tail(self.k + 1, u, self.p, not upper)
        if self.name == "nbdtrin":
            return beta_tail(u, self.k + 1, self.p, upper)
        y = self.dfn * self.x
        # The smaller of w and 1 - w, each formed directly.
        if y > u:
            return beta_tail(u / 2, self.dfn / 2, u / (y + u), not upper)
        return beta_tail(self.dfn / 2, u / 2, y / (y + u), upper)

    def lower(self, u):
        """F(u) from the smaller tail of the problem."""
        value = self.tail(u, self.upper)
        return 1 - value if self.upper else value

    def rounding(self, u):
        """`R`: the change of F per unit relative rounding of its rounded arguments."""
        with mp.workprec(mp.mp.prec + 80):
            h = mp.mpf(2) ** -50
            if self.name == "fdtridfd":
                y = self.dfn * self.x
                a, b = self.dfn / 2, u / 2
                w, wc = y / (y + u), u / (y + u)
                # x dI_w/dx = w (1 - w) dI/dw.
                density = mp.exp(
                    a * mp.log(w) + b * mp.log(wc)
                    + mp.loggamma(a + b) - mp.loggamma(a) - mp.loggamma(b)
                )
                return 16 * density
            a, b = (self.k + 1, u) if self.name == "bdtrin" else (u, self.k + 1)
            shifted = []
            for s in (1 + h, 1 - h):
                ka = (self.k + 1) * s
                args = (ka, u) if self.name == "bdtrin" else (u, ka)
                shifted.append(beta_tail(*args, self.p, False))
            in_k = abs(shifted[0] - shifted[1]) / (2 * h)
            return 8 * (min(self.p, 1 - self.p) * beta_density(a, b, self.p) + in_k)


def log2_range(problem):
    bottom = -60 + min(0, mp.mag(problem.x))
    return max(bottom, -1074), 1023


def first_reach(problem, goal, tol):
    """The smallest `u` with `F(u) >= goal`, for `fdtridfd` (F(0) = 0): 0, inf or NaN (never)."""
    if goal <= 0:
        return mp.mpf(0)
    dfn = problem.dfn
    # The limit at infinity.
    half = dfn / 2
    at_infinity = mp.gammainc(half, 0, half * problem.x, regularized=True) if dfn < 1e8 else None

    def f(z):
        return problem.lower(mp.power(2, z)) - goal

    bottom, top = log2_range(problem)
    if dfn <= 2:
        top_value = f(top)
        if top_value < 0:
            return mp.inf if at_infinity is not None and at_infinity >= goal else mp.nan
    z, value = mp.mpf(bottom), f(bottom)
    if value >= 0:
        lo, glo = z, value
        while glo >= 0:
            lo -= 64
            if lo < -1200:
                return mp.mpf(0)
            glo = f(lo)
        return mp.power(2, illinois(f, lo, glo, z, value, tol))
    best = (value, z)
    # Below 2^40 the grid is fine; above it F is monotone and the steps grow.
    step = mp.mpf("0.5")
    while z < top:
        if z > 40 + max(0, mp.mag(dfn * problem.x)):
            step *= 2
        other = min(z + step, top)
        other_value = f(other)
        if other_value >= 0:
            return mp.power(2, illinois(f, z, value, other, other_value, tol))
        best = max(best, (other_value, other))
        z, value = other, other_value
    # The maximum, if it is inside the range.
    a, b = best[1] - 1, best[1] + 1
    for _ in range(80):
        c, d = a + (b - a) / 3, b - (b - a) / 3
        fc, fd = f(c), f(d)
        if fc >= 0 or fd >= 0:
            z, value = (c, fc) if fc >= 0 else (d, fd)
            return mp.power(2, illinois(f, a, f(a), z, value, tol))
        a, b = (a, d) if fc > fd else (c, b)
    if at_infinity is not None and at_infinity >= goal:
        return mp.inf
    return mp.nan


def monotone_root(problem, target):
    """The `u` with `F(u) = target` in the smaller tail, for F decreasing in `u`; 0 or inf
    beyond the range."""
    sign = 1 if problem.upper else -1
    # In the smaller tail: 1 - F grows with u, F falls.

    def g(z):
        value = problem.tail(mp.power(2, z), problem.upper)
        return sign * (mp.log(value / target) if value > 0 else -mp.inf)

    z, step = mp.mpf(0), mp.mpf(1)
    value = g(z)
    direction = -1 if value > 0 else 1
    while True:
        other = min(max(z + direction * step, mp.mpf(-1076)), mp.mpf("1024.001"))
        other_value = g(other)
        if (other_value > 0) != (value > 0) or other_value == 0:
            break
        if other in (mp.mpf(-1076), mp.mpf("1024.001")):
            return mp.mpf(0) if direction < 0 else mp.inf
        z, value = other, other_value
        step *= 4
    (lo, glo), (hi, ghi) = sorted([(z, value), (other, other_value)])
    return mp.power(2, illinois(g, lo, glo, hi, ghi, lambda _: mp.mpf(2) ** -75))


TIGHT, COARSE = (lambda _: mp.mpf(2) ** -75), (lambda _: mp.mpf(2) ** -30)


def interval(name, args):
    """(ref, lo, hi) of theta."""
    pr = Problem(name, args)
    fdt = name == "fdtridfd"
    prob = 1 - pr.t if pr.upper else pr.t
    u = first_reach(pr, prob, TIGHT) if fdt else monotone_root(pr, pr.t)
    if mp.isnan(u):
        # No solution. Where the limit at infinity is within the forward error of prob, a large
        # dfd or infinity is as good as NaN: [lo, inf] then, else [NaN, NaN].
        half = pr.dfn / 2
        y = half * pr.x
        limit = mp.gammainc(half, 0, y, regularized=True)
        rounding = 16 * mp.exp(half * mp.log(y) - y - mp.loggamma(half))
        bound = (pr.t * (mp.mpf("4e-13") + EPS * 64 * abs(mp.log(pr.t)))
                 + EPS * rounding + 64 * mp.mpf(2) ** -1074)
        if limit < prob - bound:
            return u, u, u
        return u, first_reach(pr, prob - bound, COARSE), mp.inf
    if not TINY < u < MAX:
        u = mp.mpf(0) if u < 1 else mp.inf
        return (pr.offset + u,) * 3
    with mp.workprec(mp.mp.prec + 80):
        # The second precision: F crosses the wanted value at u.
        d = mp.mpf(2) ** -60
        low, high = pr.lower(u * (1 - d)) - prob, pr.lower(u * (1 + d)) - prob
        assert low * high <= 0 and low != high, ("unverified", name, args, u, low, high)
        h = u * mp.mpf(2) ** -50
        slope = abs(pr.lower(u + h) - pr.lower(u - h)) / (2 * h)
    bound = (pr.t * (mp.mpf("4e-13") + EPS * 64 * abs(mp.log(pr.t)))
             + EPS * pr.rounding(u) + 64 * mp.mpf(2) ** -1074)
    if slope > 0 and bound / slope <= mp.mpf("1e-6") * u:
        lo, hi = u - bound / slope, u + bound / slope
    elif fdt:
        lo = first_reach(pr, prob - bound, COARSE)
        hi = first_reach(pr, prob + bound, COARSE)
        if mp.isnan(hi) or mp.isinf(hi):
            # The maximum is below prob + E: up to the falling side of prob - E.
            hi = last_above(pr, u, prob - bound)
    else:
        ends = []
        for s in (-1, 1):
            goal = pr.t + s * bound
            if goal <= 0:
                # The tail the problem holds is F (falls with u) or 1 - F (grows).
                ends.append(mp.mpf(0) if pr.upper else mp.inf)
            else:
                ends.append(monotone_root(pr, goal))
        lo, hi = min(ends), max(ends)
    return pr.offset + u, pr.offset + lo, pr.offset + hi


def last_above(problem, u, goal):
    """The end of the run of `F >= goal` that starts at `u`, or inf."""
    z, step = mp.log(u, 2), mp.mpf("0.25")
    while z < 1023:
        if problem.lower(mp.power(2, z + step)) < goal:
            lo, hi = z, z + step
            for _ in range(40):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if problem.lower(mp.power(2, mid)) >= goal else (lo, mid)
            return mp.power(2, hi)
        z += step
        step *= 2
    return mp.inf


def huge_reference(name, args):
    with mp.workprec(2400):
        k, _, p = (mp.mpf(v) for v in args)
        value = float(k / p if name == "bdtrin" else k * p / (1 - p))
    return value, value, value


def row(case):
    name, args = case[0], case[1:]
    try:
        # p and the limit at infinity of fdtr can differ by a relative x: resolve it.
        bits = 130
        if name == "fdtridfd" and args[2] < 1:
            bits += -math.frexp(args[2])[1]
        with mp.workprec(bits):
            if name.endswith("*"):
                name = name[:-1]
                values = huge_reference(name, args)
            else:
                values = interval(name, args)
            values = [NAN if mp.isnan(v) else INF if v > MAX else float(v) for v in values]
    except Exception as error:
        raise RuntimeError(f"{case}: {error!r}") from None
    with sc.errstate(all="ignore"):
        scipy_value = float(getattr(sc, name)(*args))
    return ",".join([name] + [repr(v) for v in list(args) + values + [scipy_value]]) + "\n"


# ---------------------------------------------------------------- cases

PROBS = (TINY, 1e-300, 1e-10, 0.1, 0.5, 0.9, 1 - 1e-10, 1 - 2**-53)


def cases():
    out = []
    rng = random.Random(20261225)

    def log_uniform(lo, hi):
        return float(mp.power(10, mp.mpf(rng.uniform(lo, hi))))

    def probability(i):
        if i % 5 == 0:
            return log_uniform(-300, -1)
        if i % 5 == 1:
            return 1 - log_uniform(-15, -1)
        return rng.uniform(0, 1)

    for name in ("bdtrin", "nbdtrin"):
        for y in PROBS:
            for k in (0.0, 1e-10, 0.5, 1.0, 3.0, 10.5, 1e3):
                for p in (1e-300, 1e-6, 0.3, 0.5, 0.999, 1 - 2**-53):
                    out.append((name, k, y, p))
        for y in (1e-300, 1e-10, 0.3, 0.9, 1 - 1e-10):
            for k in (1e5, 1e8):
                out += [(name, k, y, 0.3), (name, k, y, 0.999)]
        for i in range(100):
            out.append((name, log_uniform(-3, 3), probability(i), probability(i + 2)))
    # fdtridfd at p given.
    for p in (TINY, 1e-300, 1e-10, 0.1, 0.5, 0.9, 1 - 2**-53):
        for dfn in (1e-300, 1e-3, 1.0, 2.0, 2.5, 10.0, 1e3):
            for x in (1e-300, 1e-20, 1e-6, 0.5, 1.0, 10.0, 1e12, 1e300):
                out.append(("fdtridfd", dfn, p, x))
    # fdtridfd at p = F(dfd), rounded: ordinary, huge, and both sides of the maximum.
    built = []
    for dfn in (0.5, 2.0, 2.5, 10.0, 100.0):
        for x in (1e-300, 1e-60, 1e-20, 1e-10, 0.1, 0.9, 1.5, 100.0):
            for theta in (0.3, 1.0, 5.0, 40.0):
                # Around the maximum, which is at dfd of the order of x.
                built.append((dfn, x, theta * x if x < 0.01 else theta))
    for i in range(150):
        built.append((log_uniform(-2, 3), log_uniform(-3, 3), log_uniform(-3, 4)))
    built += [(1e10, 0.5, 3.0), (1e300, 0.5, 3.0), (1e300, 2.0, 7.5), (3.0, 1e10, 0.01)]
    for dfn, x, theta in built:
        with mp.workprec(130):
            p = float(Problem("fdtridfd", (dfn, 0.25, x)).tail(mp.mpf(theta), False))
        if 0 < p < 1:
            out.append(("fdtridfd", dfn, p, x))
    out = list(dict.fromkeys(out))
    return out + huge_cases()


def huge_cases():
    out = []
    for y in (1e-10, 0.3, 0.5, 0.9):
        for k in (1e40, 1e150, 1e300):
            out += [("bdtrin*", k, y, 0.5), ("bdtrin*", k, y, 0.25)]
            out += [("nbdtrin*", k, y, 0.5), ("nbdtrin*", k, y, 0.75)]
    return out


def table():
    with multiprocessing.Pool(4) as pool:
        rows = pool.map(row, cases(), chunksize=2)
    return "".join(
        [
            f"# scripts/gen_n_dfd_inverse_reference.py; generated {datetime.date.today()}\n",
            f"# mpmath {mp.__version__}, scipy {scipy.__version__}, python {platform.python_version()}\n",
            HEADER,
        ]
        + rows
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    new = table()
    if not args.check:
        TABLE.write_text(new)
        return
    old = [l.split(",") for l in TABLE.read_text().splitlines() if not l.startswith("#")]
    now = [l.split(",") for l in new.splitlines() if not l.startswith("#")]
    assert len(old) == len(now), (len(old), len(now))
    for i, (a, b) in enumerate(zip(old, now)):
        assert a[:-1] == b[:-1], (i, "inputs or mathematics", a, b)
        # CDFLIB stops at a relative 1e-10 and is platform dependent beyond it.
        assert same(float(a[-1]), float(b[-1]), 1e-9), (i, "SciPy drift", a, b)
    print(TABLE.name, len(old), "rows recomputed")


if __name__ == "__main__":
    main()
