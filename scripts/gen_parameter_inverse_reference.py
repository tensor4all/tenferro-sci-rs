# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "scipy==1.16.3"]
# ///
"""References for the parameter inverses of the central distributions (#98).

    uv run scripts/gen_parameter_inverse_reference.py            # write the table
    uv run scripts/gen_parameter_inverse_reference.py --check    # recompute it

`pdtrik`, `bdtrik`, `nbdtrik`, `btdtria`, `btdtrib`, `gdtria`, `gdtrix` and
`chdtriv`, in SciPy 1.16.3's argument order.

Each row holds the arguments, the root `u`, `K = t / |dF/du|` (the change of the
root per relative change of the forward function `F` in its smaller tail `t`),
`S = sum |theta dF/dtheta| / |dF/du|` over the other arguments of `F` (the
argument `x` of the incomplete beta counts as `min(x, 1 - x) dF/dx`), and the
SciPy value. A root that is 0 by convention or outside the range of `f64` has
`K = S = 0`.

Oracles (no code or coefficients shared with Rust). Gamma:
`incomplete_gamma_reference.gamma_ratio` through `gen_gdtrib_reference`. Beta:
closed forms at `a = 1` or `b = 1`; the positive series of DLMF 8.17.8 in either
orientation; for two large shapes a quadrature of the density; for a shape above
`1e30` with the other below `1e6` the gamma limit `P(a, -b ln(1 - x))` (relative
error below `1e-17`). `--check` also compares series and quadrature. Each root
is bracketed at one precision and the sign change of `F - t` is verified at a
higher one, on both sides `u (1 +- 2^-60)`. Roots of huge shapes beyond the
spread of the distribution are the mean, stated in `huge_cases`.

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

from gen_gdtrib_reference import ratio as gamma_tail
from gen_gdtrib_reference import solve as solve_gamma_shape
from gen_noncentral_reference import beta_series, quad, tiny_bits

DATA = Path(__file__).resolve().parents[1] / "crates/tsci-specials/tests/data"
TABLE = DATA / "parameter_inverses.csv"
INF, NAN, TINY = math.inf, math.nan, math.ulp(0.0)
MAX = 1.7976931348623157e308
HEADER = "# name,a1,a2,a3,u,K,S,scipy\n"


def mag(v):
    return mp.mag(v) if v else 0


# ---------------------------------------------------------------- incomplete beta


def beta_density(a, b, x):
    return mp.exp(
        (a - 1) * mp.log(x) + (b - 1) * mp.log1p(-x)
        + mp.loggamma(a + b) - mp.loggamma(a) - mp.loggamma(b)
    )


def beta_quadrature(a, b, x):
    """(I, 1 - I) from the density, integrating the side of x away from the mean."""
    with mp.extraprec(60):
        mean = a / (a + b)
        sigma = mp.sqrt(mean * (1 - mean) / (a + b + 1))
        lg = mp.loggamma(a + b) - mp.loggamma(a) - mp.loggamma(b)
        dens = lambda t: mp.exp((a - 1) * mp.log(t) + (b - 1) * mp.log1p(-t) + lg) if 0 < t < 1 else mp.mpf(0)
        lower_side = x < mean
        slope = abs((a - 1) / x - (b - 1) / (1 - x))
        width = min(sigma, 1 / slope) if slope else sigma
        if lower_side:
            lo, hi = max(0, min(mean - 60 * sigma, x - 60 * sigma, x - 800 / (a + b))), x
            inner = [x - k * width for k in (1, 4, 16, 64, 256)]
        else:
            lo, hi = x, min(1, max(mean + 60 * sigma, x + 60 * sigma, x + 800 / (a + b)))
            inner = [x + k * width for k in (1, 4, 16, 64, 256)]
        points = {lo, hi} | set(inner) | {mean + k * sigma for k in (-30, -16, -8, -4, -2, 0, 2, 4, 8, 16, 30)}
        small = quad(dens, sorted(p for p in points if lo <= p <= hi))
        pair = (small, 1 - small) if lower_side else (1 - small, small)
    return +pair[0], +pair[1]


def beta_tail(a, b, x, upper):
    """`I_x(a, b)`, or `1 - I_x(a, b)`, for 0 < x < 1."""
    while True:
        value = beta_once(a, b, x, upper)
        if value is not None:
            return value
        with mp.workprec(2 * mp.mp.prec):
            return +beta_tail(a, b, x, upper)


def complement(v, lost):
    """`1 - v`, or None if the working precision, less the `lost` bits of the huge
    shape, does not resolve it."""
    r = 1 - v
    return r if r > mp.ldexp(1, 60 + lost - mp.mp.prec) or mp.mp.prec > 2400 else None


def beta_once(a, b, x, upper):
    if b == 1:
        v = a * mp.log(x)
        return -mp.expm1(v) if upper else mp.exp(v)
    if a == 1:
        v = b * mp.log1p(-x)
        return mp.exp(v) if upper else -mp.expm1(v)
    if b > mp.mpf("1e30") and a < 1e6:
        return gamma_tail(a, -b * mp.log1p(-x), upper)
    if a > mp.mpf("1e30") and b < 1e6:
        return gamma_tail(b, -a * mp.log(x), not upper)
    # One small shape with the other large and far in the tail: below e^-2700.
    if a > 3000 and b < 30 and -a * mp.log(x) > 3000:
        return mp.mpf(1 if upper else 0)
    if b > 3000 and a < 30 and -b * mp.log1p(-x) > 3000:
        return mp.mpf(0 if upper else 1)
    # Enough bits for a + b - a.
    with mp.extraprec(max(0, mag(max(a, b)))):
        if b > 3000 and b * x < 3000:
            direct = True
        elif a > 3000 and a * (1 - x) < 3000:
            direct = False
        elif max(a, b) > 3000 and min(a, b) >= 30:
            pair = beta_quadrature(a, b, x)
            return +pair[1 if upper else 0]
        elif x > 0.9 and b < 3000:
            # The series in x would creep; the other one, and more bits, are cheaper.
            direct = False
        elif x < 0.1 and a < 3000:
            direct = True
        else:
            direct = x <= (a + 1) / (a + b + 2)
        if direct:
            v = beta_series(a, b, x)
            return complement(v, max(0, mag(max(a, b)))) if upper else +v
    with mp.extraprec(max(0, mag(max(a, b))) + max(0, -mag(x))):
        v = beta_series(b, a, 1 - x)
        return +v if upper else complement(v, max(0, mag(max(a, b))))


# ---------------------------------------------------------------- root finding


def illinois(g, lo, glo, hi, ghi, tol):
    """The zero of an increasing `g` in `[lo, hi]`."""
    # A saturated `g` is flat, where false position creeps: bisect first.
    while hi - lo > 1 and glo != 0 and ghi != 0:
        mid = (lo + hi) / 2
        gmid = g(mid)
        if gmid > 0:
            hi, ghi = mid, gmid
        else:
            lo, glo = mid, gmid
    side = 0
    for _ in range(400):
        if glo == 0:
            return lo
        if ghi == 0:
            return hi
        if hi - lo <= tol(hi):
            return (lo + hi) / 2
        if mp.isfinite(glo) and mp.isfinite(ghi):
            mid = (lo * ghi - hi * glo) / (ghi - glo)
        else:
            mid = (lo + hi) / 2
        margin = min(tol(hi) / 4, (hi - lo) / 4)
        mid = min(max(mid, lo + margin), hi - margin)
        gmid = g(mid)
        if gmid > 0:
            hi, ghi = mid, gmid
            if side == 1:
                glo /= 2
            side = 1
        else:
            lo, glo = mid, gmid
            if side == -1:
                ghi /= 2
            side = -1
    raise RuntimeError(f"no convergence in [{lo}, {hi}]")


def log_residual(value, t):
    return mp.log(value / t) if value > 0 else mp.mpf("-inf")


def solve_positive(f, t, increasing):
    """The `u > 0` with `f(u) = t`, or 0 / inf beyond the range of `f64`."""
    sign = 1 if increasing else -1

    def g(z):
        return sign * log_residual(f(mp.exp(z)), t)

    low, high = mp.log(mp.mpf(TINY)) - 1, mp.log(mp.mpf(MAX)) + mp.mpf("0.001")
    z, step = mp.mpf(0), mp.mpf(1)
    value = g(z)
    direction = -1 if value > 0 else 1
    while True:
        other = min(max(z + direction * step, low), high)
        other_value = g(other)
        if (other_value > 0) != (value > 0) or other_value == 0:
            break
        if other in (low, high):
            return mp.mpf(0) if direction < 0 else mp.inf
        z, value = other, other_value
        step *= 4
    (lo, glo), (hi, ghi) = sorted([(z, value), (other, other_value)])
    return mp.exp(illinois(g, lo, glo, hi, ghi, lambda _: mp.mpf(2) ** -75))


def verify(f, u, t, increasing):
    with mp.workprec(mp.mp.prec + 80):
        delta = mp.mpf(2) ** -60
        sign = 1 if increasing else -1
        below, above = f(u * (1 - delta)) - t, f(u * (1 + delta)) - t
        assert sign * below <= 0 <= sign * above and below != above, ("unverified", u, t, below, above)


def derivative(f, u):
    with mp.workprec(mp.mp.prec + 80):
        h = u * mp.mpf(2) ** -50
        return abs(f(u + h) - f(u - h)) / (2 * h)


def tail_of(p):
    """(upper, t): the smaller of p and 1 - p, exactly."""
    p = mp.mpf(p)
    return (True, 1 - p) if p > 0.5 else (False, p)


# ---------------------------------------------------------------- oracles
# Each returns (u, K, S) in absolute units of u.

ZERO = mp.mpf(0)


def exact(u):
    return mp.mpf(u), ZERO, ZERO


def oracle_shape_beta(p, other, x, which):
    """`a` (which = 0) or `b` (which = 1) with `I_x(a, b) = p`."""
    upper, t = tail_of(p)
    other, x = mp.mpf(other), mp.mpf(x)
    shapes = (lambda u: (u, other)) if which == 0 else (lambda u: (other, u))
    f = lambda u: beta_tail(*shapes(u), x, upper)
    # I_x(a, b) decreases in a and increases in b.
    increasing = (which == 1) != upper
    u = solve_positive(f, t, increasing)
    if not (0 < u <= MAX):
        return exact(u if u < 1 else mp.inf)
    if u > mp.mpf(TINY):
        verify(f, u, t, increasing)
    d = derivative(f, u)
    a, b = shapes(u)
    fixed = derivative(lambda v: beta_tail(*((u, v) if which == 0 else (v, u)), x, upper), other)
    density = beta_density(a, b, x)
    return u, t / d, (min(x, 1 - x) * density + other * fixed) / d


def oracle_beta_count(y, n, p, negative):
    """`k >= 0` with `bdtr(k, n, p) = y` or `nbdtr(k, n, p) = y`."""
    upper, t = tail_of(y)
    y, n, p = mp.mpf(y), mp.mpf(n), mp.mpf(p)
    if negative:
        shapes = lambda k: (n, k + 1)
        flip = upper
    else:
        shapes = lambda k: (k + 1, n - k)
        # bdtr(k) = 1 - I_p(k + 1, n - k).
        flip = not upper

    def f(k):
        if not negative and k >= n:
            return mp.mpf(0) if upper else mp.mpf(1)
        return beta_tail(*shapes(k), p, flip)

    def g(k):
        return (-1 if upper else 1) * log_residual(f(k), t)

    lo, glo = ZERO, g(ZERO)
    if glo >= 0:
        return exact(0)
    if negative:
        hi = mp.mpf(1)
        ghi = g(hi)
        while ghi < 0:
            if hi == MAX:
                return exact(mp.inf)
            lo, glo, hi = hi, ghi, min(hi * 64, mp.mpf(MAX))
            ghi = g(hi)
    else:
        hi, ghi = n, g(n)
    if lo > 0:
        # A root far out: bisect the exponent, not the value.
        z = illinois(lambda z: g(mp.exp(z)), mp.log(lo), glo, mp.log(hi), ghi, lambda _: mp.mpf(2) ** -72)
        k = mp.exp(z)
    else:
        k = illinois(g, lo, glo, hi, ghi, lambda h: mp.mpf(2) ** -72 * (1 + h))
    with mp.workprec(mp.mp.prec + 80):
        delta = mp.mpf(2) ** -55 * (1 + k)
        assert g(max(k - delta, 0)) <= 0 <= g(k + delta), ("unverified", y, n, p, k)
        h = mp.mpf(2) ** -50 * min(1 + k, (n - k) if not negative else 1 + k)
        d = abs(f(k + h) - f(max(k - h, 0))) / (k + h - max(k - h, 0))
        a, b = shapes(k)
        da = derivative(lambda v: beta_tail(v, b, p, flip), a)
        db = derivative(lambda v: beta_tail(a, v, p, flip), b)
        density = beta_density(a, b, p)
    return k, t / d, (min(p, 1 - p) * density + a * da + b * db) / d


def gamma_shape(y, t, upper):
    # The precision `gen_gdtrib_reference.solve` needs for its tolerance.
    with mp.workprec(256 + (max(0, -mag(t)) if upper else 0) + max(0, mag(y))):
        return solve_gamma_shape(y, t, upper)


def oracle_pdtrik(p, m):
    m = mp.mpf(m)
    p = mp.mpf(p)
    if p <= mp.exp(-m):
        return exact(0)
    # Q(b, m) = p.
    upper, t = (True, p) if p <= 0.5 else (False, 1 - p)
    if m >= mp.mpf("1e30"):
        return m, ZERO, m
    b, k, s = gamma_shape(m, t, upper)
    return b - 1, k * b, s * b


def oracle_chdtriv(p, x):
    upper, t = tail_of(p)
    y = mp.mpf(x) / 2
    if y >= mp.mpf("1e30"):
        return 2 * y, ZERO, 2 * y
    b, k, s = gamma_shape(y, t, upper)
    return 2 * b, 2 * k * b, 2 * s * b


def oracle_quantile(p, shape, divisor):
    """`y / divisor` with `P(shape, y) = p`."""
    upper, t = tail_of(p)
    shape, divisor = mp.mpf(shape), mp.mpf(divisor)
    f = lambda y: gamma_tail(shape, y, upper)
    increasing = not upper
    if shape >= mp.mpf("1e30"):
        # The spread sqrt(shape) is far below the spacing of f64 at shape.
        u = shape / divisor
        return (u, ZERO, u) if u <= MAX else exact(mp.inf)
    # y below the range of f64 still gives u = y / divisor, so solve in ln y
    # by P = y^b / Gamma(b + 1) there.
    ln_p = mp.log1p(-t) if upper else mp.log(t)
    ln_y = (ln_p + mp.loggamma(shape + 1)) / shape
    if ln_y < -600:
        u = mp.exp(ln_y - mp.log(divisor))
        if u > MAX:
            return exact(mp.inf)
        return u, u * t / (shape * mp.exp(ln_p)), ZERO
    z0 = mp.log(shape) if shape > 1 else mp.mpf(0)

    def g(z):
        return (1 if increasing else -1) * log_residual(f(mp.exp(z)), t)

    z, step = z0, mp.mpf(1) if shape < 100 else 8 / mp.sqrt(shape)
    value = g(z)
    direction = -1 if value > 0 else 1
    while True:
        other = z + direction * step
        other_value = g(other)
        if (other_value > 0) != (value > 0) or other_value == 0:
            break
        z, value = other, other_value
        step *= 4
    (lo, glo), (hi, ghi) = sorted([(z, value), (other, other_value)])
    y = mp.exp(illinois(g, lo, glo, hi, ghi, lambda _: mp.mpf(2) ** -75))
    verify(f, y, t, increasing)
    u = y / divisor
    if u > MAX:
        return exact(mp.inf)
    density = mp.exp((shape - 1) * mp.log(y) - y - mp.loggamma(shape))
    return u, t / density / divisor, u


def oracle(name, args):
    if name == "pdtrik":
        return oracle_pdtrik(*args)
    if name == "chdtriv":
        return oracle_chdtriv(*args)
    if name == "bdtrik":
        return oracle_beta_count(*args, negative=False)
    if name == "nbdtrik":
        return oracle_beta_count(*args, negative=True)
    if name == "btdtria":
        p, b, x = args
        return oracle_shape_beta(p, b, x, 0)
    if name == "btdtrib":
        a, p, x = args
        return oracle_shape_beta(p, a, x, 1)
    if name == "gdtria":
        p, b, x = args
        return oracle_quantile(p, b, x)
    a, b, p = args
    return oracle_quantile(p, b, a)


def compute(name, args):
    # Enough bits for 1 - p at any p and for the smallest argument.
    with mp.workprec(130):
        u, k, s = oracle(name, args)
        big = mp.mpf(MAX)
        value = INF if u > big else float(u)
        clamp = lambda v: INF if v > big else float(v)
        return value, clamp(k), clamp(s)


def row(case):
    try:
        return format_row(case)
    except Exception as error:
        raise RuntimeError(f"{case}: {error!r}") from None


def format_row(case):
    name, args = case[0], case[1:]
    if name.endswith("*"):
        name = name[:-1]
        u, k, s = huge_reference(name, args)
    else:
        u, k, s = compute(name, args)
    scipy_value = float(getattr(sc, name)(*args))
    cells = [name] + [repr(v) for v in args] + [""] * (3 - len(args))
    cells += [repr(u), repr(k), repr(s), repr(scipy_value)]
    return ",".join(cells) + "\n"


# ---------------------------------------------------------------- cases


def huge_reference(name, args):
    """Shapes and counts so large that the spread is below the spacing of f64:
    the root is the one of the mean, and moves with the rounding of its inputs
    by the same relative amount."""
    with mp.workprec(2400):
        a1, a2, a3 = (mp.mpf(v) for v in (list(args) + [0])[:3])
        if name == "btdtria":
            u = a2 * a3 / (1 - a3)
        elif name == "btdtrib":
            u = a1 * (1 - a3) / a3
        elif name == "bdtrik":
            u = a2 * a3
        elif name == "nbdtrik":
            u = a2 * (1 - a3) / a3
        elif name == "pdtrik":
            u = a2
        elif name == "chdtriv":
            u = a2
        value = float(u)
    return value, 0.0, value


def huge_cases():
    out = []
    for p in (1e-10, 0.3, 0.5, 0.9):
        for big in (1e40, 1e150, 1e300):
            out += [("btdtria*", p, big, 0.5), ("btdtria*", p, big, 0.25)]
            out += [("btdtrib*", big, p, 0.5), ("btdtrib*", big, p, 0.75)]
            out += [("bdtrik*", p, big, 0.5), ("nbdtrik*", p, big, 0.5)]
            out += [("pdtrik*", p, big), ("chdtriv*", p, big)]
    return out


PROBS = (TINY, 1e-300, 1e-10, 0.1, 0.5, 0.9, 1 - 1e-10, 1 - 2**-53)
FEW = (1e-300, 1e-6, 0.3, 0.5, 0.9, 1 - 2**-53)


def cases():
    out = []
    for p in PROBS:
        for b in (1e-300, 1e-10, 1e-3, 0.5, 1.0, 2.5, 10.0, 1e3, 1e6, 1e12, 1e40, 1e300):
            out += [("gdtrix", 1.0, b, p), ("gdtria", p, b, 3.0)]
        for scale in (1e-300, 1e-10, 1e10, 1e300):
            for b in (1e-3, 1.0, 30.0):
                out += [("gdtrix", scale, b, p), ("gdtria", p, b, scale)]
        for x in (1e-300, 1e-6, 0.5, 1.0, 10.0, 1e3, 1e5, 1e12, 1e300):
            out.append(("chdtriv", p, x))
        for m in (1e-300, 1e-6, 0.5, 1.0, 10.0, 1e3, 1e5, 1e12, 1e300):
            out.append(("pdtrik", p, m))
    for y in (TINY, 1e-10, 0.1, 0.5, 0.9, 1 - 2**-53):
        for n in (1e-3, 0.5, 1.0, 10.0, 10.5, 1e3):
            for pr in (1e-300, 1e-6, 0.3, 0.5, 0.999, 1 - 2**-53):
                out += [("bdtrik", y, n, pr), ("nbdtrik", y, n, pr)]
        for n, pr in ((1e8, 0.3), (1e16, 1e-15), (1e300, 1e-299)):
            out.append(("bdtrik", y, n, pr))
        for n, pr in ((1e8, 0.3), (1e16, 1 - 1e-15), (3.0, 1e-12)):
            out.append(("nbdtrik", y, n, pr))
    for p in PROBS:
        for other in (1e-300, 1e-10, 0.5, 1.0, 2.0, 50.0, 1e3):
            for x in (1e-300, 1e-6, 0.3, 0.5, 0.9, 1 - 2**-53):
                out += [("btdtria", p, other, x), ("btdtrib", other, p, x)]
    # Large shapes on both sides, and a huge shape with a tiny argument.
    for p in (1e-300, 1e-10, 0.3, 0.9, 1 - 1e-10):
        for other, x in ((1e5, 0.5), (1e7, 0.2), (1e7, 0.999)):
            out += [("btdtria", p, other, x), ("btdtrib", other, p, x)]
        out.append(("btdtria", p, 1e40, 1e-39))
    rng = random.Random(20261225)

    def log_uniform(lo, hi):
        return float(mp.power(10, mp.mpf(rng.uniform(lo, hi))))

    def probability(i):
        if i % 5 == 0:
            return log_uniform(-300, -1)
        if i % 5 == 1:
            return 1 - log_uniform(-15, -1)
        return rng.uniform(0, 1)

    for i in range(100):
        p, q, r = probability(i), log_uniform(-3, 3), log_uniform(-3, 3)
        x = probability(i + 2)
        out += [("btdtria", p, q, x), ("btdtrib", q, p, x), ("gdtrix", q, r, p), ("gdtria", p, q, r)]
        out += [("chdtriv", p, r), ("pdtrik", p, r), ("bdtrik", p, q, x), ("nbdtrik", p, q, x)]
    out += huge_root_cases()
    out = list(dict.fromkeys(out))
    return out + huge_cases()


def huge_root_cases():
    """The incomplete beta with one huge shape and one small one. The roots of
    `btdtrib` and `nbdtrik` are then 1e60 to 1e308; those of `btdtria` and `bdtrik`
    are the small shape, with the huge one as an argument (in f64, x near 1 cannot
    put their roots up there)."""
    out = [
        # Over their bound with the earlier `betainc` at huge shapes.
        ("nbdtrik", 0.281772805778409, 15.334815860848382, 6.1191010143138935e-289),
        ("btdtrib", 18.671845722890236, 0.2854830974559537, 6.270339846057646e-205),
        ("btdtrib", 13.52328002164291, 2.3169869142893926e-07, 4.35502324821767e-244),
        ("nbdtrik", 2.4115363652812393e-06, 10.103564253315021, 9.224161018902017e-300),
    ]
    rng = random.Random(20261226)
    for x in (1e-60, 1e-100, 1e-150, 1e-200, 1e-250, 1e-300, 3e-307):
        for shape in (0.3, 2.5, 14.64, 150.0):
            p = rng.uniform(0.001, 0.999)
            # I_x(shape, k + 1) and I_x(k + 1, n - k) with x tiny.
            out += [("btdtrib", shape, p, x), ("nbdtrik", p, shape, x)]
            if 2 * shape / x <= MAX:
                out += [("btdtria", p, shape / x, x), ("bdtrik", p, 2 * shape / x, x)]
    return out


def table():
    selected = cases()
    with multiprocessing.Pool(4) as pool:
        rows = pool.map(row, selected, chunksize=4)
    return "".join(
        [
            f"# scripts/gen_parameter_inverse_reference.py; generated {datetime.date.today()}\n",
            f"# mpmath {mp.__version__}, scipy {scipy.__version__}, python {platform.python_version()}\n",
            HEADER,
        ]
        + rows
    )


def self_check():
    """Series and quadrature agree where both apply."""
    for a, b, x in ((40, 60, 0.3), (500, 700, 0.45), (3000, 40, 0.99), (35, 2000, 0.03)):
        with mp.workprec(200):
            a, b, x = mp.mpf(a), mp.mpf(b), mp.mpf(x)
            p, q = beta_quadrature(a, b, x)
            series = beta_series(a, b, x)
            assert abs(p - series) <= mp.mpf("1e-20") * min(series, 1 - series), (a, b, x, p, series)


def same(u, v, rtol):
    return (math.isnan(u) and math.isnan(v)) or u == v or abs(u - v) <= rtol * max(abs(u), abs(v)) + 4 * TINY


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    self_check()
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
