# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0"]
# ///
"""References for `fdtr`, `fdtrc`, `fdtri` with tiny degrees of freedom.

uv run scripts/gen_fdtr_tiny_dof_reference.py [--check]

Independent of the Rust code and of the incomplete beta of mpmath: with
p = a/2, q = b/2 and w = a x / (b + a x), formed exactly from the binary64
inputs, the smaller-argument side is the series of positive terms

    I_w(p, q) = w^p (1 - w)^q / (p B(p, q)) * 2F1(p + q, 1; p + 1; w)

(DLMF 8.17.8), taken for w <= 1/2; the other side is its complement, formed at
1000 digits, more than the 324 that separate 1 from the smallest subnormal.
Every value is computed at 1000 and at 1400 digits, and the two must agree to
1e-40 relative.

For `fdtri` the quantile is 0, b/a or +inf when both degrees of freedom are
tiny (the distribution function is b/(a+b) to within max(a, b) * 1500 there).
Where one is subnormal and the quantile is finite, it is found by bisection of
ln x on the series.

The tolerances follow from the arithmetic, and were fixed before the Rust
results: the result is exp or expm1 of a logarithm L of size at most 745, so
its relative error is a few eps (1 + |L|): bound = 4 eps (1 + |ln|v||) |v| +
4 * 2^-1074, with eps = 2^-52 (f64) and 2^-104 (Df64). For a finite quantile
the relative error of ln x is amplified by |ln x|: bound = 64 eps
(1 + |ln x|)^2 |x| with the same eps, plus 4 * 2^-1074. For the inputs in
ROUND_TRIP the factor is at least 4 kappa, kappa = |d ln x / d ln y|: the
rounding of an ill-conditioned quantile.
"""

import argparse
import datetime
import math
from pathlib import Path
import platform

import mpmath as mp

OUT = Path(__file__).resolve().parents[1] / "crates/tsci-specials/tests/data/fdtr_tiny_dof.csv"
TINY = math.ulp(0.0)


def sub(n):
    """n times the smallest subnormal."""
    return n * TINY


SMALL = [sub(1), sub(2), sub(3), sub(5), sub(1001), sub(2**40 + 1), 2.0**-1022 + sub(1),
         1e-310, 1e-300, 1e-40]
OTHER = [1e-30, 0.3, 1.0, 7.5, 1000.0]
ARGS = [sub(1), 1e-300, 0.5, 1.0, 3.0, 1e300]
# Shapes that halve exactly, in and just above the subnormal range: the terms
# of `ln(p B(p, q))` are then a few subnormals each.
EVEN = [sub(2), sub(6), sub(2**30), sub(2**40 + 2), 2.0**-1021, 2.0**-1000, 2.0**-960]
PARTNERS = [4.35663771269283e-07, 1e-30, 1.0, 7.5, 1000.0]
# With the shapes above, x giving w (or 1 - w) on both sides of 2^-800.
EVEN_ARGS = [1e-300, 0.016825832274354094, 1.0, 3.0, 1e100, 1e300]


def cdf_pair(a, b, x):
    """(fdtr, fdtrc) at the current precision."""
    a, b, x = mp.mpf(a), mp.mpf(b), mp.mpf(x)
    if x == 0:
        return mp.mpf(0), mp.mpf(1)
    p, q = a / 2, b / 2
    w, cw = a * x / (b + a * x), b / (b + a * x)

    def series(p, q, w, cw):
        front = mp.exp(p * mp.log(w) + q * mp.log(cw) + mp.loggamma(p + q)
                       - mp.loggamma(p + 1) - mp.loggamma(q))
        term, total, k = mp.mpf(1), mp.mpf(1), 0
        eps = mp.mpf(10) ** (-mp.mp.dps)
        while term > eps * total:
            term *= (p + q + k) / (p + 1 + k) * w
            total += term
            k += 1
        return front * total

    if w <= 0.5:
        lower = series(p, q, w, cw)
        return lower, 1 - lower
    upper = series(q, p, cw, w)
    return 1 - upper, upper


def stable(function):
    with mp.workdps(1000):
        low = function()
    with mp.workdps(1400):
        high = function()
        for u, v in zip(low, high):
            assert u == v or abs(u - v) <= mp.mpf(10) ** -40 * abs(v), (u, v)
    return high


def pairs():
    out = []
    for i, s in enumerate(SMALL):
        out += [(s, s), (s, 3 * s), (3 * s, s), (s, SMALL[(i + 3) % len(SMALL)])]
        for o in OTHER:
            out += [(s, o), (o, s)]
    # A subnormal next to a huge one, where the series in w still converges.
    out += [(sub(1), 1e-300), (1e-300, sub(1)), (sub(3), 1e-280), (1e-280, sub(3))]
    return list(dict.fromkeys(out))


def even_cases():
    out = []
    for s in EVEN:
        out += [(s, s, x) for x in [1.0, 3.0]]
        for o in PARTNERS:
            out += [(a, b, x) for a, b in [(s, o), (o, s)] for x in EVEN_ARGS]
    return out


def cdf_cases():
    # And an `a x` that underflows with `w` near 1e-153, still in the range of
    # the leading term.
    out = [(a, b, x) for a, b in pairs() for x in ARGS] + [
        (sub(4), 1.1535129970934837e-256, 1.877167032841284e-87)]
    return list(dict.fromkeys(out + even_cases()))


def quantile_cases():
    """(a, b, y)."""
    out = []
    # Both tiny.
    for a, b in [(sub(1), sub(1)), (sub(1), sub(2)), (sub(3), sub(1)), (sub(1001), sub(7)),
                 (sub(1), 1e-300), (1e-300, sub(1)), (1e-310, 3e-310)]:
        out += [(a, b, y) for y in [sub(1), 0.25, 0.5, 0.75, 1 - 2.0**-53]]
    # One subnormal: 0 or +inf.
    for s in [sub(1), sub(3), sub(1001)]:
        for o in [1.0, 7.5]:
            for y in [0.25, 0.5, 0.75]:
                out += [(s, o, y), (o, s, y)]
    # One subnormal, a finite quantile: y of the size of the subnormal.
    for s in [sub(2**30 + 1), sub(2**40 + 1), 1e-310]:
        for o in [1.0, 2.0, 7.5]:
            for factor in [0.25, 2.0, 30.0]:
                out.append((o, s, s * factor))
    return list(dict.fromkeys(out + endpoint_quantile_cases()))


# Inputs on which a round-trip check failed. The last one is ill-conditioned:
# `ln u` is the difference of two terms near 860,000.
ROUND_TRIP = [
    (22.45516197953516, 3.5821216975859245e-304, 1.3241777782419525e-301),
    (6.62706990020789, 2.1753982129329104e-305, 8.124554054762935e-303),
    (2.3266454362749888e-6, 5.53725711832583e-277, 2.3816329702947445e-271)]


def condition(a, b, y, x):
    """`abs(d ln x / d ln y)`, `y / (x f(x))` with `x f(x) = w^p (1-w)^q / B(p, q)`."""
    a, b, y = mp.mpf(a), mp.mpf(b), mp.mpf(y)
    p, q, s = a / 2, b / 2, b + a * x
    density = mp.exp(p * mp.log(a * x / s) + q * mp.log(b / s)
                     + mp.loggamma(p + q) - mp.loggamma(p) - mp.loggamma(q))
    return y / density


def endpoint_quantile_cases():
    """(a, b, y) where `w` or `1 - w` of the quantile is subnormal or zero, or
    where a shape is tiny but its half is normal."""
    out = []
    for t in [2.0**-1000, 5.53725711832583e-277, 1e-240, 1e-100, 1e-25, 1e-12]:
        for o in [2.3266454362749888e-6, 0.3, 22.45516197953516]:
            # The tail proportional to `b = t`, then ordinary `y`.
            out += [(o, t, t * factor) for factor in [0.5, 30.0, 370.0, 1200.0]]
            out += [(o, t, 0.25), (t, o, 0.25), (t, o, 1 - 2.0**-40)]
    # An ordinary `b` and `y` near 1: `1 - w` underflows, `x` does not.
    out += [(1.0, 0.1, 1 - 2.0**-53), (7.5, 0.1, 1 - 1e-16),
            (0.3, 0.09, 1 - 4e-16), (1e-3, 0.05, 1 - 1e-9)]
    # `w` underflows, `x = b w / a` does not.
    out += [(1e-10, 3.0, math.exp(-715 * 5e-11)), (1e-12, 0.3, math.exp(-712 * 5e-13))]
    return out + ROUND_TRIP


def quantile(a, b, y):
    """(x,) at the current precision."""
    am, bm, ym = mp.mpf(a), mp.mpf(b), mp.mpf(y)
    if max(a, b) < 1e-100:
        diff = ym * (am + bm) - bm
        # The deviation of the distribution function from b/(a+b) is below
        # max(a, b) * 1500.
        if abs(diff) > (am + bm) * mp.mpf(10) ** -90:
            return (mp.mpf(0),) if diff < 0 else (mp.inf,)
        assert diff == 0
        return (bm / am,)
    lo, hi = mp.mpf(-3000), mp.mpf(3000)

    def excess(t):
        lower, upper = cdf_pair(am, bm, mp.exp(t))
        return lower - ym if ym <= 0.5 else (1 - ym) - upper

    if excess(lo) >= 0:
        assert mp.exp(lo) < mp.mpf(TINY) / 2
        return (mp.mpf(0),)
    if excess(hi) <= 0:
        assert mp.exp(hi) > mp.mpf(2) ** 1024
        return (mp.inf,)
    for _ in range(200):
        mid = (lo + hi) / 2
        if excess(mid) < 0:
            lo = mid
        else:
            hi = mid
    return (mp.exp(lo),)


def words(v):
    if v == mp.inf or v >= mp.mpf(2) ** 1024:
        return math.inf, 0.0
    hi = float(v)
    if hi == 0.0:
        return 0.0, 0.0
    lo = float(v - mp.mpf(hi))
    total = hi + lo
    return total, (hi - total) + lo


def bounds(v, eps_pair=(mp.mpf(2) ** -52, mp.mpf(2) ** -104), quantile_row=False,
           kappa=0):
    if v == 0 or v == mp.inf or v >= mp.mpf(2) ** 1024:
        return 0.0, 0.0
    ln = abs(mp.log(v))
    scale = 64 * (1 + ln) ** 2 if quantile_row else 4 * (1 + ln)
    # The rounding of the arithmetic, amplified by the condition number.
    scale = max(scale, 4 * kappa)
    return tuple(float(scale * eps * v + 4 * TINY) for eps in eps_pair)


def rows():
    out = []
    for a, b, x in cdf_cases():
        lower, upper = stable(lambda: cdf_pair(a, b, x))
        with mp.workdps(1400):
            for name, v in [("fdtr", lower), ("fdtrc", upper)]:
                hi, lo = words(v)
                bound, bound_dd = bounds(v)
                out.append([name, repr(a), repr(b), repr(x), repr(hi), repr(lo),
                            repr(bound), repr(bound_dd)])
    for a, b, y in quantile_cases():
        # 700 digits resolve 1e-324 next to 1.
        with mp.workdps(700):
            (x,) = quantile(a, b, y)
            hi, lo = words(x)
            kappa = condition(a, b, y, x) if (a, b, y) in ROUND_TRIP else 0
            bound, bound_dd = bounds(x, quantile_row=True, kappa=kappa)
        out.append(["fdtri", repr(a), repr(b), repr(y), repr(hi), repr(lo),
                    repr(bound), repr(bound_dd)])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = rows()
    text = "# columns: function,a,b,x_or_y,ref_hi,ref_lo,bound,bound_dd\n"
    text += "".join(",".join(r) + "\n" for r in data)
    if args.check:
        committed = "".join(
            line for line in OUT.read_text().splitlines(keepends=True)
            if not line.startswith(("# generated", "# mpmath")))
        if committed != text:
            raise SystemExit("reference differs")
        print(f"{OUT.name}: {len(data)} rows match")
        return
    stamp = (
        f"# generated by scripts/gen_fdtr_tiny_dof_reference.py on {datetime.date.today().isoformat()}\n"
        f"# mpmath {mp.__version__}, python {platform.python_version()}; 1000 and 1400 digits\n"
    )
    OUT.write_text(stamp + text)
    print(f"wrote {len(data)} rows")


if __name__ == "__main__":
    main()
