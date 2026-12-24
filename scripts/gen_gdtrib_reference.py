# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "scipy==1.16.3"]
# ///
"""References for `gdtrib(a, p, x)`, the shape `b` with `P(b, a x) = p` (#14).

    uv run scripts/gen_gdtrib_reference.py            # write the tables
    uv run scripts/gen_gdtrib_reference.py --check    # recompute the committed rows

Arguments are double-double `hi + lo` pairs; `y = a x` is formed exactly from
them. The oracle solves `ln F(e^z) = ln t` by the Illinois method, where
`F = P, t = p` for `p <= 1/2` and `F = Q, t = 1 - p` otherwise, with the
incomplete gamma of `incomplete_gamma_reference.gamma_ratio` (no code or
coefficients shared with Rust). Each root is verified at a higher precision:
`F - t` must change sign between `b (1 - 2^-130)` and `b (1 + 2^-130)`.
For `y >= 2^240` the root is `y (1 + O(40 / sqrt(y)))`, which is `y` to
double-double precision. SciPy 1.16.3 is parity only; `--check` compares it to
rounding and everything else exactly.

Tolerances, fixed from the conditioning on 2026-12-24 10:35 CET, before the Rust
code first ran. With `t` as above, `K = t / |b dF/db|` is the condition number
of the root in a relative change of `F`, and `S = y f / |b dF/db|`,
`f = y^(b-1) e^-y / Gamma(b)`, the one in a relative change of `y = a x`. Both
are columns of the tables (computed here, not from a kernel). The relative error
allowed in `b` is

* `f64`, `e = 2^-52`: `K (2e-13 + 16 e |ln t|) + 16 e S + 8 e`,
* `Df64`, `d = 2^-106`: `K (2e-29 + 32 d |ln t|) + 32 d S + 64 d`,

(the first factor is the documented budget of `gammainc`; the last term is the
root finder and the rounding of the result), plus an absolute `4 * 2^-1074`.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import math
import platform
import random
from pathlib import Path

import mpmath as mp
import scipy
from scipy import special as sc

from gen_distribution_reference import actual, dd, pair
from incomplete_gamma_reference import gamma_ratio

DATA = Path(__file__).resolve().parents[1] / "crates/tsci-specials/tests/data"
INF, NAN, TINY = math.inf, math.nan, math.ulp(0.0)
FILES = ("gdtrib.csv", "gdtrib_special_values.csv", "gdtrib_xsref.csv")
mp.mp.prec = 256


def ratio(b, y, upper):
    """`gamma_ratio`, with DLMF 8.7.1 for `y < 2^-600`, where the neglected
    factor `1 + O(y)` is far below the working precision, and with the positive
    series of DLMF 8.7.1 where mpmath's hypergeometric sum gives up."""
    if y < mp.mpf(2) ** -600:
        log_lower = b * mp.log(y) - mp.loggamma(b + 1)
        return -mp.expm1(log_lower) if upper else mp.exp(log_lower)
    try:
        return gamma_ratio(b, y, upper)
    except mp.libmp.NoConvergence:
        term = total = mp.mpf(1)
        n = 0
        while n <= y - b or term > total * mp.eps:
            n += 1
            term *= y / (b + n)
            total += term
        lower = total * mp.exp(b * mp.log(y) - y - mp.loggamma(b + 1))
        return 1 - lower if upper else lower


def solve(y, t, upper):
    """`(b, K, S)` with `F(b, y) = t`, for finite `y > 0` and `0 < t <= 1/2`."""
    sign = 1 if upper else -1  # Q increases with b, P decreases.

    def g(z):
        value = ratio(mp.exp(z), y, upper)
        return sign * mp.log(value / t) if value > 0 else sign * mp.mpf("-inf")

    z = mp.log(y) if y > 100 else mp.mpf(0)
    step = min(mp.mpf(1), 8 / mp.sqrt(y)) if y > 100 else mp.mpf(1)
    value = g(z)
    direction = -1 if value > 0 else 1
    for _ in range(200):
        other = z + direction * step
        other_value = g(other)
        if (other_value > 0) != (value > 0) or other_value == 0:
            break
        z, value = other, other_value
        step *= 2
    else:
        raise RuntimeError(f"no bracket: {y}, {t}, {upper}")
    (lo, flo), (hi, fhi) = sorted([(z, value), (other, other_value)])
    side = 0
    for _ in range(600):
        if flo == 0:
            hi = lo
        if fhi == 0:
            lo = hi
        if hi - lo <= mp.mpf(2) ** -150:
            break
        if mp.isfinite(flo) and mp.isfinite(fhi):
            mid = (lo * fhi - hi * flo) / (fhi - flo)
        else:
            mid = (lo + hi) / 2
        # Keep the step inside the bracket and at least a tolerance from it.
        margin = min(mp.mpf(2) ** -152, (hi - lo) / 4)
        mid = min(max(mid, lo + margin), hi - margin)
        fmid = g(mid)
        if fmid > 0:
            hi, fhi = mid, fmid
            if side == 1:
                flo /= 2
            side = 1
        else:
            lo, flo = mid, fmid
            if side == -1:
                fhi /= 2
            side = -1
    else:
        raise RuntimeError(f"no convergence: {y}, {t}, {upper}")
    b = mp.exp((lo + hi) / 2)
    with mp.workprec(mp.mp.prec + 128):
        delta = mp.mpf(2) ** -130
        below = ratio(b * (1 - delta), y, upper) - t
        above = ratio(b * (1 + delta), y, upper) - t
        assert sign * below < 0 < sign * above, ("unverified root", y, t, upper, b)
    h = mp.mpf(2) ** -60
    slope = abs(ratio(b * (1 + h), y, upper) - ratio(b * (1 - h), y, upper)) / (2 * h)
    density = mp.exp(b * mp.log(y) - y - mp.loggamma(b))
    return b, t / slope, density / slope


def oracle(a, p, x):
    """`(b, K, S)` with xsf's conventions at the boundary of the domain."""
    zero = mp.mpf(0)
    if mp.isnan(a) or mp.isnan(p) or mp.isnan(x) or not 0 <= p <= 1:
        return mp.nan, zero, zero
    if not a > 0 or mp.isinf(a) or not x >= 0 or mp.isinf(x):
        return mp.nan, zero, zero
    if x == 0:
        return (mp.nan if p == 0 else zero), zero, zero
    if p == 0:
        return mp.inf, zero, zero
    if p == 1:
        return zero, zero, zero
    y = a * x
    if y >= mp.mpf(2) ** 1025:
        return mp.inf, zero, zero
    if y >= mp.mpf(2) ** 240:
        return y, zero, mp.mpf(1)
    upper = p > mp.mpf("0.5")
    t = 1 - p if upper else p
    # Enough bits for 1 - P next to a small Q, and for b - y at large y.
    with mp.workprec(256 + (max(0, -mp.mag(t)) if upper else 0) + max(0, mp.mag(y))):
        return solve(y, t, upper)


def compute(args):
    # Wide enough to add any two words and multiply two pairs exactly.
    with mp.workprec(4400):
        b, k, s = oracle(*map(actual, args))
        if mp.isfinite(b) and b > mp.mpf(1.7976931348623157e308):
            reference = (INF, 0.0)
        else:
            reference = dd(b)
        return reference, float(k), float(s)


def scipy_value(args):
    if any(pair(v)[1] for v in args):
        return ""
    return repr(float(sc.gdtrib(*(pair(v)[0] for v in args))))


def note(args):
    """A mathematical class on which SciPy is known to differ."""
    a, _, x = (actual(v) for v in args)
    if 0 < a * x < mp.mpf(2) ** -1022:
        return "ax-below-normal"
    return ""


def row(args):
    reference, k, s = compute(args)
    cells = [repr(w) for v in args for w in pair(v)]
    cells += [repr(w) for w in reference]
    cells += [repr(k), repr(s), note(args), scipy_value(args)]
    return ",".join(cells) + "\n"


def forward(b, y):
    """`P(b, y)` as a normalized pair, from whichever tail is smaller."""
    with mp.workprec(1400):
        q = gamma_ratio(b, y, True)
        if q <= mp.mpf("0.5"):
            return dd(1 - q)
        return dd(gamma_ratio(b, y, False))


def cases():
    out = []
    half = (math.nextafter(0.5, 0), 0.5, math.nextafter(0.5, 1))
    probabilities = (TINY, 1e-300, 1e-10, 0.1, *half, 0.9, 0.99, 1 - 1e-10, 1 - 2**-53)
    # Rate and scale over the whole exponent range, so a x is from 1e-600
    # (underflows) to 1e303.
    for a in (1e-300, 1e-10, 0.5, 1.0, 3.0, 1e6, 1e300):
        for x in (1e-300, 1e-6, 0.5, 1.0, 10.0, 1e3):
            out += [(a, p, x) for p in probabilities]
    # Large shapes, b from 1e3 to 1e12.
    for y in (1e3, 1e4, 1e6, 1e8, 1e10, 1e12):
        for a in (1.0, 3.0):
            out += [(a, p, y / a) for p in (TINY, 1e-10, 0.1, *half, 0.9, 1 - 2**-53)]
    out += [(1.0, p, y) for y in (1e100, 1e300, 1.7e308) for p in (1e-300, 0.5, 1 - 2**-53)]
    out += [(1e300, 0.5, 1e300), (1e-200, 0.5, 1e-200), (1e200, 0.5, 1e200)]
    # a x next to 2^-800, where gdtr changes formula, and next to 2^-1022.
    for edge in (2.0**-800, 2.0**-1022):
        for a in (1.0, 0.3):
            x = edge / a
            for v in (math.nextafter(x, 0), x, math.nextafter(x, 1)):
                out += [(a, p, v) for p in (1e-10, 0.3, 0.9, 1 - 2**-53)]
    # Round trips from a chosen shape, on both sides of p = q.
    for b in (1e-20, 1e-3, 0.5, 1.0, 2.5, 10.0, 199.0, 200.0, 201.0, 1e3, 1e5, 1e7, 1e10):
        for y in (0.5 * b, b, 1.5 * b, 1.0, 1e-10):
            p = forward(mp.mpf(b), mp.mpf(y))
            if 0 < p[0] < 1:
                out.append((1.0, p[0], y))
            if p[0] > 0 and (p[0] < 1 or p[1] < 0):
                out.append((1.0, p, y))
    # Df64: q = 1 - p far below the spacing of p, so b is tiny or subnormal.
    for q in (2.0**-200, 1e-100, 1e-300, 2.0**-1000, 1e-310, TINY):
        for y in (1e-300, 0.5, 1.0, 30.0):
            out.append((1.0, (1.0, -q), y))
    # Df64: b next to 2^-200, where the small-shape formula is used.
    for y in (1e-6, 1.0, 30.0):
        with mp.workprec(1400):
            e1 = mp.e1(mp.mpf(y))
            for factor in ("0.999", "1", "1.001"):
                q = dd(mp.mpf(factor) * mp.mpf(2) ** -200 * e1)[0]
                out.append((1.0, (1.0, -q), y))
    # Df64 low words, including ones that alone decide p <= q.
    for lo in (1e-20, -1e-20):
        out += [(2.0, (0.5, lo), 1.5), ((3.0, 1e-20), (0.3, lo), (0.7, -1e-25))]
    out += [((2.0, 1e-20), (1e-300, 1e-320), (50.0, 1e-20)), (1.0, (1e-290, 1e-310), 1.0)]
    out += [(1e-200, (0.5, 1e-20), 1e-200), ((1e6, 1e-12), (0.25, 1e-20), (2.5, 1e-18))]
    # Fixed-seed sweep.
    rng = random.Random(20261224)
    for i in range(160):
        a = float(mp.power(10, mp.mpf(rng.uniform(-3, 3))))
        x = float(mp.power(10, mp.mpf(rng.uniform(-3, 3))))
        p = float(mp.power(10, -mp.mpf(rng.uniform(0, 300)))) if i % 4 == 0 else rng.uniform(0, 1)
        out.append((a, p, x))
        if i % 4 == 1:
            out.append(((a, a * 1e-30), (p, -p * 1e-30), (x, x * 1e-30)))
    return list(dict.fromkeys(out))


def special_cases():
    a_x = (-1.0, -0.0, 0.0, 0.5, 1.0, INF, NAN)
    p = (-1.0, -0.0, 0.0, 0.5, 1.0, 2.0, INF, NAN)
    return [(u, v, w) for u in a_x for v in p for w in a_x]


def xsref_cases():
    text = (DATA / "gdtrib_xsref_inputs.csv").read_text().splitlines()
    rows = csv.reader(l for l in text if not l.startswith("#"))
    return [(float(r[1]), float(r[2]), float(r[3])) for r in rows]


HEADER = "# a_hi,a_lo,p_hi,p_lo,x_hi,x_lo,reference_hi,reference_lo,K,S,note,scipy\n"


def table(cases_, name):
    out = [
        f"# scripts/gen_gdtrib_reference.py; generated {datetime.date.today()}\n",
        f"# mpmath {mp.__version__}, scipy {scipy.__version__}, python {platform.python_version()}\n",
        HEADER,
    ]
    for i, args in enumerate(cases_):
        if i % 200 == 0:
            print(name, i, "/", len(cases_), flush=True)
        out.append(row(args))
    return "".join(out)


def parse(line):
    cells = line.split(",")
    return tuple((float(cells[2 * i]), float(cells[2 * i + 1])) for i in range(3)), cells


def check(path):
    lines = path.read_text().splitlines()
    rows = [l for l in lines if not l.startswith("#")]
    assert rows, path
    for i, line in enumerate(rows):
        args, before = parse(line)
        after = row(args).rstrip("\n").split(",")
        assert before[:-1] == after[:-1], (path.name, i, "inputs or mathematics", before, after)
        old, new = before[-1], after[-1]
        assert (old == "") == (new == ""), (path.name, i, "SciPy presence")
        # A noted class has no parity assertion.
        if old and not before[-2]:
            u, v = float(old), float(new)
            assert (
                (math.isnan(u) and math.isnan(v))
                or u == v
                or abs(u - v) <= 1e-12 * max(abs(u), abs(v)) + 4 * TINY
            ), (path.name, i, "SciPy drift", u, v)
    print(path.name, len(rows), "rows recomputed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--only", choices=FILES)
    args = parser.parse_args()
    builders = dict(zip(FILES, (cases, special_cases, xsref_cases)))
    for name, build in builders.items():
        if args.only and args.only != name:
            continue
        path = DATA / name
        if args.check:
            check(path)
            # The committed arguments must be the ones this script asks for.
            have = [parse(l)[0] for l in path.read_text().splitlines() if not l.startswith("#")]
            if name != "gdtrib.csv":
                want = [tuple(pair(v) for v in c) for c in build()]
                assert repr(have) == repr(want), (name, "argument list")
        else:
            path.write_text(table(build(), name))


if __name__ == "__main__":
    main()
