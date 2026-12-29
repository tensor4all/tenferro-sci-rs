# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "python-flint==0.9.0"]
# ///
"""References around the f64 fast path of the incomplete beta functions (#384).

uv run scripts/gen_incomplete_beta_fast_path_reference.py [--check]

incomplete_beta_fast_path.csv: a, b, x, I_x(a, b), 1 - I_x(a, b).
incomplete_beta_fast_path_inverse.csv: a, b, t, the root x of I_x(a, b) = t as
the two f64 x and 1 - x, and the same for 1 - I_x(a, b) = t.

Every value is computed twice, by methods that share no code:

* Arb's incomplete beta function (python-flint), with a rigorous error bound;
* mpmath: the positive series I_x(a, b) = x^a (1-x)^b / (a B(a, b))
  sum_n (a+b)_n x^n / (a+1)_n (DLMF 8.17.8), or the mirrored one for x > 1/2.

The two must agree to 2^-100. A root is found by Newton steps with the mpmath
function and confirmed by Arb: the tail at the root must be t to 2^-90.
"""

import argparse
import datetime
import math
import multiprocessing
import os
from pathlib import Path
import platform

import flint
import mpmath as mp

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "crates/tsci-specials/tests/data"


def series_tails(a, b, x):
    """(I, 1 - I) by the positive series, for mpf arguments."""
    if x > 0.5:
        q, p = series_tails(b, a, 1 - x)
        return p, q
    term = total = mp.mpf(1)
    n = 0
    while term > mp.eps * total:
        term *= (a + b + n) * x / (a + 1 + n)
        total += term
        n += 1
    log = a * mp.log(x) + b * mp.log1p(-x) - mp.log(a)
    log += mp.loggamma(a + b) - mp.loggamma(a) - mp.loggamma(b)
    p = mp.exp(log) * total
    return p, 1 - p


def to_arb(v):
    """The mpf v exactly."""
    sign, man, exp, _ = v._mpf_
    return flint.arb(-man if sign else man) * flint.arb(2) ** exp


def arb_tails(a, b, x):
    """(I, 1 - I) as Arb balls, for mpf arguments."""
    a, b, x = map(to_arb, (a, b, x))
    if x > 0.5:
        q = (1 - x).beta_lower(b, a, regularized=True)
        return 1 - q, q
    p = x.beta_lower(a, b, regularized=True)
    return p, 1 - p


def agree(value, ball, bits):
    """Whether the mpf and the ball are the same number to a relative 2^-bits."""
    close = abs(to_arb(value) - ball) < abs(ball) * flint.arb(2) ** -bits
    return ball.rel_accuracy_bits() > bits and close


def forward(row):
    for bits in (300, 800, 1600, 3200):  # 1 - I loses the bits of a small tail
        flint.ctx.prec = bits
        with mp.workprec(bits):
            args = tuple(map(mp.mpf, row))
            values = series_tails(*args)
            if all(agree(v, ball, 100) for v, ball in zip(values, arb_tails(*args))):
                return tuple(map(float, values))
    raise RuntimeError(f"the two methods disagree: {row}")


def root(a, b, t, upper):
    """(x, 1 - x) with tail `upper` of I_x(a, b) equal to t."""
    if a == b and t == 0.5:
        return t, t  # by symmetry; rounding would decide the comparison below
    if upper == (series_tails(a, b, mp.mpf(0.5))[upper] > t):
        # x > 1/2: solve for 1 - x, whose digits x cannot hold.
        y, x = root(b, a, t, not upper)
        return x, y
    lo, hi = mp.mpf(-710), -mp.log(2)
    for _ in range(18):
        mid = (lo + hi) / 2
        if (series_tails(a, b, mp.exp(mid))[upper] > t) == upper:
            lo = mid
        else:
            hi = mid
    u = (lo + hi) / 2
    ln_beta = mp.loggamma(a) + mp.loggamma(b) - mp.loggamma(a + b)
    for _ in range(20):
        # Newton's method for the logarithm of the tail in u = ln x.
        x = mp.exp(u)
        value = series_tails(a, b, x)[upper]
        slope = mp.exp(a * u + (b - 1) * mp.log1p(-x) - ln_beta) / value
        step = mp.log(value / t) / slope
        u = u + step if upper else u - step
        if abs(step) < mp.mpf(2) ** -110:
            x = mp.exp(u)
            if not agree(t, arb_tails(a, b, x)[upper], 90):
                break
            return x, 1 - x
    raise RuntimeError(f"no root: {a}, {b}, {t}, {upper}")


def inverse(row):
    flint.ctx.prec = bits = 320 - int(math.log2(min(row[2], 1 - row[2])))
    with mp.workprec(bits):
        a, b, t = map(mp.mpf, row)
        return tuple(float(v) for upper in (False, True) for v in root(a, b, t, upper))


def neighbours(v):
    return [math.nextafter(v, 0), v, math.nextafter(v, math.inf)]


# Both sides of the limits of the accepted shapes and of the comparisons with 1.
EDGES = neighbours(0.25) + neighbours(1.0) + neighbours(1000.0)
ORDINARY = [0.3, 0.5, 0.93, 1.5, 2.0, 3.0, 6.5, 11.0, 40.0, 150.5, 420.0, 990.0]


def shape_pairs():
    pairs = [(a, b) for i, a in enumerate(EDGES) for b in ORDINARY[i % 3 :: 3]]
    pairs += [(b, a) for a, b in pairs]
    pairs += [(a, b) for a in ORDINARY for b in ORDINARY]
    pairs += [(a, b) for a in EDGES[::4] for b in EDGES[::4]]
    return list(dict.fromkeys(pairs))


def abscissae(a, b):
    """x by regime: the mean, the change of side of the fraction (a - (a+b) x = 0
    and +-1/2), both flanks, the ends."""
    mean = a / (a + b)
    sigma = math.sqrt(mean * (1 - mean) / (a + b + 1))
    xs = neighbours(mean)
    for offset in (-0.5, 0.5):
        xs += neighbours((a + offset) / (a + b))
    xs += [mean + s * sigma for s in (-20, -5, -2, -0.7, 0.8, 2.5, 6, 18)]
    xs += [mean * f for f in (1e-250, 1e-40, 1e-9, 1e-2)]
    xs += [1 - (1 - mean) * f for f in (1e-12, 1e-5, 0.02)]
    xs += [0.25, 0.5, 0.75, math.nextafter(1.0, 0)]
    return [x for x in xs if 0 < x < 1]


def forward_rows():
    rows = []
    for i, (a, b) in enumerate(shape_pairs()):
        xs = abscissae(a, b)
        rows += [(a, b, x) for x in xs[i % 3 :: 3]]
    # Tails around the 1e-280 below which the general algorithm is used, and below
    # the normal range.
    for a, b in [(0.7, 900.0), (3.0, 5.0), (150.5, 2.0), (420.0, 420.0), (990.0, 0.3)]:
        for power in (-279, -281, -307, -315, -322):
            x = float(mp.exp((power * mp.log(10) + mp.log(a) + mp.log(mp.beta(a, b))) / a))
            rows += [(a, b, x), (b, a, 1 - x)]
    return [r for r in dict.fromkeys(rows) if 0 < r[2] < 1]


def inverse_rows():
    targets = [1e-290, 1e-279, 1e-100, 1e-20, 1e-5, 0.02, 0.2, *neighbours(0.5), 0.7, 0.99, 1 - 1e-12]
    rows = []
    for i, (a, b) in enumerate(shape_pairs()):
        for t in targets[i % 5 :: 5]:
            if -math.log(t) > 680 * min(a, b):
                continue  # one of the two roots, or its complement, underflows
            rows.append((a, b, t))
    return rows


def generate():
    with multiprocessing.Pool(min(4, os.cpu_count() or 1)) as pool:
        rows = forward_rows()
        first = [r + v for r, v in zip(rows, pool.map(forward, rows, chunksize=16))]
        rows = inverse_rows()
        second = [
            r + v for r, v in zip(rows, pool.map(inverse, rows, chunksize=4))
        ]
    return {
        "incomplete_beta_fast_path.csv": ("a,b,x,lower,upper", first),
        "incomplete_beta_fast_path_inverse.csv": (
            "a,b,t,lower_x,lower_1mx,upper_x,upper_1mx",
            second,
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name, (columns, rows) in generate().items():
        path = DATA / name
        lines = [",".join(map(repr, row)) for row in rows]
        if args.check:
            have = [l for l in path.read_text().splitlines() if not l.startswith("#")]
            if have != lines:
                raise SystemExit(f"{name} is out of date")
            print(f"{name} is up to date ({len(lines)} rows)")
            continue
        header = [
            f"# generated by scripts/{Path(__file__).name} on {datetime.date.today()}",
            f"# mpmath {mp.__version__}, python-flint {flint.__version__}, python {platform.python_version()};"
            " both agree to 2^-100",
            f"# columns: {columns}",
        ]
        path.write_text("\n".join(header + lines) + "\n")
        print(f"wrote {len(lines)} rows to {name}")


if __name__ == "__main__":
    main()
