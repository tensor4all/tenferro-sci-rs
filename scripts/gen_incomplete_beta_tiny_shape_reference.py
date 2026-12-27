# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0"]
# ///
"""Incomplete beta inverses at a tiny shape (#319) and at two small ones (#322).

uv run scripts/gen_incomplete_beta_tiny_shape_reference.py [--check]

Each row holds a, b, q (Df64 pairs) and the root x of 1 - I_x(a, b) = q as the
pairs x and 1 - x. So x = betainccinv(a, b, q) and 1 - x = betaincinv(b, a, q).

The root is found with the full DLMF 8.17.7 series of I_x(a, b), or of
I_{1-x}(b, a) for x > 1/2, at a working precision that holds 1 - I_x without
cancellation. The small-shape limit used by the Rust code is not used here.
Every root is computed at two precisions, which must agree.
"""

import argparse
import datetime
import math
import multiprocessing
import os
from pathlib import Path
import platform

import mpmath as mp

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "crates/tsci-specials/tests/data"


def series(a, b, x):
    """sum_{n>=0} a (1-b)_n x^n / (n! (a+n))."""
    term = total = mp.mpf(1)
    n = 0
    while True:
        n += 1
        term *= (n - b) * x / n
        add = a * term / (a + n)
        total += add
        if abs(add) <= mp.eps * abs(total):
            return total
        if n > 20000:
            raise RuntimeError("series did not converge")


def log_beta(a, b):
    return mp.loggamma(a) + mp.loggamma(b) - mp.loggamma(a + b)


def tail(a, b, lb, w, upper_half):
    """1 - I_x(a, b) and its derivative in ln w; w = 1 - x if upper_half, else x."""
    if upper_half:
        value = mp.exp(b * mp.log(w) - mp.log(b) - lb) * series(b, a, w)
        slope = mp.exp(b * mp.log(w) + (a - 1) * mp.log1p(-w) - lb)
    else:
        value = 1 - mp.exp(a * mp.log(w) - mp.log(a) - lb) * series(a, b, w)
        slope = -mp.exp(a * mp.log(w) + (b - 1) * mp.log1p(-w) - lb)
    return value, slope


def root(a, b, q, start=None):
    """(x, 1 - x) by bisection in ln w (or from the pair start), then Newton."""
    lb = log_beta(a, b)
    if b > 1000:
        # cases() takes these roots at b x <= 0.9; the series alternates with
        # terms (b x)^n/n! and is not usable at x = 1/2.
        upper_half = False
        lo, hi = mp.mpf(-2000), -mp.log(b)
    else:
        upper_half = q < tail(a, b, lb, mp.mpf(1) / 2, False)[0]
        lo, hi = mp.mpf(-2000), -mp.log(2)

    def sign(z):
        v = tail(a, b, lb, mp.exp(z), upper_half)[0] - q
        return v if upper_half else -v

    if sign(lo) >= 0:
        w = mp.mpf(0)
    else:
        if start is None:
            for _ in range(24):
                mid = (lo + hi) / 2
                if sign(mid) < 0:
                    lo = mid
                else:
                    hi = mid
            z = (lo + hi) / 2
        else:
            # The Newton steps below still have to converge at this precision.
            z = mp.log(min(start)) + mp.mpf(2) ** -30
        for _ in range(12):
            value, slope = tail(a, b, lb, mp.exp(z), upper_half)
            step = (value - q) / slope
            z -= step
            if abs(step) < mp.mpf(2) ** -200:
                break
        else:
            raise RuntimeError(f"no convergence: {a}, {b}, {q}")
        w = mp.exp(z)
    # 1 - w holds w in its low word, down to the smallest subnormal.
    with mp.workprec(mp.mp.prec + 1100):
        return (1 - w, w) if upper_half else (w, 1 - w)


def dd(v):
    hi = float(v)
    return hi, float(v - hi) + 0.0  # no negative zero


def exact(p):
    return mp.mpf(p[0]) + mp.mpf(p[1])


def reference(a, b, q):
    prev = None
    for bits in (320, 700):
        # Cancellation: 1 - I_x = q, its sensitivity 1/b to q, and the
        # alternating series, whose terms are at most (1+x)^b; for a large b,
        # the log-gamma difference of shapes b and a+b.
        extra = int(-math.log2(min(a[0], q[0])) + min(b[0], 400) + 2 * abs(math.log2(b[0])))
        # A q next to one is 1 - p for a possibly tiny p.
        extra += int(-math.log2((1 - q[0]) - q[1]))
        with mp.workprec(bits + extra):
            got = root(exact(a), exact(b), exact(q), prev)
            if prev is not None:
                for u, v in zip(prev, got):
                    # Relative to the nearer endpoint, so 1 - w is covered by w.
                    assert abs(u - v) <= abs(v) * mp.mpf(2) ** -180, (a, b, q)
                with mp.workprec(mp.mp.prec + 1100):
                    return dd(got[0]) + dd(got[1])
            prev = got


def cases():
    # Reported in #319: NaN on main, in Df64 and in f64.
    rows = [
        ((8.096680816089916e-137, 0.0), (1.428224454928902e-2, 0.0), (1.0638307728096287e-134, 0.0)),
        ((1.1369999999999996e-220, 0.0), (1.5, 0.0), (4.206899999999999e-218, 0.0)),
        ((1.1369999999999996e-140, 0.0), (0.0143, 0.0), (1.4894699999999995e-140, 0.0)),
        ((2.6927634428222236e-245, 0.0), (0.08013109007626659, 0.0), (1.1467373255644393e-246, 0.0)),
    ]
    # Review of #323: both shapes near the smallest subnormal, where q/a
    # overflows, and a second shape so large that b q/a overflows.
    for a, b, q in [
        (1e-310, 1e-310, 0.25),
        (1e-310, 1e-310, 0.4999),
        (1e-320, 5e-324, 0.4),
        (5e-324, 1e-320, 0.4),
        (5e-324, 1e-320, 1e-4),
        (3e-310, 1e-300, 1e-9),
        (1e-300, 3e-310, 0.3),
    ]:
        rows.append(((a, 0.0), (b, 0.0), (q, 0.0)))
    with mp.workprec(6000):
        for a in (5e-324, 1e-150, 1e-40):
            for b in (1e10, 1e200, 1.5e308):
                for y in ("0.9", "0.01", "1e-12", "1e-90"):
                    ma, mb = mp.mpf(a), mp.mpf(b)
                    x = mp.mpf(y) / mb
                    q = tail(ma, mb, log_beta(ma, mb), x, False)[0]
                    if float(q) > 0:
                        rows.append(((a, 0.0), (b, 0.0), (float(q), 0.0)))
    shapes = [5e-324, 3.3e-310, 1.7e-300, 1.137e-220, 8.1e-137, 2.3e-60, 9.9e-36, 1.1e-35]
    others = [3e-20, 1e-5, 0.0143, 0.5, 1.5, 2.0, 7.0, 300.0]
    roots = ["1e-300", "1e-100", "2e-27", "1e-3", "0.3", "0.499999", "0.500001", "0.9"]
    with mp.workprec(2000):
        for i, a in enumerate(shapes):
            for j, b in enumerate(others):
                # Half of the roots for each pair, all of them over the grid.
                for x in roots[(i + j) % 2 :: 2]:
                    x = mp.mpf(x)
                    big = x > 0.5
                    ma, mb = mp.mpf(a), mp.mpf(b)
                    q = tail(ma, mb, log_beta(ma, mb), 1 - x if big else x, big)[0]
                    hi, lo = dd(q)
                    if hi == 0:
                        continue
                    row = ((a, 0.0), (b, 0.0), (hi, 0.0))
                    if row not in rows:
                        rows.append(row)
                    if lo != 0 and a > 1e-250:
                        rows.append(((a, a * 2.0**-60), (b, -b * 2.0**-60), (hi, lo)))
    return rows


def small_cases():
    """#322: both shapes below 0.25, and both sides of that switch; also around 0.1."""
    switch = [math.nextafter(0.25, 0), 0.25, math.nextafter(0.25, 1)]
    tenth = [math.nextafter(0.1, 0), 0.1, math.nextafter(0.1, 1)]
    edge = switch + tenth
    small = [1.1e-35, 1e-20, 1e-8, 1e-3, 0.03]
    others = [1e-30, 1e-15, 1e-6, 1e-3, 0.0143, 0.06]
    pairs = [(a, b) for a in small for b in others]
    pairs += [(a, b) for e in (switch, tenth) for a in e for b in e]
    pairs += [(a, b) for a in edge for b in (1e-15, 1e-3, 0.06, 0.3)]
    pairs += [(a, b) for a in (1e-20, 1e-3, 0.06, 0.3) for b in edge]
    roots = ["1e-300", "1e-100", "2e-27", "1e-3", "0.3", "0.499999", "0.500001", "0.9", "0.999999"]
    # 1.03 of the documented Df64 bound before the switch was put at 0.25.
    rows = [
        ((1.2120256456509079e-29, 0.0), (0.10143633084654122, 0.0), (9.244286276902704e-29, 0.0))
    ]
    with mp.workprec(2000):
        for i, (a, b) in enumerate(pairs):
            # All roots with both shapes at an edge, a third of them elsewhere.
            step = 1 if a in edge and b in edge else 3
            for x in roots[i % step :: step]:
                ma, mb, x = mp.mpf(a), mp.mpf(b), mp.mpf(x)
                big = x > 0.5
                hi, lo = dd(tail(ma, mb, log_beta(ma, mb), 1 - x if big else x, big)[0])
                if 0 < hi < 1 and ((a, 0.0), (b, 0.0), (hi, 0.0)) not in rows:
                    rows.append(((a, 0.0), (b, 0.0), (hi, 0.0)))
                if hi < 1 or lo < 0:
                    rows.append(((a, a * 2.0**-60), (b, -b * 2.0**-60), (hi, lo)))
                    rows.append(((a, -a * 2.0**-60), (b, b * 2.0**-60), (hi, lo)))
    return rows


def render(rows):
    with multiprocessing.Pool(min(4, os.cpu_count() or 1)) as pool:
        references = pool.starmap(reference, rows, chunksize=8)
    return [
        ",".join(repr(v) for v in (*a, *b, *q, *ref))
        for (a, b, q), ref in zip(rows, references)
    ]


FILES = {
    "incomplete_beta_tiny_shape.csv": cases,
    "incomplete_beta_small_shapes.csv": small_cases,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--only", choices=FILES)
    args = parser.parse_args()
    for name, rows in FILES.items():
        if args.only and name != args.only:
            continue
        lines, path = render(rows()), DATA / name
        if args.check:
            have = [l for l in path.read_text().splitlines() if not l.startswith("#")]
            if have != lines:
                raise SystemExit(f"{name} is out of date")
            print(f"{name} is up to date ({len(lines)} rows)")
            continue
        header = [
            f"# generated by scripts/{Path(__file__).name} on {datetime.date.today()}",
            f"# mpmath {mp.__version__}, python {platform.python_version()}; two precisions >= 320/700 bits",
            "# columns: a_hi,a_lo,b_hi,b_lo,q_hi,q_lo,x_hi,x_lo,xc_hi,xc_lo (x = betainccinv(a,b,q), xc = 1 - x)",
        ]
        path.write_text("\n".join(header + lines) + "\n")
        print(f"wrote {len(lines)} rows to {name}")


if __name__ == "__main__":
    main()
