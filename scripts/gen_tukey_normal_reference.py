# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "scipy==1.16.3"]
# ///
"""References for tklmbda, nrdtrimn and nrdtrisd (#98, SciPy 1.16.3 names and argument order).

uv run scripts/gen_tukey_normal_reference.py [--check]

Every value is computed at two working precisions, which must agree.

* tklmbda(x, lmbda): for x < 0 the root p < 1/2 of ((1-p)^l - p^l)/l = -x, by bisection in
  ln p; F(x) = 1 - F(-x). Confirmed with the quantile (p^l - (1-p)^l)/l evaluated as written,
  at 700 digits: its values at p (1 -+ 1e-25) enclose -x.
* nrdtrimn, nrdtrisd: x - std z and (x - mn)/z with z the root of Phi(z) = p, by Newton on the
  logarithm of the smaller tail; confirmed with mpmath's ncdf.

kappa is the condition number used by the error bound of the Rust test, see its header.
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

DATA = Path(__file__).resolve().parents[1] / "crates/tsci-specials/tests/data/tukey_normal.csv"
DIGITS = (60, 90)
CHECK_DIGITS = 700
TINY = 5e-324


def log1p(z):
    with mp.extraprec(max(0, -mp.mag(z)) + 10):
        return mp.log(1 + z)


# tklmbda


def quantile_drop(u, lam):
    """-Q(e^u) = ((1-p)^l - p^l)/l, without cancellation."""
    b = log1p(-mp.exp(u))
    s = u - b
    if lam == 0:
        return -s
    return mp.exp(lam * b) * (-mp.expm1(lam * s)) / lam


def smaller_tail(y, lam):
    """The p in [0, 1/2] with -Q(p) = y > 0; 0 if it is below half the smallest subnormal."""
    lo = -1075 * mp.log(2)
    hi = -mp.log(2)
    if quantile_drop(lo, lam) <= y:
        return mp.mpf(0)
    for _ in range(140):
        mid = (lo + hi) / 2
        if quantile_drop(mid, lam) > y:
            lo = mid
        else:
            hi = mid
    return mp.exp((lo + hi) / 2)


def quantile(p, lam):
    """The quantile as it is written."""
    if lam == 0:
        return mp.log(p / (1 - p))
    return (mp.power(p, lam) - mp.power(1 - p, lam)) / lam


def tklmbda_reference(x, lam):
    """(F, smaller tail, kappa)."""
    y, lm = mp.mpf(abs(x)), mp.mpf(lam)
    with mp.workdps(CHECK_DIGITS):
        t = 1 - lm * y
    if x == 0:
        return mp.mpf("0.5"), mp.mpf("0.5"), mp.mpf(0)
    if lam > 0 and t <= 0:
        p, kappa = mp.mpf(0), mp.mpf(0)
    else:
        p = smaller_tail(y, lm)
        if p == 0:
            kappa = mp.mpf(0)
        else:
            q = 1 - p
            drop = p * (mp.power(q, lm - 1) + mp.power(p, lm - 1))
            kappa = t / (lm * drop) if lam > 0 and lm * y > 0.5 else y / drop
    return (p if x < 0 else 1 - p), p, kappa


def confirm_tklmbda(x, lam, p):
    with mp.workdps(CHECK_DIGITS):
        y, lm, d = mp.mpf(abs(x)), mp.mpf(lam), mp.mpf("1e-25")
        if x == 0:
            return
        if p == 0:
            small = mp.mpf(2) ** -1075
            assert (lm > 0 and lm * y >= 1) or -quantile(small, lm) <= y, (x, lam, "not zero")
            return
        # At p -> 1/2 (huge abs(lmbda)) p (1 + d) passes 1/2, where the quantile is positive.
        assert -quantile(p * (1 - d), lm) > y, (x, lam, "left")
        assert -quantile(p * (1 + d), lm) < y, (x, lam, "right")


# normal parameters


def normal_quantile(p):
    """z with Phi(z) = p, 0 < p < 1."""
    p = mp.mpf(p)
    if p == 0.5:
        return mp.mpf(0)
    tail = min(p, 1 - p)
    z = -mp.sqrt(-2 * mp.log(tail)) if tail < 0.3 else (tail - 0.5) * mp.sqrt(2 * mp.pi)
    target = mp.log(tail)
    for _ in range(200):
        cdf = mp.erfc(-z / mp.sqrt(2)) / 2
        step = (mp.log(cdf) - target) * cdf / mp.npdf(z)
        z -= step
        if abs(step) < abs(z) * mp.mpf(10) ** (5 - mp.mp.dps):
            break
    else:
        raise AssertionError(("Newton", p))
    assert abs(mp.ncdf(z) / tail - 1) < mp.mpf(10) ** (10 - mp.mp.dps), ("ncdf", p)
    return z if p < 0.5 else -z


def nrdtrimn_reference(p, std, x):
    """(mean, std abs(z), kappa)."""
    z = normal_quantile(p)
    scale = mp.mpf(std) * abs(z)
    mean = mp.mpf(x) - mp.mpf(std) * z
    return mean, scale, (scale / abs(mean) if mean else mp.inf)


def nrdtrisd_reference(mn, p, x):
    z = normal_quantile(p)
    d = mp.mpf(x) - mp.mpf(mn)
    if z == 0:
        sd = mp.inf if d else mp.nan
    elif d == 0 or (d > 0) != (z > 0):
        sd = mp.nan
    else:
        sd = d / z
    return sd, abs(sd), mp.mpf(1)


# cases


def cases():
    out = []
    seen = set()

    def add(name, *args):
        args = tuple(float(a) for a in args)
        if all(math.isfinite(a) for a in args) and (name, args) not in seen:
            seen.add((name, args))
            out.append((name, args))

    lambdas = [-1e300, -1e10, -1000, -100, -25, -10, -2, -1.5, -1, -0.5, -0.1, -1e-3, -1e-8,
               -1e-100, -5e-324, 0, 5e-324, 1e-100, 1e-8, math.nextafter(1e-4, 0), 1e-4,
               math.nextafter(1e-4, 1), 1e-3, 0.1, 0.14, 0.5, 1, 1.5, 2, 3, 5, 8, 25, 100, 1000,
               1e8, 1e300, 1e308]
    probabilities = ["1e-320", "1e-300", "1e-100", "1e-20", "1e-8", "0.01", "0.2", "0.45",
                     "0.4999999999"]
    fixed = [1e300, 1e10, 50, 3, 1, 1e-10, 1e-300, 5e-324]
    for lam in lambdas:
        xs = list(fixed)
        with mp.workdps(CHECK_DIGITS):
            for p in probabilities:
                y = float(mp.nstr(-quantile(mp.mpf(p), mp.mpf(lam)), 25))
                if 0 < y < math.inf:
                    xs.append(y)
        if lam > 0 and math.isfinite(1 / lam):
            e = 1 / lam
            xs += [e, math.nextafter(e, 0), math.nextafter(e, math.inf), e * (1 - 1e-10),
                   e * 0.75, e * 0.5000001, e * 0.4999999, e * 0.1]
        for i, y in enumerate(xs):
            add("tklmbda", -y, lam)
            if i % 3 == 0:
                add("tklmbda", y, lam)
    # Huge x at a negative lmbda, where p^lmbda overflows although p^lmbda / abs(lmbda) does
    # not (x above f64::MAX / abs(lmbda)); and lmbda in -1025 .. -1100, where that happens
    # next to p = 1/2.
    largest = sys.float_info.max
    for lam in (-1.0000001, -1.1, -1.5, -2, -3, -10, -100, -500, -1000, -1025, -1033, -1050,
                -1075, -1100):
        edge = largest / -lam
        for y in (1e306, 1e307, 3e307, 1e308, 1.5e308, 1.7e308, largest, edge * 0.999,
                  edge * (1 - 1e-12), math.nextafter(edge, 0), edge, math.nextafter(edge, math.inf),
                  edge * (1 + 1e-12), edge * 1.001):
            add("tklmbda", -y, lam)
    # Both sides of the other switches: lmbda = 1, lmbda abs(x) = 1e-290 and 1/2, and
    # abs(lmbda ln(p/(1-p))) = 1e-17.
    for lam in (math.nextafter(1, 0), 1.0, math.nextafter(1, 2)):
        for y in (1e-300, 0.1, 0.4999, 0.5001, 0.9):
            add("tklmbda", -y, lam)
    for lam in (1.0, 2.0, 1000.0, 1e20, 1e100, 1e250):
        for f in (0.5, 0.999999, 1.000001, 2.0):
            add("tklmbda", -f * 1e-290 / lam, lam)
    for lam in (0.3, 1.0, 7.0, 1e5):
        for f in (0.999999, 1.0, 1.000001):
            add("tklmbda", -f * 0.5 / lam, lam)
    for lam in (-1e-18, 1e-18, -3e-19, 3e-19):
        for f in (0.999, 1.001):
            y = f * 1e-17 / abs(lam)
            add("tklmbda", -y, lam)
    add("tklmbda", 0, -3)
    add("tklmbda", 0, 1e300)
    rng = random.Random(98)
    for i in range(300):
        lam = rng.choice((-1, 1)) * 10 ** rng.uniform(-6, 3)
        lam = float(f"{lam:.6g}")
        p = 10 ** rng.uniform(-300, math.log10(0.5)) if i % 2 else rng.uniform(0, 0.5)
        with mp.workdps(CHECK_DIGITS):
            y = float(mp.nstr(-quantile(mp.mpf(p), mp.mpf(lam)), 6))
        if 0 < y < math.inf:
            add("tklmbda", rng.choice((-1, 1)) * y, lam)

    ps = [5e-324, 1e-320, 1e-300, 1e-100, math.exp(-32), 1e-20, 1e-8, 0.01,
          math.nextafter(math.exp(-2), 0), math.nextafter(math.exp(-2), 1), 0.25,
          0.4999999999, math.nextafter(0.5, 0), 0.5, math.nextafter(0.5, 1), 0.6,
          1 - math.exp(-2), 0.975, 1 - 1e-8, 1 - 2**-53]
    for p in ps:
        for std, x in ((5e-324, 0), (1e-300, 1e-300), (1e-3, 1), (1, 0), (2, -1e10),
                       (1e3, 1e300), (1e300, 1), (1e308, -1e308), (1.7e308, 1.7e308),
                       (1, 1), (3, 7.5)):
            add("nrdtrimn", p, std, x)
        if p != 0.5:
            # x next to std z, where the mean cancels.
            with mp.workdps(40):
                z = float(mp.nstr(normal_quantile(p), 25))
            for std in (1.0, 3.7):
                for x in (std * z, std * z * (1 + 1e-9)):
                    add("nrdtrimn", p, std, x)
        for mn, x in ((0, 1), (0, -1), (5, 3), (3, 5), (1e10, 1e10 + 0.001), (0, 5e-324),
                      (0, -5e-324), (0, 1e-300), (0, 1e300), (0, -1.7e308), (-1e308, 1e308),
                      (1e308, -1e308), (1, 1)):
            add("nrdtrisd", mn, p, x)
    for _ in range(80):
        p = rng.uniform(0, 1) if rng.random() < 0.5 else 10 ** rng.uniform(-300, 0)
        x, m, s = rng.gauss(0, 10), rng.gauss(0, 10), 10 ** rng.uniform(-5, 5)
        add("nrdtrimn", p, s, x)
        add("nrdtrisd", m, p, x)
    return out


REFERENCES = {
    "tklmbda": tklmbda_reference,
    "nrdtrimn": nrdtrimn_reference,
    "nrdtrisd": nrdtrisd_reference,
}


def cell(v):
    if mp.isnan(v):
        return "nan"
    if mp.isinf(v):
        return "inf" if v > 0 else "-inf"
    return mp.nstr(v, 20)


def row(case):
    name, args = case
    values = []
    for digits in DIGITS:
        with mp.workdps(digits):
            values.append(REFERENCES[name](*args))
    with mp.workdps(DIGITS[0]):
        # A kappa only scales a bound, so it is not compared.
        for a, b in list(zip(*values))[:2]:
            same = (mp.isnan(a) and mp.isnan(b)) or a == b
            assert same or abs(a - b) <= mp.mpf("1e-25") * abs(b), (name, args, a, b)
    ref, small, kappa = values[1]
    if name == "tklmbda":
        confirm_tklmbda(args[0], args[1], small)
    with sc.errstate(all="ignore"):
        scipy_value = float(getattr(sc, name)(*args))
    with mp.workdps(DIGITS[1]):
        text = [repr(a) for a in args] + [""] * (3 - len(args))
        text += [cell(ref), cell(small), mp.nstr(kappa, 4), repr(scipy_value)]
    return ",".join([name] + text)


def render():
    lines = [
        "# tklmbda, nrdtrimn, nrdtrisd references; written by scripts/gen_tukey_normal_reference.py",
        f"# mpmath {mp.__version__}, SciPy {scipy.__version__}, Python {platform.python_version()}, "
        f"{datetime.date.today().isoformat()}; working precisions {DIGITS[0]} and {DIGITS[1]} digits",
        "# name,a,b,c,value,smaller tail or scale,kappa,scipy",
    ]
    with multiprocessing.Pool(min(4, os.cpu_count() or 1)) as pool:
        lines += pool.map(row, cases(), chunksize=4)
    return "\n".join(lines) + "\n"


def same_number(a, b):
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    # SciPy's last digits differ between hosts; its tklmbda bisection stops at a width of 1e-14.
    return a == b or abs(a - b) <= max(1e-9 * max(abs(a), abs(b)), 3e-14)


def check_file(text):
    old = DATA.read_text().splitlines()
    new = text.splitlines()
    assert len(old) == len(new), f"row count {len(old)} != {len(new)}"
    for a, b in zip(old, new):
        if a.startswith("#"):
            continue
        u, v = a.split(","), b.split(",")
        assert u[:7] == v[:7] and same_number(u[7], v[7]), f"stale reference:\n{a}\n{b}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    text = render()
    if opts.check:
        check_file(text)
        print("tklmbda/nrdtr references are up to date")
    else:
        DATA.write_text(text)


if __name__ == "__main__":
    main()
