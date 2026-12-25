# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mpmath==1.3.0"]
# ///
"""Generate and check `crates/tsci-specials/tests/data/zeta_half_integers.csv`,
references for `zeta(s, q)` with `q < 0` at and near the half-integers, where
the terms of an odd `s` cancel (tensor4all/tenferro-sci-rs#318).

    uv run scripts/gen_zeta_half_integers.py          # write the table
    uv run scripts/gen_zeta_half_integers.py --check  # compare with the committed one

Every `q` is a double-double `hi + lo` (`f64` rows have `lo = 0`). A reference
is the direct sum of the terms with `q + k < 0` plus `mpmath.zeta` of the first
positive argument, at two precisions that carry the cancellation and the size of
the value, and is compared with the reflection
`zeta(s, r) + (-1)^s (zeta(s, v) - zeta(s, 1 - q))`, `r = q - floor(q)`,
`v = 1 - r` (DLMF 25.11.1).

The tolerance was fixed before the Rust code ran. With `F = zeta(s, 1 - q)`,

    |error| <= (s + 16) eps (|zeta(s, q)| + 2 F),

`eps = 2^-52` (`f64`) or `2^-104` (`Df64`): each power carries at most about `s`
rounding errors (`s / 2` from its base and `s / 2` from the power itself), and
the only subtraction left after pairing the terms is between the pairs and `F`.
`F` is far below `|q d zeta / dq| = |q| s zeta(s + 1, q)`, so the bound is inside
the one the condition number with respect to `q` allows. It is stored divided by
`|zeta(s, q)|`; near a zero of `zeta` in `q` it is therefore large.

Columns: type, s, q_hi, q_lo, ref_hi, ref_lo, tol.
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

sys.set_int_max_str_digits(0)

DEST = Path(__file__).resolve().parent.parent / "crates/tsci-specials/tests/data/zeta_half_integers.csv"
MAX = sys.float_info.max
EPS = {"f64": mpf(2) ** -52, "df64": mpf(2) ** -104}

rows = []
problems = []
cache = {}


def to_dd(v):
    """The double-double nearest the mpf `v`, as a normalised pair."""
    if abs(v) > mpf(MAX):
        return (math.inf if v > 0 else -math.inf, 0.0)
    if abs(v) < mpf(2) ** -1022:
        # mpmath rounds to 53 bits before the subnormal rounding: go through
        # the exact rational instead.
        sign, man, exp, _ = v._mpf_
        q = Fraction(int(man)) * Fraction(2) ** int(exp)
        return (float(-q if sign else q), 0.0)
    hi = float(v)
    lo = float(v - mpf(hi))
    total = hi + lo
    return (total, lo - (total - hi))


def hurwitz(s, a, floor):
    """zeta(s, a) for a > 0. For `s >= 100`, where `mpmath.zeta` takes seconds
    at thousands of digits, the terms are summed until they fall below `floor`,
    with the first two terms of the Euler-Maclaurin tail (DLMF 25.11.5)."""
    if s < 100:
        return mp.zeta(s, a)
    total = mpf(0)
    while True:
        term = a ** -s
        if term < floor:
            return total + term * (a / (s - 1) + mpf(1) / 2)
        total += term
        a += 1


def value(s, hi, lo, dps):
    """zeta(s, hi + lo), its reflection, and F = zeta(s, 1 - q), at `dps` digits."""
    with mp.workdps(dps):
        q = mpf(hi) + mpf(lo)
        n = int(mp.ceil(-q))
        # Far below the value, which is at least about (1 - q)^-s.
        floor = (2 - q) ** -s * mpf(10) ** -45
        direct = mp.fsum((q + i) ** -s for i in range(n)) + hurwitz(s, q + n, floor)
        r = q - mp.floor(q)
        far = hurwitz(s, 1 - q, floor)
        other = hurwitz(s, r, floor) + (-1) ** s * (hurwitz(s, 1 - r, floor) - far)
        return direct, other, far


def reference(s, hi, lo):
    key = (s, hi, lo)
    if key not in cache:
        digits = 90 + int(s * (math.log10(abs(hi) + 2) + 0.35))
        first, other, far = value(s, hi, lo, digits)
        second, _, _ = value(s, hi, lo, digits + 40)
        with mp.workdps(digits):
            for name, x in (("precisions", second), ("formulas", other)):
                if abs(x - first) > mpf(10) ** -34 * abs(first):
                    problems.append(f"{name} disagree for zeta({s}, {hi!r} + {lo!r})")
        cache[key] = (first, far)
    return cache[key]


def add(kind, s, hi, lo=0.0):
    v, far = reference(s, hi, lo)
    ref = to_dd(v)
    with mp.workdps(40):
        tol = float((s + 16) * EPS[kind] * (abs(v) + 2 * far) / abs(v))
    rows.append(",".join([kind, str(s), repr(hi), repr(lo), repr(ref[0]), repr(ref[1]), repr(tol)]))


def both(s, q):
    add("f64", s, q)
    add("df64", s, q)


def steps(x, n):
    """`x` moved by `n` doubles."""
    for _ in range(abs(n)):
        x = math.nextafter(x, math.copysign(math.inf, n))
    return x


def near(n, offsets):
    """Arguments around -n - 1/2; an offset is a number of doubles (int) or a
    distance (float)."""
    centre = -n - 0.5
    return [steps(centre, d) if isinstance(d, int) else centre + d for d in offsets]


def generate():
    full = [0, 1, -1, 8, -8, 1e-16, -1e-16, 1e-12, -1e-12, 1e-8, -1e-8, 1e-4, -1e-4, 0.004, -0.004, 0.05, -0.05, 0.1, -0.1]
    short = [0, 1, -1, 1e-12, -1e-4, 0.004, 0.1]
    # The switch at a distance of 1/8, and beyond it the direct sum.
    edge = [steps(0.125, -1), 0.125, steps(0.125, 1), -steps(0.125, -1), -0.125, -steps(0.125, 1), 0.13, -0.13, 0.2, -0.2, 0.3, -0.3]
    for s in [3, 13]:
        for n in [0, 53, 1023]:
            for q in near(n, full):
                both(s, q)
        for n in [1, 10, 177, 511, 1022]:
            for q in near(n, short):
                both(s, q)
        for n in [0, 1, 53, 1023]:
            for q in near(n, edge):
                both(s, q)
    for s in [5, 7, 31]:
        for n in [0, 10, 177]:
            for q in near(n, short):
                both(s, q)
    for s, n in [(101, 0), (101, 10), (101, 177), (1031, 0), (1031, 1), (1031, 10), (2001, 0), (2001, 10)]:
        for q in near(n, [0, 1, -1, 1e-4, -0.1, 0.13, -0.13]):
            both(s, q)
    # Values far below the smallest double.
    for s, q in [(2001, -1000.5), (2001, -1023.5), (1031, -177.5)]:
        both(s, q)
    # Across the switch at q = -1024.
    for s in [3, 13]:
        for q in near(1024, short) + near(1023, short):
            both(s, q)
    # The zero of zeta in q next to each centre, where the condition is largest.
    for s in [3, 5, 13]:
        for n in [0, 10, 1023]:
            with mp.workdps(60):
                t = mp.findroot(
                    lambda t: mp.zeta(s, mpf("0.5") + t) - mp.zeta(s, mpf("0.5") - t) + mp.zeta(s, n + mpf("1.5") - t),
                    mpf(2) ** -(s + 2),
                )
                hi = float(-n - mpf("0.5") + t)
                lo = float(-n - mpf("0.5") + t - mpf(hi))
            for k in [-1, 0, 1]:
                add("f64", s, steps(hi, k))
            add("df64", s, hi, lo)
            add("df64", s, hi)
    # `Df64`: distances carried by the low word.
    for s in [3, 13, 101]:
        for n in [0, 10, 1023]:
            for lo in [1e-17, -1e-17, 1e-25, -1e-25]:
                add("df64", s, -n - 0.5, lo)
    # Powers that overflow on one side or on both (|q + k|^-s above MAX).
    for q in [-0.3, -0.7, -0.999, -1.3, -10.35, -10.65, -10.2984, -10.2985, -10.7015, -10.7016, -0.2984, -0.7016]:
        both(2001, q)
    # Even s: no cancellation.
    for s in [2, 4, 2000]:
        for q in [-0.5, -10.5, -10.35, -0.7]:
            both(s, q)
    if problems:
        raise SystemExit("\n".join(problems))
    head = (
        f"# generated by scripts/gen_zeta_half_integers.py on {datetime.date.today().isoformat()}; "
        f"mpmath {mpmath.__version__}; python {platform.python_version()}\n"
        "# type,s,q_hi,q_lo,ref_hi,ref_lo,tol\n"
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
