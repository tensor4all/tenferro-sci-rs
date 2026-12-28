# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mpmath==1.3.0"]
# ///
"""Generate and check `crates/tsci-specials/tests/data/pmv_degree.csv`: `pmv(m, v, x)`
for `-1 < x < 1` at a degree that is not an integer, and at an integer degree with
a negative order (tensor4all/tenferro-sci-rs#351).

    uv run scripts/gen_pmv_degree.py          # write the table
    uv run scripts/gen_pmv_degree.py --check  # compare with the committed one

The references are DLMF 14.3.1 with 14.9.3, in a working precision doubled until
two agree to 1e-39, for the exact binary64 arguments. They are checked against
the recurrence in the degree, DLMF 14.10.3.

Tolerance, stated in the documentation of `pmv`: an error of at most
`C eps (|f| + kappa)`, `kappa = |v df/dv| + min(|x|, 1 - |x|) |df/dx|`, with
`eps` = 2^-52 for f64 and 2^-104 for Df64: the effect of rounding `v`, and `x` or its
distance from the end of the interval, which the implementation has exactly. `C = 64` for a degree that
is not an integer. An integer degree is exact (`kappa` has no term in `v`) and is
summed by the recurrence in the degree: `C = 64 + v`.

Columns: m, v, x, ref_hi, ref_lo, tol_f64, tol_df64 (relative to the reference;
empty: not checked). An argument with a low word is written `hi|lo` and is for Df64
only. The table also has the rows of xsref's pmv table that the evaluation at such
degrees and orders covers.
"""
import argparse
import datetime
import math
import platform
import random
from multiprocessing import Pool
from pathlib import Path

import mpmath
from mpmath import mp, mpf

DEST = Path(__file__).resolve().parent.parent / "crates/tsci-specials/tests/data/pmv_degree.csv"
XSREF = DEST.parent / "xsref/pmv.csv"


def series(a, b, c, z):
    """The power series of 2F1 for 0 < z < 1 and an integer c, in fixed-point arithmetic."""
    bits = mp.prec + 64
    fixed = lambda v: int(mp.nint(mp.ldexp(v, bits)))
    one = 1 << bits
    a, b, z, c = fixed(a), fixed(b), fixed(z), int(c)
    t = total = one
    j = 0
    while True:
        # Rounded towards 0, so that the terms can reach it.
        n = t * (a + j * one) * (b + j * one)
        t = (abs(n) >> 2 * bits) * z // ((c + j) * (j + 1)) >> bits
        t = -t if n < 0 else t
        total += t
        j += 1
        if t == 0 and j * one > abs(a) + abs(b):
            return mp.ldexp(mpf(total), -bits)


def ferrers(m, v, x):
    order = abs(m)
    r = mp.sqrt((1 - x) / (1 + x)) ** order / mp.factorial(order)
    # mpmath is slow where it has to transform the argument: c - a - b is an integer.
    if x > 0 or x < -0.995:
        r *= mp.hyp2f1(-v, v + 1, order + 1, (1 - x) / 2)
    else:
        r *= series(-v, v + 1, order + 1, (1 - x) / 2)
    if m > 0:
        for j in range(1, order + 1):
            r *= -(v + j) * (v - (j - 1))
    return r


def exact(a):
    """The value of a float or of a (hi, lo) pair."""
    with mp.workprec(2400):
        return mpf(a[0]) + mpf(a[1]) if isinstance(a, tuple) else mpf(a)


def lost_bits(v, x):
    """Bits lost in `1 - |x|` and next to an integer degree."""
    with mp.workprec(2400):
        gaps = [1 - abs(x), *([abs(v - mp.nint(v))] if v != mp.nint(v) else [])]
        return sum(max(0, -int(mp.floor(mp.log(g, 2)))) for g in gaps)


def value(m, v, x):
    last = None
    v, x = exact(v), exact(x)
    extra = lost_bits(v, x)
    for bits in (extra + b for b in (300, 600, 1200, 2400, 4800, 9600)):
        with mp.workprec(bits):
            try:
                r = mp.re(ferrers(m, v, x))
            except (mp.NoConvergence, ZeroDivisionError):
                continue
            if last is not None and abs(r - last) <= mpf(10) ** -39 * abs(r):
                return r
            last = r
    raise ValueError(f"no reference for {(m, v, x)}")


def row(case):
    m, v, x = case
    ref = value(m, v, x)
    mv, mx = exact(v), exact(x)
    with mp.workprec(700 + 2 * lost_bits(mv, mx) + 6 * int(abs(mv))):
        if not mpf(2) ** -1022 < abs(ref) < mpf(2) ** 1024:
            return None
        # (v - m + 1) P_(v+1) - (2v + 1) x P_v + (v + m) P_(v-1) = 0
        terms = [(mv - m + 1) * ferrers(m, mv + 1, mx), -(2 * mv + 1) * mx * ref, (mv + m) * ferrers(m, mv - 1, mx)]
        if abs(sum(terms)) > max(abs(t) for t in terms) * mpf(10) ** -35:
            raise ValueError(f"the recurrence fails for {case}")
        h = mpf(2) ** -200
        kappa = abs(ferrers(m, mv, mx + min(abs(mx), 1 - abs(mx)) * h) - ref) / h
        c = 64
        if mv == mp.floor(mv):
            c += abs(mv)
        else:
            kappa += abs(ferrers(m, mv * (1 + h), mx) - ref) / h
        tol = c * (1 + kappa / abs(ref))
        if not tol * mpf(2) ** -52 < 0.01:
            raise ValueError(f"the tolerance of {case} accepts a wrong value")
        hi = float(ref)
        lo = float(ref - mpf(hi)) if abs(hi) > 2.0**-960 else 0.0
        toldd = f"{float(tol * mpf(2) ** -104):.3e}" if abs(hi) > 2.0**-960 else ""
        cell = lambda a: f"{a[0]!r}|{a[1]!r}" if isinstance(a, tuple) else repr(float(a))
        tol64 = "" if isinstance(v, tuple) or isinstance(x, tuple) else f"{float(tol * mpf(2) ** -52):.3e}"
        return f"{m},{cell(v)},{cell(x)},{hi!r},{lo!r},{tol64},{toldd}"


def cases():
    # The rows of the issue.
    out = [(-1, 170, 0.3), (-1, 171.5, 0.3), (-2, 300, 0.5), (1, 2.9999999999999996, -0.5), (-3, 6.99999999999999, -0.742)]
    # The former documented limit, and the xsref rows of the digamma expansion.
    out += [(-6, 39.5642498749246, -0.43842672603356236), (5, -11.3, -0.557), (-5, -11.3, -0.557)]
    # Around v + abs(m) = 170, where the Gamma functions overflowed, and up to degree 1000.
    for m in (-1, -4, -10):
        for v in (170 + m, 171 + m, 172 + m, 500, 1000, 169.5 + m, 170.25 + m, 499.5, 999.75):
            out += [(m, v, 0.3), (m, v, -0.9)]
    # Next to integers, on both sides of x = -0.35, the former switch.
    for v in (1e-14, 3 + 2.0**-51, 3 - 1e-9, 8.0000001, 60 - 2.0**-47):
        for x in (-0.99, -0.3500001, -0.3499999, 0.2):
            out += [(0, v, x), (2, v, x), (-2, v, x)]
    # The ends of (-1, 1), a negative degree, a large order.
    for x in (-1 + 2.0**-53, -1 + 1e-9, 1e-300, 1 - 2.0**-53):
        out += [(0, 7.3, x), (-1, 7.3, x), (3, 7.3, x)]
    out += [(2, -0.5, 0.1), (2, -0.5 - 2.0**-53, 0.1), (-2, -7.25, -0.6), (60, 10.5, 0.4), (-60, 10.5, 0.4), (-150, 0.5, -0.8)]
    # A tiny degree, whose product with the prefactor underflows, and an end given by the low word.
    out += [(200, 5e-324, 0.75), (200, 1e-323, 0.75), (3, 5e-324, 0.3), (-2, 5e-324, 0.3)]
    for lo in (2.0**-60, 2.0**-200, 2.0**-1024, 5e-324, 1.5e-323):
        for m in (-1, 0, 1):
            out += [(m, 0.5, (-1.0, lo)), (m, 7.3, (1.0, -lo))]
    rng = random.Random(351)
    for i in range(110):
        v = rng.uniform(-10, 1000) if i % 2 else rng.uniform(0, 40)
        m = rng.randint(-10, -1) if i % 3 else rng.randint(0, 10)
        if m < 0 and rng.random() < 0.3:
            v = float(rng.randint(-m, 1000))
        out.append((m, v, rng.uniform(-1, 1)))
    for line in XSREF.read_text().splitlines():
        if line.startswith("#"):
            continue
        cells = line.split(",")
        m, v, x = map(float, cells[:3])
        if m == math.floor(m) and abs(x) < 1 and (v != math.floor(v) or m < 0) and cells[8]:
            out.append((int(m), v, x))
    return list(dict.fromkeys(out))


def generate():
    with Pool(4) as pool:
        rows = [r for r in pool.map(row, cases(), chunksize=4) if r]
    head = [
        "# Generated by scripts/gen_pmv_degree.py; do not edit.",
        f"# Python {platform.python_version()}, mpmath {mpmath.__version__}, {datetime.date.today().isoformat()}.",
        "# m,v,x,ref_hi,ref_lo,tol_f64,tol_df64",
    ]
    return "\n".join(head + rows) + "\n", len(rows)


def body(text):
    return [line for line in text.splitlines() if not line.startswith("#")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    text, count = generate()
    if check:
        if body(text) != body(DEST.read_text()):
            raise SystemExit(f"{DEST} differs from the generated table")
        print(f"{DEST.name}: {count} rows match")
    else:
        DEST.write_text(text)
        print(f"wrote {count} rows")


if __name__ == "__main__":
    main()
