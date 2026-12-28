# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mpmath==1.3.0"]
# ///
"""Generate and check `crates/tsci-specials/tests/data/lqn_range.csv`: single
entries of `lqn(n, x)` for `abs(x) > 1`, where `Q_n` underflows while the lower
degrees do not, and next to `abs(x) = 1` (tensor4all/tenferro-sci-rs#351).

    uv run scripts/gen_lqn_range.py          # write the table
    uv run scripts/gen_lqn_range.py --check  # compare with the committed one

`Q_k(x)` for `x > 1` is the hypergeometric form of DLMF 14.3.7,

    Q_k(x) = sqrt(pi) k! / (Gamma(k + 3/2) (2x)^(k+1)) 2F1(k/2 + 1, k/2 + 1/2; k + 3/2; 1/x^2),

whose terms are all positive, and `Q_k(-x) = (-1)^(k+1) Q_k(x)`. It is checked
against the recurrence of DLMF 14.10.3 from `Q_0 = atanh(1/x)` (backward, or
forward with guard digits where `n acosh(x)` is small). The derivative is `k (Q_(k-1) - x Q_k) / (1 - x^2)`, and
`1 / (1 - x^2)` for `k = 0`.

Tolerances (relative; columns `tol_f64`, `tol_df64`): 1e-12, the bound asked for
in the issue, and 1e-28. An entry below 2^-960, where a double-double has a
subnormal low word, is checked in f64 only. For a subnormal reference
`refdata::error` also allows an absolute error of 4 units of 2^-1074, the
rounding there.

Columns: function (`lqn` value, `lqn_d` derivative), n, x, k, ref_hi, ref_lo,
tol_f64, tol_df64 (empty: not checked).
"""
import argparse
import datetime
import platform
import random
from pathlib import Path

import mpmath
from mpmath import mp, mpf

DEST = Path(__file__).resolve().parent.parent / "crates/tsci-specials/tests/data/lqn_range.csv"


def closed(k, x):
    ax = abs(x)
    v = mp.sqrt(mp.pi) * mp.gammaprod([k + 1], [k + mpf(3) / 2]) / (2 * ax) ** (k + 1)
    v *= mp.hyp2f1(mpf(k) / 2 + 1, mpf(k + 1) / 2, k + mpf(3) / 2, 1 / ax**2)
    return -v if x < 0 and k % 2 == 0 else v


def recurrence(n, x):
    """Backward from a start index, or forward with guard digits where that index is huge."""
    growth = mp.acosh(abs(x))
    if n * growth < 20:
        # The error grows like exp(2 n acosh|x|) < 10^18.
        q = [mp.atanh(1 / x)]
        q.append(x * q[0] - 1)
        for j in range(1, n):
            q.append(((2 * j + 1) * x * q[j] - j * q[j - 1]) / (j + 1))
        return q[: n + 1]
    start = n + int(100 / growth) + 10
    a, b, q = mpf(1), mpf(0), [None] * (n + 1)
    for j in range(start, 0, -1):
        a, b = ((2 * j + 1) * x * a - (j + 1) * b) / j, a
        if j - 1 <= n:
            q[j - 1] = a
    scale = mp.atanh(1 / x) / q[0]
    return [v * scale for v in q]


def cases():
    """(n, x, entries)."""
    # The rows of the issue.
    yield 600, 2.5, [0, 1, 2, 300, 599, 600]
    yield 200, 20.0, [0, 1, 100, 199, 200]
    yield 300, 6.0, [0, 1, 299]
    yield 100, 1000.0, [0, 1, 50, 100]
    # Both sides of the former branch at 1.021 and of n acosh(x) = 0.5 and 2.
    for x in (1.021, 1.0210000000000001, 1.0209999999999997, -1.021):
        yield 80, x, [0, 40, 79, 80]
        yield 2, x, [0, 1, 2]
    for n, x in [(1, 1.127), (1, 1.128), (10, 1.00125), (10, 1.0013), (10, 1.02), (10, 1.0201)]:
        yield n, x, sorted({0, n - 1, n})
    # Large degree next to 1, small degree, huge arguments, n = 0.
    yield 1000, 1.07, [0, 1, 500, 1000]
    yield 1000, 1.02, [0, 1, 500, 1000]
    for x in (1.0000001, 1.0000002, 1.00001, 1.001, 1.9999999999999998, 2.0):
        yield 1000, x, [0, 1, 500, 1000]
    yield 1000, -1.5, [0, 1, 500]
    yield 3, 1.0 + 2.0**-52, [0, 1, 3]
    yield 3, 1e200, [0, 1]
    yield 1, 1e300, [0]
    # The products (2k + 1) x and x^2 overflow; subnormal values and derivatives.
    for x in (3e150, 3.5e150, 1e154, 1.4e154, 1e155, -1e155, 1e161):
        yield 0, x, [0]
        yield 3, x, [0, 1, 3]
    for x in (1e304, 1e305, -1e306, 5e307):
        yield 1000, x, [0, 1]
    yield 1, 1e308, [0]
    yield 1000, 2.05, [540, 560, 562, 565]
    yield 400, 3.0, [398, 400]
    yield 0, 2.5, [0]
    yield 0, -1e300, [0]
    rng = random.Random(351)
    for _ in range(40):
        n = int(10 ** rng.uniform(0, 3))
        x = 1 + 10 ** rng.uniform(-4, 3)
        x = -x if rng.random() < 0.3 else x
        yield n, x, sorted({0, n // 2, n})


def dd(v):
    hi = float(v)
    return hi, float(v - mpf(hi)) if abs(hi) > 2.0**-960 else 0.0


def generate():
    rows = []
    for n, x, entries in cases():
        with mp.workprec(400):
            q = recurrence(n, mpf(x))
            for k in entries:
                v = closed(k, mpf(x))
                if abs(v - q[k]) > abs(v) * mpf(10) ** -35:
                    raise SystemExit(f"the two forms disagree: k={k} x={x}: {v} {q[k]}")
                s = 1 - mpf(x) ** 2
                below = closed(k - 1, mpf(x)) if k else 0
                d = k * (below - mpf(x) * v) / s if k else 1 / s
                for name, ref in (("lqn", v), ("lqn_d", d)):
                    hi, lo = dd(ref)
                    if abs(ref) < mpf(2) ** -1074:
                        continue
                    tol_dd = "1e-28" if abs(hi) > 2.0**-960 else ""
                    rows.append(f"{name},{n},{x!r},{k},{hi!r},{lo!r},1e-12,{tol_dd}")
    head = [
        "# Generated by scripts/gen_lqn_range.py; do not edit.",
        f"# Python {platform.python_version()}, mpmath {mpmath.__version__}, {datetime.date.today().isoformat()}.",
        "# function,n,x,k,ref_hi,ref_lo,tol_f64,tol_df64",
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
