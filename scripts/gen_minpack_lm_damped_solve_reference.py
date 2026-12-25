# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mpmath==1.3.0"]
# ///
"""Generate and check the references for the damped solve of the LM loop (#307).

Run with ``uv run scripts/gen_minpack_lm_damped_solve_reference.py`` to write the
rows, or add ``--check``.

Each row is a problem ``min ||A y - [b; 0]||`` with ``A = [R; diag(d)]``, ``R``
upper triangular, and a vector ``c``. The references are ``y`` and
``t = sqrt(c' M^-1 c)`` with ``M = A'A = R'R + diag(d)^2``. ``M`` is inverted in
exact rational arithmetic on the binary inputs, so only the final square root
is rounded; it is taken at 60 and at 120 digits and both must give the same
double.

Tolerances come from the row-wise backward error bound of Householder QR with
column pivoting and rows sorted by decreasing size (Cox and Higham, "Stability of
Householder QR factorization for weighted least squares problems", 1998): the
computed ``y`` solves a problem with ``|dA_kj| <= g a_k`` and
``|db_k| <= g (|b_k| + a_k |y|_1)``, where ``a_k = max_j |A_kj|`` is the size of
row ``k`` and ``g = 8 n^2 eps`` (``4 m n eps`` with ``m = 2 n`` rows). To first
order, with ``res = [b; 0] - A y``,

    |dy_i| <= g sum_k |(M^-1 A')_ik| (|b_k| + a_k |y|_1)
            + g (sum_j |M^-1_ij|) (sum_k a_k |res_k|),

plus ``eps |y_i|`` for rounding the result. For ``t``, with ``z = M^-1 c``, the
same perturbation gives ``|dt| / t <= g |z|_1 (sum_k a_k |(A z)_k|) / t^2``. The
triangular solve ``S' w = c`` with ``S' S = M`` adds ``g |S^-T| |S'| |w|``,
where ``S`` is the factor with pivoting by the largest remaining diagonal. A
further ``4 n eps`` covers the norm of ``w``.
"""

from __future__ import annotations

import argparse
import datetime
import platform
import random
import sys
from fractions import Fraction
from pathlib import Path

import mpmath

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "crates/tsci-optimize/tests/data/minpack/lm_damped_solve.txt"
EPS = Fraction(1, 2**52)


def dot(a, b):
    return sum((x * y for x, y in zip(a, b)), Fraction(0))


def inverse(m):
    """Exact Gauss-Jordan inverse of a symmetric positive definite matrix."""
    n = len(m)
    w = [list(row) + [Fraction(int(i == j)) for j in range(n)] for i, row in enumerate(m)]
    for k in range(n):
        assert w[k][k] > 0, "the damped matrix must have full rank"
        w[k] = [v / w[k][k] for v in w[k]]
        for i in range(n):
            if i != k and w[i][k] != 0:
                f = w[i][k]
                w[i] = [a - f * b for a, b in zip(w[i], w[k])]
    return [row[n:] for row in w]


def pivoted_ldl(m):
    """``M[p][:, p] = L diag(D) L'``, pivoting on the largest remaining diagonal."""
    n = len(m)
    s = [list(row) for row in m]
    p = list(range(n))
    lower = [[Fraction(int(i == j)) for j in range(n)] for i in range(n)]
    for k in range(n):
        q = max(range(k, n), key=lambda i: s[i][i])
        p[k], p[q] = p[q], p[k]
        s[k], s[q] = s[q], s[k]
        for row in s:
            row[k], row[q] = row[q], row[k]
        lower[k][:k], lower[q][:k] = lower[q][:k], lower[k][:k]
        for i in range(k + 1, n):
            lower[i][k] = s[i][k] / s[k][k]
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                s[i][j] -= lower[i][k] * s[k][j]
    return p, lower, [s[k][k] for k in range(n)]


def unit_lower_inverse(lower):
    n = len(lower)
    inv = [[Fraction(int(i == j)) for j in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(i):
            inv[i][j] = -sum((lower[i][k] * inv[k][j] for k in range(j, i)), Fraction(0))
    return inv


def mpf(x):
    return mpmath.mpf(x.numerator) / x.denominator


def rounded(expression):
    values = []
    for digits in (60, 120):
        with mpmath.workdps(digits):
            values.append(float(expression()))
    assert values[0] == values[1], "the two precisions disagree"
    return values[0]


def solve(r, d, b, c):
    """References and tolerances for one row; ``r`` is a list of rows."""
    n = len(d)
    a = [[Fraction(v) for v in row] for row in r]
    a += [[Fraction(d[i]) if i == j else Fraction(0) for j in range(n)] for i in range(n)]
    rhs = [Fraction(v) for v in b] + [Fraction(0)] * n
    cf = [Fraction(v) for v in c]
    cols = list(zip(*a))
    m = [[dot(u, v) for v in cols] for u in cols]
    minv = inverse(m)
    pinv = [[dot(row, ak) for ak in a] for row in minv]
    y = [dot(row, rhs) for row in pinv]
    res = [bk - dot(ak, y) for ak, bk in zip(a, rhs)]
    size = [max(abs(v) for v in ak) for ak in a]
    g = 8 * n * n * EPS
    y1 = sum(abs(v) for v in y)
    weighted_res = sum(s * abs(v) for s, v in zip(size, res))
    y_tol = [
        g * sum(abs(pinv[i][k]) * (abs(rhs[k]) + size[k] * y1) for k in range(2 * n))
        + g * sum(abs(v) for v in minv[i]) * weighted_res
        + EPS * abs(y[i])
        for i in range(n)
    ]

    z = [dot(row, cf) for row in minv]
    t2 = dot(cf, z)
    az = [dot(ak, z) for ak in a]
    first = g * sum(abs(v) for v in z) * sum(s * abs(v) for s, v in zip(size, az)) / t2
    p, lower, diagonal = pivoted_ldl(m)
    linv = unit_lower_inverse(lower)
    u = [dot(row, [cf[k] for k in p]) for row in linv]  # sqrt(D) w

    def triangular():
        root = [mpmath.sqrt(mpf(v)) for v in diagonal]
        w = [abs(mpf(u[i])) / root[i] for i in range(n)]
        sw = [
            sum(root[j] * abs(mpf(lower[i][j])) * w[j] for j in range(i + 1))
            for i in range(n)
        ]
        bound = [
            sum(abs(mpf(linv[i][j])) * sw[j] for j in range(i + 1)) / root[i]
            for i in range(n)
        ]
        return mpmath.sqrt(sum(v * v for v in bound)) / mpmath.sqrt(mpf(t2))

    t = rounded(lambda: mpmath.sqrt(mpf(t2)))
    with mpmath.workdps(60):
        relative = mpf(first + 4 * n * EPS) + mpf(g) * triangular()
        t_tol = float(relative * t)
    return [float(v) for v in y], [float(v) for v in y_tol], t, t_tol


def signed(rng, low=0.5, high=1.0):
    return rng.choice((-1.0, 1.0)) * rng.uniform(low, high)


def pivoted_r(rng, sizes):
    """An upper triangle shaped like the factor of a column-pivoted QR."""
    n = len(sizes)
    r = [[0.0] * n for _ in range(n)]
    for i in range(n):
        if sizes[i] == 0.0:
            continue
        r[i][i] = signed(rng) * sizes[i]
        for j in range(i + 1, n):
            r[i][j] = rng.uniform(-0.5, 0.5) * abs(r[i][i])
    return r


def cases():
    rng = random.Random(307)

    def vector(n, scale=1.0):
        return [signed(rng) * scale for _ in range(n)]

    for scale in (1.0, 3.7e-3):
        for ratio in (1e-12, 1e-8, 1e-4, 1.0, 1e4, 1e8, 1e12, 1e17):
            yield (
                f"one_{scale:g}_{ratio:g}",
                [[signed(rng) * scale]],
                [ratio * scale],
                vector(1),
                vector(1),
            )

    for n in (2, 3, 4):
        flat = [1.0] * n
        graded = [10.0 ** (-5 * i) for i in range(n)]
        patterns = {
            "equal": [1.0] * n,
            "large": [1e12] * n,
            "huge": [1e17] * n,
            "small": [1e-12] * n,
            "mixed": [1e12 if i % 2 == 0 else 1e-12 for i in range(n)],
            "mixed_reversed": [1e-12 if i % 2 == 0 else 1e12 for i in range(n)],
            "rising": [10.0 ** (8 * i - 8) for i in range(n)],
            "falling": [10.0 ** (8 - 8 * i) for i in range(n)],
            "one_large": [1e14] + [1e-3] * (n - 1),
            "last_large": [1e-3] * (n - 1) + [1e14],
        }
        for shape, sizes in (("flat", flat), ("graded", graded), ("big", [1e12 * v for v in graded])):
            for pattern, base in patterns.items():
                yield (
                    f"{shape}{n}_{pattern}",
                    pivoted_r(rng, sizes),
                    [v * rng.uniform(0.5, 2.0) for v in base],
                    vector(n),
                    vector(n),
                )
        deficient = [1.0] * (n - 1) + [0.0]
        single = [1.0] + [0.0] * (n - 1)
        for shape, sizes in (("deficient", deficient), ("single", single)):
            for pattern in ("large", "huge", "small", "mixed", "mixed_reversed", "equal"):
                yield (
                    f"{shape}{n}_{pattern}",
                    pivoted_r(rng, sizes),
                    [v * rng.uniform(0.5, 2.0) for v in patterns[pattern]],
                    vector(n),
                    vector(n),
                )
        # Damping entries that are exactly zero, with a nonsingular R.
        for pattern, d in (
            ("all", [0.0] * n),
            ("first", [0.0] + [1e12] * (n - 1)),
            ("last", [1e12] * (n - 1) + [0.0]),
            ("alternate", [0.0 if i % 2 else 1e8 for i in range(n)]),
        ):
            yield (f"zero{n}_{pattern}", pivoted_r(rng, flat), d, vector(n), vector(n))
        # Independent scales for every row of R and every damping entry.
        for k in range(12):
            sizes = [10.0 ** rng.randint(-8, 8) for _ in range(n)]
            yield (
                f"random{n}_{k}",
                pivoted_r(rng, sizes),
                [10.0 ** rng.randint(-12, 12) * rng.uniform(0.5, 2.0) for _ in range(n)],
                vector(n, 10.0 ** rng.randint(-4, 4)),
                vector(n),
            )


def render():
    lines = [
        "# Damped LM solve references (#307), see scripts/gen_minpack_lm_damped_solve_reference.py.",
        f"# Python {platform.python_version()}, mpmath {mpmath.__version__}; exact rational M^-1, square roots at 60 and 120 digits.",
        f"# Generated {datetime.date.today().isoformat()}.",
        "# name|R column-major|d|b|c|y|y tolerance|t|t tolerance",
    ]
    for name, r, d, b, c in cases():
        y, y_tol, t, t_tol = solve(r, d, b, c)
        n = len(d)
        flat = [r[i][j] for j in range(n) for i in range(n)]
        cells = [flat, d, b, c, y, y_tol, [t], [t_tol]]
        lines.append("|".join([name] + [";".join(map(repr, v)) for v in cells]))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = render()
    if not args.check:
        DATA.write_text(text)
        print(f"wrote {DATA.relative_to(ROOT)}: {text.count(chr(10)) - 4} rows")
        return
    recorded = DATA.read_text()

    # The Python patch version is recorded but not compared.
    def body(s):
        return [line for line in s.splitlines() if not line.startswith("#")]

    if body(recorded) != body(text):
        sys.exit(f"{DATA.relative_to(ROOT)} differs from the generator")
    print(f"ok: {len(body(text))} rows")


if __name__ == "__main__":
    main()
