#!/usr/bin/env -S uv run --script
# /// script
# requires-python = "==3.12.16"
# dependencies = ["mpmath==1.3.0", "numpy==2.3.5", "scipy==1.16.3"]
# ///
"""Generate high-precision Legendre Gauss-Kronrod rules for issue #78.

Run from the repository root:

    uv run scripts/gen_integrate_kronrod_reference.py           # write the CSV files
    uv run scripts/gen_integrate_kronrod_reference.py --check   # verify them

Two tables are written, each holding the non-positive half of the Kronrod rule
and of its embedded Gauss rule:

- `cases.csv`, orders 1-20, 25 and 30, at 50 digits. The Jacobi-Kronrod matrix
  comes from Laurie's recurrence (Laurie 1997, Appendix A) and is diagonalized
  densely with mpmath (`eigsy`); the Gauss rule is the dense eigensystem of the
  Legendre Jacobi matrix.
- `high_order_cases.csv`, orders 31, 64, 128, 256 and 512, at 80 digits. SciPy
  1.16.3 tridiagonal eigenvalues are only starting values: mpmath refines each
  Kronrod node by Newton's method on the characteristic polynomial and takes its
  weight from the first eigenvector component. The Gauss nodes are refined by
  Newton's method on the Legendre recurrence, with weights
  `2 / ((1 - x^2) P_n'(x)^2)` (DLMF 18.9.16).

`--check` regenerates both tables, requires the text to equal the committed
files, and then checks them in three ways that do not reuse the construction:

1. Two precisions. Each table is regenerated at a second precision (60 and 100
   digits) and must agree with the committed values to `TOLERANCE` (absolute for
   nodes, which lie in [-1, 1], relative for weights).
2. Exactness. With the committed values read at their own precision, the
   Kronrod rule integrates the Legendre polynomials `P_0 .. P_{3n+1}` and the
   Gauss rule `P_0 .. P_{2n-1}` to within `TOLERANCE`. The reference is
   `int_{-1}^{1} P_k = 2 [k == 0]`; `P_k` is evaluated by its three-term
   recurrence (DLMF 18.9.1), not from the Jacobi-Kronrod matrix. The tables
   store half rules, so odd degrees vanish by symmetry; even degrees are summed
   over the full rule.
3. Embedding. The odd-indexed Kronrod nodes equal the Gauss nodes, and every
   Gauss node is a zero of `P_n` (`|P_n(x) / P_n'(x)| <= TOLERANCE`).

A rule with `2n + 1` nodes that contains the `n` Gauss nodes and is exact
through degree `3n + 1` is the Gauss-Kronrod rule, so (2) and (3) check the
tables independently of Laurie's recurrence and of the Newton refinement.
The low-order Gauss rules are also compared with `scipy.special.roots_legendre`.
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy
import scipy.linalg
import scipy.special


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "crates/tsci-integrate/tests/data/kronrod/cases.csv"
HIGH_OUTPUT = ROOT / "crates/tsci-integrate/tests/data/kronrod/high_order_cases.csv"
ORDERS = tuple(range(1, 21)) + (25, 30)
HIGH_ORDERS = (31, 64, 128, 256, 512)
GENERATED_ON = "2026-12-13"
DPS = 50
CHECK_DPS = 60
HIGH_DPS = 80
HIGH_CHECK_DPS = 100
GAUSS_NODE_TOL = 8e-14
GAUSS_WEIGHT_RTOL = 2e-12
# The committed values carry DPS (HIGH_DPS) significant digits. The checks
# leave ten of them for that rounding and for the accumulation over up to
# 1025 nodes and 1538 degrees.
TOLERANCE = {DPS: mp.mpf("1e-40"), HIGH_DPS: mp.mpf("1e-70")}


def _normalize(s: list[mp.mpf], t: list[mp.mpf], maxabs: mp.mpf, count: int) -> None:
    if maxabs:
        for i in range(count):
            s[i] /= maxabs
            t[i] /= maxabs


def jacobi_kronrod_offdiagonal(n: int) -> list[mp.mpf]:
    """Laurie's recurrence coefficients for the Legendre weight on [-1, 1]."""
    b = [mp.mpf(0) for _ in range(2 * n)]
    for j in range(1, (3 * n + 1) // 2 + 1):
        j2 = mp.mpf(j) ** 2
        b[j - 1] = j2 / (4 * j2 - 1)

    s = [mp.mpf(0) for _ in range(n // 2 + 2)]
    t = [mp.mpf(0) for _ in s]
    t[1] = b[n]

    for m in range(n - 1):
        maxabs = mp.mpf(0)
        u = mp.mpf(0)
        for k in range((m + 1) // 2, -1, -1):
            u += b[k + n] * s[k]
            if m > k:
                u -= b[m - k - 1] * s[k + 1]
            s[k + 1] = u
            maxabs = max(maxabs, abs(u))
        _normalize(s, t, maxabs, (m + 1) // 2 + 2)
        s, t = t, s

    for j in range(n // 2, -1, -1):
        s[j + 1] = s[j]

    if n >= 2:
        for m in range(n - 1, 2 * n - 2):
            maxabs = mp.mpf(0)
            u = mp.mpf(0)
            lower = m + 1 - n
            upper = (m - 1) // 2
            for k in range(lower, upper + 1):
                j = n - (m - k) - 1
                u -= b[k + n] * s[j + 1] - b[m - k - 1] * s[j + 2]
                s[j + 1] = u
                maxabs = max(maxabs, abs(u))
            _normalize(s, t, maxabs, len(s))
            s, t = t, s
            k = (m + 1) // 2
            j = n - (m - k + 2)
            if 2 * k != m:
                b[k + n] = t[j + 1] / t[j + 2]

    if any(value < 0 for value in b):
        raise ArithmeticError(f"Laurie recurrence returned a negative coefficient for n={n}")
    return [mp.sqrt(value) for value in b]


def eigensystem(diagonal: list[mp.mpf], offdiagonal: list[mp.mpf]):
    matrix = mp.matrix(len(diagonal))
    for i, value in enumerate(diagonal):
        matrix[i, i] = value
    for i, value in enumerate(offdiagonal):
        matrix[i, i + 1] = value
        matrix[i + 1, i] = value
    return mp.eigsy(matrix)


Rule = tuple[list[mp.mpf], list[mp.mpf], list[mp.mpf], list[mp.mpf]]


def dense_rule(n: int) -> Rule:
    """Half Kronrod and Gauss rules from dense mpmath eigensystems."""
    off = jacobi_kronrod_offdiagonal(n)
    kronrod_nodes_all, kronrod_vectors = eigensystem([mp.mpf(0) for _ in range(2 * n + 1)], off)
    half = n + 1
    kronrod_nodes = [kronrod_nodes_all[i] for i in range(half)]
    kronrod_weights = [2 * kronrod_vectors[0, i] ** 2 for i in range(half)]

    gauss_off = [mp.mpf(j) / mp.sqrt(4 * j * j - 1) for j in range(1, n)]
    gauss_nodes, gauss_vectors = eigensystem([mp.mpf(0) for _ in range(n)], gauss_off)
    gauss_half = (n + 1) // 2
    gauss_nodes_half = [gauss_nodes[i] for i in range(gauss_half)]
    gauss_weights_half = [2 * gauss_vectors[0, i] ** 2 for i in range(gauss_half)]
    # A zero-diagonal Jacobi matrix of odd dimension has a symmetric spectrum
    # with an exact zero; eigsy returns it only to within its precision.
    kronrod_nodes[n] = mp.mpf(0)
    if n % 2 == 1:
        gauss_nodes_half[-1] = mp.mpf(0)
    return kronrod_nodes, kronrod_weights, gauss_nodes_half, gauss_weights_half


def characteristic_and_derivative(off_diagonal: list[mp.mpf], x: mp.mpf) -> tuple[mp.mpf, mp.mpf]:
    """Evaluate det(xI-J) and its derivative for a symmetric tridiagonal J."""
    previous = mp.mpf(1)
    current = x
    derivative_previous = mp.mpf(0)
    derivative_current = mp.mpf(1)
    for value in off_diagonal:
        value_squared = value * value
        following = x * current - value_squared * previous
        derivative_following = current + x * derivative_current - value_squared * derivative_previous
        previous, current = current, following
        derivative_previous, derivative_current = derivative_current, derivative_following
    return current, derivative_current


def legendre_and_derivative(n: int, x: mp.mpf) -> tuple[mp.mpf, mp.mpf]:
    """P_n(x) and P_n'(x) by the three-term recurrence (DLMF 18.9.1, 18.9.18)."""
    previous = mp.mpf(1)
    current = x
    for j in range(1, n):
        previous, current = current, ((2 * j + 1) * x * current - j * previous) / (j + 1)
    derivative = n * (x * current - previous) / (x * x - 1)
    return current, derivative


def newton(function, start: float, what: str) -> mp.mpf:
    x = mp.mpf(start)
    limit = mp.mpf(10) ** -(mp.mp.dps - 10)
    for _ in range(20):
        value, derivative = function(x)
        correction = value / derivative
        x -= correction
        if abs(correction) <= limit:
            return x
    raise ArithmeticError(f"mpmath Newton refinement did not converge for {what}")


def high_order_rule(n: int) -> Rule:
    """Half Kronrod and Gauss rules refined from SciPy double-precision seeds."""
    off = jacobi_kronrod_offdiagonal(n)
    seeds = scipy.linalg.eigh_tridiagonal(
        np.zeros(2 * n + 1),
        np.asarray([float(value) for value in off]),
        eigvals_only=True,
        select="i",
        select_range=(0, n),
    )
    kronrod_nodes = []
    kronrod_weights = []
    for index in range(n + 1):
        if index == n:
            node = mp.mpf(0)
        else:
            node = newton(
                lambda x: characteristic_and_derivative(off, x),
                float(seeds[index]),
                f"Kronrod n={n} index {index}",
            )
        previous = mp.mpf(1)
        current = node / off[0]
        norm_squared = 1 + current * current
        for i in range(1, len(off)):
            following = (node * current - off[i - 1] * previous) / off[i]
            norm_squared += following * following
            previous, current = current, following
        kronrod_nodes.append(node)
        kronrod_weights.append(2 / norm_squared)

    gauss_seeds, _ = scipy.special.roots_legendre(n)
    gauss_nodes = []
    gauss_weights = []
    for index in range((n + 1) // 2):
        if n % 2 == 1 and index == n // 2:
            node = mp.mpf(0)
        else:
            node = newton(
                lambda x: legendre_and_derivative(n, x),
                float(gauss_seeds[index]),
                f"Gauss n={n} index {index}",
            )
        _, derivative = legendre_and_derivative(n, node)
        gauss_nodes.append(node)
        gauss_weights.append(2 / ((1 - node * node) * derivative * derivative))
    return kronrod_nodes, kronrod_weights, gauss_nodes, gauss_weights


def render(orders: tuple[int, ...], dps: int, construct, method: str) -> str:
    buffer = io.StringIO(newline="")
    buffer.write(
        f"# Generated {GENERATED_ON}; mpmath {mp.__version__} at {dps} dps; {method}; "
        f"Python {sys.version.split()[0]}\n"
    )
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["n", "rule", "index", "node", "weight"])
    with mp.workdps(dps):
        for n in orders:
            xk, wk, xg, wg = construct(n)
            for kind, nodes, weights in (("kronrod", xk, wk), ("gauss", xg, wg)):
                for i, (x, w) in enumerate(zip(nodes, weights, strict=True)):
                    writer.writerow([n, kind, i, mp.nstr(x, dps), mp.nstr(w, dps)])
    return buffer.getvalue()


def render_low(dps: int = DPS) -> str:
    return render(ORDERS, dps, dense_rule, f"dense mpmath eigensystems; SciPy {scipy.__version__} Gauss parity")


def render_high(dps: int = HIGH_DPS) -> str:
    return render(
        HIGH_ORDERS,
        dps,
        high_order_rule,
        f"SciPy {scipy.__version__} eigenvalue seeds refined by Newton's method",
    )


def parse(text: str) -> dict[int, dict[str, list[tuple[mp.mpf, mp.mpf]]]]:
    """Read a table; call inside a precision context wide enough for its digits."""
    table: dict[int, dict[str, list[tuple[mp.mpf, mp.mpf]]]] = {}
    lines = [line for line in text.splitlines() if not line.startswith("#")]
    for row in csv.DictReader(lines):
        rule = table.setdefault(int(row["n"]), {"kronrod": [], "gauss": []})[row["rule"]]
        if int(row["index"]) != len(rule):
            raise AssertionError(f"rows of n={row['n']} {row['rule']} are out of order")
        rule.append((mp.mpf(row["node"]), mp.mpf(row["weight"])))
    return table


def check_two_precisions(committed: str, regenerated: str, dps: int) -> mp.mpf:
    """Largest disagreement between the committed table and a higher-precision one."""
    worst = mp.mpf(0)
    with mp.workdps(dps + 40):
        first, second = parse(committed), parse(regenerated)
        if first.keys() != second.keys():
            raise AssertionError("the two precisions produced different orders")
        for n, rules in first.items():
            for kind, values in rules.items():
                other = second[n][kind]
                if len(values) != len(other):
                    raise AssertionError(f"n={n} {kind}: different lengths")
                for i, ((x, w), (y, v)) in enumerate(zip(values, other, strict=True)):
                    error = max(abs(x - y), abs(w - v) / abs(v))
                    worst = max(worst, error)
                    if error > TOLERANCE[dps]:
                        raise AssertionError(
                            f"n={n} {kind} {i}: the precisions differ by {mp.nstr(error, 3)}"
                        )
    return worst


def legendre_sums(half: list[tuple[mp.mpf, mp.mpf]], degree: int, centered: bool) -> list[mp.mpf]:
    """sum_i w_i P_k(x_i) over the full symmetric rule for k = 0 .. degree.

    `half` runs from the most negative node to the center; when `centered`,
    its last node is the center, which occurs once in the full rule. Odd
    degrees vanish by the symmetry of the full rule and are left at zero.
    """
    sums = [mp.mpf(0) for _ in range(degree + 1)]
    for index, (x, w) in enumerate(half):
        center = centered and index == len(half) - 1
        if center and x != 0:
            raise AssertionError("the center node is not exactly zero")
        weight = w if center else 2 * w
        previous = mp.mpf(1)
        current = x
        sums[0] += weight
        for j in range(1, degree):
            previous, current = current, ((2 * j + 1) * x * current - j * previous) / (j + 1)
            # P_k is odd for odd k, so the mirrored nodes cancel those degrees.
            if (j + 1) % 2 == 0:
                sums[j + 1] += weight * current
    return sums


def check_exactness_and_embedding(committed: str, dps: int) -> tuple[mp.mpf, mp.mpf]:
    """Worst exactness residual and worst embedding residual of a committed table."""
    worst_exact = mp.mpf(0)
    worst_embed = mp.mpf(0)
    with mp.workdps(dps + 20):
        for n, rules in parse(committed).items():
            kronrod, gauss = rules["kronrod"], rules["gauss"]
            if len(kronrod) != n + 1 or len(gauss) != (n + 1) // 2:
                raise AssertionError(f"n={n}: wrong half-rule lengths")
            for kind, values, degree, centered in (
                ("kronrod", kronrod, 3 * n + 1, True),
                ("gauss", gauss, 2 * n - 1, n % 2 == 1),
            ):
                for k, total in enumerate(legendre_sums(values, degree, centered)):
                    error = abs(total - (2 if k == 0 else 0))
                    worst_exact = max(worst_exact, error)
                    if error > TOLERANCE[dps]:
                        raise AssertionError(
                            f"n={n} {kind}: degree {k} is integrated with error {mp.nstr(error, 3)}"
                        )
            for i, (x, _) in enumerate(gauss):
                value, derivative = legendre_and_derivative(n, x)
                error = max(abs(kronrod[2 * i + 1][0] - x), abs(value / derivative))
                worst_embed = max(worst_embed, error)
                if error > TOLERANCE[dps]:
                    raise AssertionError(
                        f"n={n}: Gauss node {i} is not an embedded zero of P_n ({mp.nstr(error, 3)})"
                    )
    return worst_exact, worst_embed


def check_scipy_gauss(committed: str) -> None:
    with mp.workdps(DPS):
        table = parse(committed)
    for n, rules in table.items():
        scipy_x, scipy_w = scipy.special.roots_legendre(n)
        for i, (x, w) in enumerate(rules["gauss"]):
            if abs(float(x) - scipy_x[i]) > GAUSS_NODE_TOL:
                raise AssertionError(f"n={n} Gauss node {i} disagrees with SciPy")
            if abs(float(w) - scipy_w[i]) > GAUSS_WEIGHT_RTOL * abs(scipy_w[i]):
                raise AssertionError(f"n={n} Gauss weight {i} disagrees with SciPy")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="verify the committed data; write nothing")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--high-output", type=Path, default=HIGH_OUTPUT)
    args = parser.parse_args()
    generated = render_low()
    high_generated = render_high()
    if not args.check:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(generated)
        args.high_output.write_text(high_generated)
        print(f"wrote {args.output}")
        print(f"wrote {args.high_output}")
        return 0

    for path, text in ((args.output, generated), (args.high_output, high_generated)):
        if not path.exists() or path.read_text() != text:
            print(f"reference data differs: {path}", file=sys.stderr)
            return 1
    check_scipy_gauss(generated)
    for label, text, dps, again in (
        ("orders 1-20, 25, 30", generated, DPS, lambda: render_low(CHECK_DPS)),
        (
            "orders " + ", ".join(map(str, HIGH_ORDERS)),
            high_generated,
            HIGH_DPS,
            lambda: render_high(HIGH_CHECK_DPS),
        ),
    ):
        precision = check_two_precisions(text, again(), dps)
        exact, embed = check_exactness_and_embedding(text, dps)
        print(
            f"OK {label} at {dps} digits: second precision within {mp.nstr(precision, 3)}, "
            f"exactness residual {mp.nstr(exact, 3)}, embedding residual {mp.nstr(embed, 3)} "
            f"(tolerance {mp.nstr(TOLERANCE[dps], 3)})"
        )
    print(f"OK: SciPy {scipy.__version__} Gauss parity for orders 1-20, 25, 30")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
