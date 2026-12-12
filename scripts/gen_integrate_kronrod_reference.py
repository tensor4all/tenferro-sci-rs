#!/usr/bin/env -S uv run --script
# /// script
# requires-python = "==3.12.16"
# dependencies = ["mpmath==1.3.0", "numpy==2.3.5", "scipy==1.16.3"]
# ///
"""Generate high-precision Legendre Gauss-Kronrod rules for issue #78.

The Jacobi-Kronrod recurrence follows Laurie (1997), Appendix A. Orders 1--20
use a dense mpmath eigensystem at 50 decimal digits. The high-order table uses
SciPy 1.16.3 tridiagonal eigenvalues only as seeds; mpmath refines each root and
computes its weight at 80 decimal digits. SciPy also checks the embedded
Gauss-Legendre rule.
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
ORDERS = tuple(range(1, 21))
HIGH_ORDERS = (31, 64, 128, 256, 512)
GENERATED_ON = "2026-12-08"
HIGH_GENERATED_ON = "2026-12-11"
NODE_ATOL = 1e-13
WEIGHT_RTOL = 2e-12
GAUSS_NODE_TOL = 8e-14
GAUSS_WEIGHT_RTOL = 2e-12
HIGH_DPS = 80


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


def rule(n: int) -> tuple[list[mp.mpf], list[mp.mpf], list[mp.mpf], list[mp.mpf]]:
    off = jacobi_kronrod_offdiagonal(n)
    kronrod_nodes_all, kronrod_vectors = eigensystem(
        [mp.mpf(0) for _ in range(2 * n + 1)], off
    )
    half = n + 1
    kronrod_nodes = [kronrod_nodes_all[i] for i in range(half)]
    kronrod_weights = [2 * kronrod_vectors[0, i] ** 2 for i in range(half)]

    gauss_off = [mp.mpf(j) / mp.sqrt(4 * j * j - 1) for j in range(1, n)]
    gauss_nodes, gauss_vectors = eigensystem(
        [mp.mpf(0) for _ in range(n)], gauss_off
    )
    gauss_half = (n + 1) // 2
    gauss_nodes_half = [gauss_nodes[i] for i in range(gauss_half)]
    gauss_weights_half = [2 * gauss_vectors[0, i] ** 2 for i in range(gauss_half)]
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


def high_order_node_and_weight(
    off_diagonal: list[mp.mpf], node_index: int, seed: float
) -> tuple[mp.mpf, mp.mpf]:
    """Refine a SciPy tridiagonal eigenvalue seed and compute its weight in mpmath."""
    if node_index == len(off_diagonal) // 2:
        node = mp.mpf(0)
    else:
        node = mp.mpf(seed)
        convergence_limit = mp.power(10, -(HIGH_DPS - 10))
        for _ in range(12):
            value, derivative = characteristic_and_derivative(off_diagonal, node)
            correction = value / derivative
            node -= correction
            if abs(correction) <= convergence_limit:
                break
        else:
            raise ArithmeticError(f"mpmath eigenvalue refinement did not converge at index {node_index}")

    previous = mp.mpf(1)
    norm_squared = mp.mpf(1)
    current = node / off_diagonal[0]
    norm_squared += current * current
    for i in range(1, len(off_diagonal)):
        following = (node * current - off_diagonal[i - 1] * previous) / off_diagonal[i]
        norm_squared += following * following
        previous, current = current, following
    return node, 2 / norm_squared


def high_order_rows() -> list[tuple[int, int, str, str]]:
    """Make high-order references; SciPy supplies seeds, mpmath supplies values."""
    output: list[tuple[int, int, str, str]] = []
    mp.mp.dps = HIGH_DPS
    for n in HIGH_ORDERS:
        off_diagonal = jacobi_kronrod_offdiagonal(n)
        seeds = scipy.linalg.eigh_tridiagonal(
            np.zeros(2 * n + 1),
            np.asarray([float(value) for value in off_diagonal]),
            eigvals_only=True,
            select="i",
            select_range=(0, n),
        )
        for index in range(n + 1):
            node, weight = high_order_node_and_weight(off_diagonal, index, float(seeds[index]))
            output.append((n, index, mp.nstr(node, HIGH_DPS), mp.nstr(weight, HIGH_DPS)))
    return output


def rows() -> list[tuple[int, str, int, str, str]]:
    output: list[tuple[int, str, int, str, str]] = []
    mp.mp.dps = 50
    for n in ORDERS:
        xk, wk, xg, wg = rule(n)
        scipy_x, scipy_w = scipy.special.roots_legendre(n)
        gauss_half = (n + 1) // 2
        for i in range(gauss_half):
            if abs(float(xg[i]) - scipy_x[i]) > GAUSS_NODE_TOL:
                raise AssertionError(f"n={n} Gauss node {i} disagrees with SciPy")
            if abs(float(wg[i]) - scipy_w[i]) > GAUSS_WEIGHT_RTOL * abs(scipy_w[i]):
                raise AssertionError(f"n={n} Gauss weight {i} disagrees with SciPy")
        for i, (x, w) in enumerate(zip(xk, wk, strict=True)):
            output.append((n, "kronrod", i, mp.nstr(x, 50), mp.nstr(w, 50)))
        for i, (x, w) in enumerate(zip(xg, wg, strict=True)):
            output.append((n, "gauss", i, mp.nstr(x, 50), mp.nstr(w, 50)))
    return output


def render() -> str:
    buffer = io.StringIO(newline="")
    buffer.write(
        f"# Generated {GENERATED_ON}; mpmath {mp.__version__} at 50 dps; "
        f"SciPy {scipy.__version__}; Python {sys.version.split()[0]}\n"
    )
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["n", "rule", "index", "node", "weight"])
    writer.writerows(rows())
    return buffer.getvalue()


def render_high_order() -> str:
    buffer = io.StringIO(newline="")
    buffer.write(
        f"# Generated {HIGH_GENERATED_ON}; mpmath {mp.__version__} at {HIGH_DPS} dps; "
        f"SciPy {scipy.__version__} tridiagonal eigenvalue seeds; Python {sys.version.split()[0]}\n"
    )
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["n", "index", "node", "weight"])
    writer.writerows(high_order_rows())
    return buffer.getvalue()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="compare generated data to the committed file")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--high-output", type=Path, default=HIGH_OUTPUT)
    args = parser.parse_args()
    generated = render()
    high_generated = render_high_order()
    if args.check:
        if not args.output.exists() or args.output.read_text() != generated:
            print(f"reference data differs: {args.output}", file=sys.stderr)
            return 1
        if not args.high_output.exists() or args.high_output.read_text() != high_generated:
            print(f"high-order reference data differs: {args.high_output}", file=sys.stderr)
            return 1
        print(
            f"OK: {len(ORDERS)} dense-reference orders (n=1..{ORDERS[-1]}); "
            f"high-order mpmath references at n={','.join(map(str, HIGH_ORDERS))}; "
            f"SciPy {scipy.__version__} Gauss parity"
        )
        return 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(generated)
    args.high_output.parent.mkdir(parents=True, exist_ok=True)
    args.high_output.write_text(high_generated)
    print(f"wrote {args.output}")
    print(f"wrote {args.high_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
