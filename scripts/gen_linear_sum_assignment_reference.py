# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["scipy==1.16.3", "numpy==2.3.5"]
# ///
"""Generate and check SciPy 1.16.3 ``linear_sum_assignment`` reference rows.

Run with ``uv run scripts/gen_linear_sum_assignment_reference.py`` to write
``crates/tsci-optimize/tests/data/linear_sum_assignment/cases.csv``, or add
``--check`` to regenerate in memory and compare without writing. The reference
code is pinned at SciPy commit ``b9105ccc2237f57acb1060202cd77f6dd264fb34``
(``scipy/optimize/rectangular_lsap/rectangular_lsap.cpp``, ``_lsap.c``).

Every column is compared exactly: the outcome, the assignment, and the cost
(the sum of the assigned entries in row order). SciPy's solver is
deterministic floating-point code with no reduction whose order depends on the
host, and NumPy's ``RandomState`` streams are fixed.

Cases:

- ``matching_*``: the five ``linear_sum_assignment_test_cases`` of
  ``scipy/sparse/csgraph/tests/test_matching.py`` (used by
  ``scipy/optimize/tests/test_linear_assignment.py``), with both signs
  (``sign = -1`` is ``maximize=True`` on the negated matrix) and transposed, as
  ``linear_sum_assignment_assertions`` runs them. They are copied here because
  SciPy's test modules import pytest.
- ``constant_8``, ``trivial_*``, ``nan``, ``neginf``, ``infeasible_inf``: the
  other cases of ``test_linear_assignment.py``.
- ``docstring``: the example of the ``linear_sum_assignment`` docstring.
- ``posinf_maximize`` and ``neginf_maximize``: under ``maximize=True`` SciPy
  negates before its validity test, so ``+inf`` is invalid and ``-inf`` is a
  forbidden assignment.
- ``uniform_*``, ``normal_*``, ``ties_*``: fixed-seed random matrices of
  several shapes, both directions; ``ties_*`` are small integers with many
  equal costs.
- ``sparse_*``: a smaller version of SciPy's
  ``test_two_methods_give_same_result_on_many_sparse_inputs``: integer costs on
  a random 25% of the entries, ``inf`` elsewhere, so some are infeasible.
- ``huge_*``: entries near the largest binary64, where the dual updates
  overflow.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import io
import math
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "crates/tsci-optimize/tests/data/linear_sum_assignment/cases.csv"
SCIPY_COMMIT = "b9105ccc2237f57acb1060202cd77f6dd264fb34"
COLUMNS = ["id", "nrows", "ncols", "maximize", "cost", "outcome", "row_ind", "col_ind", "total"]

INF = float("inf")
# scipy/sparse/csgraph/tests/test_matching.py, linear_sum_assignment_test_cases
MATCHING_CASES = [
    [[400, 150, 400], [400, 450, 600], [300, 225, 300]],
    [[400, 150, 400, 1], [400, 450, 600, 2], [300, 225, 300, 3]],
    [[10, 10, 8], [9, 8, 1], [9, 7, 4]],
    [[10, 10, 8, 11], [9, 8, 1, 1], [9, 7, 4, 10]],
    [[10, INF, INF], [INF, INF, 1], [INF, 7, INF]],
]


def cases():
    out = []

    def add(case_id, matrix, maximize=False):
        out.append((case_id, np.array(matrix, dtype=np.float64).reshape(np.shape(matrix)), maximize))

    for k, matrix in enumerate(MATCHING_CASES):
        for sign, name in ((1, "min"), (-1, "max")):
            cost = sign * np.array(matrix, dtype=np.float64)
            add(f"matching_{k}_{name}", cost, sign == -1)
            add(f"matching_{k}_{name}_t", cost.T.copy(), sign == -1)

    add("constant_8", np.ones((8, 8)))
    for nrows, ncols in ((0, 0), (2, 0), (0, 3)):
        add(f"trivial_{nrows}x{ncols}", np.empty((nrows, ncols)))
    add("nan", np.diag([np.nan, 1, 1]))
    add("neginf", np.diag([1, -np.inf, 1]))
    infeasible = np.identity(3)
    infeasible[:, 0] = np.inf
    add("infeasible_inf", infeasible)
    add("docstring", [[4, 1, 3], [2, 0, 5], [3, 2, 2]])
    add("posinf_maximize", np.diag([1, np.inf, 1]), True)
    add("neginf_maximize", [[1, -np.inf, 2], [3, 1, -np.inf], [-np.inf, 2, 5]], True)

    rng = np.random.RandomState(1234)
    shapes = [(1, 1), (1, 5), (5, 1), (2, 3), (3, 2), (4, 4), (6, 6), (10, 10), (7, 12), (12, 7), (25, 25), (30, 20), (20, 30)]
    for nrows, ncols in shapes:
        for maximize in (False, True):
            tag = "max" if maximize else "min"
            add(f"uniform_{nrows}x{ncols}_{tag}", rng.rand(nrows, ncols), maximize)
            add(f"normal_{nrows}x{ncols}_{tag}", 1e3 * rng.standard_normal((nrows, ncols)), maximize)
    for nrows, ncols in ((6, 6), (10, 10), (8, 12), (12, 8)):
        for maximize in (False, True):
            tag = "max" if maximize else "min"
            add(f"ties_{nrows}x{ncols}_{tag}", rng.randint(0, 4, (nrows, ncols)), maximize)
    for k in range(12):
        dense = np.full((15, 15), np.inf)
        mask = rng.rand(15, 15) < 0.25
        dense[mask] = rng.randint(1, 100, mask.sum())
        add(f"sparse_{k}", dense)
    big = np.finfo(np.float64).max
    add("huge_min", [[big, big / 2, 0.0], [big / 2, big, big], [0.0, big, big / 4]])
    add("huge_mixed", [[big, -big, 0.0], [-big, big, 1.0], [1.0, 0.0, -big]])
    return out


def cell(values):
    return ";".join(repr(float(v)) for v in values)


def rows():
    out = []
    for case_id, matrix, maximize in cases():
        nrows, ncols = matrix.shape
        row = {
            "id": case_id,
            "nrows": nrows,
            "ncols": ncols,
            "maximize": str(maximize).lower(),
            "cost": cell(matrix.ravel(order="C")),
        }
        try:
            row_ind, col_ind = linear_sum_assignment(matrix, maximize=maximize)
        except ValueError as error:
            message = str(error)
            outcome = {
                "matrix contains invalid numeric entries": "invalid",
                "cost matrix is infeasible": "infeasible",
            }[message]
            row.update(outcome=outcome, row_ind="", col_ind="", total="")
        else:
            total = 0.0
            for i, j in zip(row_ind, col_ind):
                total += float(matrix[i, j])
            row.update(
                outcome="ok",
                row_ind=";".join(str(int(i)) for i in row_ind),
                col_ind=";".join(str(int(j)) for j in col_ind),
                total=repr(total),
            )
        out.append(row)
    return out


def render() -> str:
    buf = io.StringIO(newline="")
    buf.write(
        f"# generated by scripts/gen_linear_sum_assignment_reference.py on {datetime.date.today().isoformat()}\n"
        f"# scipy {scipy.__version__} ({SCIPY_COMMIT[:7]}), numpy {np.__version__}, python {platform.python_version()}\n"
        "# scipy.optimize.linear_sum_assignment; cost is row-major (cost[i * ncols + j]); total sums the assigned entries in row order;\n"
        "# outcome ok | invalid ('matrix contains invalid numeric entries') | infeasible ('cost matrix is infeasible'); every column exact\n"
    )
    writer = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows())
    return buf.getvalue()


def data_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if not line.startswith("#")]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare with the committed CSV instead of writing it")
    args = parser.parse_args()
    actual = render()
    if not args.check:
        DATA.parent.mkdir(parents=True, exist_ok=True)
        DATA.write_text(actual)
        print(f"wrote {DATA.relative_to(ROOT)} ({len(data_lines(actual)) - 1} cases)")
        return 0
    expected = data_lines(DATA.read_text())
    generated = data_lines(actual)
    if expected[0] != generated[0]:
        print(f"header differs: {expected[0]!r} vs {generated[0]!r}")
        return 1
    expected_rows = {row["id"]: row for row in csv.DictReader(io.StringIO("\n".join(expected)))}
    generated_rows = {row["id"]: row for row in csv.DictReader(io.StringIO("\n".join(generated)))}
    failures = []
    if expected_rows.keys() != generated_rows.keys():
        failures.append(f"case ids differ: {sorted(expected_rows.keys() ^ generated_rows.keys())}")
    for case_id in sorted(expected_rows.keys() & generated_rows.keys()):
        for column in COLUMNS:
            want, got = expected_rows[case_id][column], generated_rows[case_id][column]
            if want != got:
                failures.append(f"{case_id}.{column}: committed {want[:80]!r}, regenerated {got[:80]!r}")
    if failures:
        print("\n".join(failures))
        return 1
    print(f"{len(expected_rows)} cases match the committed CSV exactly")
    return 0


if __name__ == "__main__":
    sys.exit(main())
