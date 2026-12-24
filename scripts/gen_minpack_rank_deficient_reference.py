# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["scipy==1.16.3", "numpy==2.3.5"]
# ///
"""Generate and check the hybrid-method characterization at rank-deficient starts (#149).

Run with ``uv run scripts/gen_minpack_rank_deficient_reference.py`` to write the
recorded SciPy 1.16.3 ``root(method="hybr")`` results, or add ``--check``.

A start with a rank-deficient Jacobian makes the last bits of the QR factors
decide the first trust-region step, so the path, the root reached and the call
counts can differ between hosts. ``--check`` therefore does not compare paths,
roots or counts. It compares the success flag, except on the recorded rows where
rounding decides it, and requires every run, committed and regenerated, to meet
the tolerances below.
"""

from __future__ import annotations

import argparse
import csv
import io
import itertools
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy import optimize

from reference_data import float_cell, header, parse_csv, vector_cell

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "crates/tsci-optimize/tests/data/minpack/rank_deficient.csv"
# Tolerances for every run: residual 2-norm (what the stop test supports; see
# "Residual bound" in the fixture README), max-norm distance to a root.
FNORM_TOL = 1e-6
ROOT_TOL = 1e-6
# MINPACK's slow-progress test (status 5) can fire on these rows although the
# iterate is a root to rounding; see the fixture README.
ROUNDING_STATUS_ROWS = {"003", "046", "047", "053", "054", "055"}


def pressure(q):
    p = 0.5 * q * q
    return np.array([p[1] - p[0], p[2] - p[0], p[3] - p[0], q.sum() - 4.0])


def pressure_jac(q):
    # The true Jacobian (SciPy's test callback has a zero pressure block; that
    # case is replayed from root.csv).
    return np.array([[-q[0], q[1], 0, 0], [-q[0], 0, q[2], 0], [-q[0], 0, 0, q[3]], [1, 1, 1, 1]], dtype=float)


def circle(x):
    return np.array([x[0] * x[0] + x[1] * x[1] - 2.0, x[0] - x[1]])


def circle_jac(x):
    return np.array([[2 * x[0], 2 * x[1]], [1.0, -1.0]])


def product(x):
    return np.array([x[0] * x[1] - 1.0, x[0] + x[1] - 2.5])


def product_jac(x):
    return np.array([[x[1], x[0]], [1.0, 1.0]])


def symmetric(x):
    a, b, c = x
    return np.array([a + b + c - 6.0, a * b + a * c + b * c - 11.0, a * b * c - 6.0])


def symmetric_jac(x):
    a, b, c = x
    return np.array([[1.0, 1.0, 1.0], [b + c, a + c, a + b], [b * c, a * c, a * b]])


SYSTEMS = {
    "pressure": (pressure, pressure_jac, [[1, 1, 1, 1], [2, 2, 2, -2], [2, 2, -2, 2], [2, -2, 2, 2], [-2, 2, 2, 2]]),
    "circle": (circle, circle_jac, [[1, 1], [-1, -1]]),
    "product": (product, product_jac, [[0.5, 2], [2, 0.5]]),
    "symmetric": (symmetric, symmetric_jac, [list(p) for p in itertools.permutations([1, 2, 3])]),
}

# Sizes of the perturbation off the rank-deficient set.
NEAR = [1e-1, 1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 1e-14]


def starts():
    """Yield (system, kind, x0) with kind in {exact, near, full}."""
    for x0 in ([2, 0, 2, 0], [1, 0, 1, 0], [3, 0, 1, 0], [0.5, 0, 3, 0], [2, 0, 0, 2], [4, 0, 0, 0], [0, 0, 0, 0]):
        yield "pressure", "exact", x0
    for d in NEAR:
        yield "pressure", "near", [2, d, 2, -d]
        yield "pressure", "near", [2, d, 2, d]
    for x0 in ([2, 1, 2, 1], [2, 0.5, 2, -0.5], [2, 0, 2, 1], [1.5, 0.5, 1.5, 0.5], [2, 2, 2, 2], [1, 2, 3, 4]):
        yield "pressure", "full", x0

    for a in (1.0, 0.5, 2.0, 5.0, 0.0):
        yield "circle", "exact", [a, -a]
    for d in NEAR:
        yield "circle", "near", [1 + d, -1 + d]
    for x0 in ([2, 0], [0.5, 0.25], [3, 1], [-2, -0.5]):
        yield "circle", "full", x0

    for a in (3.0, 0.5, 1.0, 10.0, 0.0, -2.0):
        yield "product", "exact", [a, a]
    for d in NEAR:
        yield "product", "near", [3 + d, 3 - d]
    for x0 in ([3, 1], [1, 3], [0.2, 4], [5, -1]):
        yield "product", "full", x0

    for x0 in ([2, 2, 5], [0.5, 0.5, 4], [4, 4, 0], [1, 5, 5], [0, 0, 0], [3, 3, 3]):
        yield "symmetric", "exact", x0
    for d in NEAR:
        yield "symmetric", "near", [2 + d, 2 - d, 5]
    for x0 in ([0, 2.5, 4], [1.2, 1.8, 3.3], [5, 1, 0], [-1, 2, 6]):
        yield "symmetric", "full", x0


def solve(system, jac, x0):
    fun, jacobian, roots = SYSTEMS[system]
    calls = [0, 0]

    def counted(x):
        calls[0] += 1
        return fun(x)

    def counted_jac(x):
        calls[1] += 1
        return jacobian(x)

    r = optimize.root(counted, np.array(x0, float), method="hybr", jac=counted_jac if jac == "jac" else None)
    return {
        "status": int(r.status),
        "success": int(r.success),
        "nfev": calls[0],
        "njev": calls[1],
        "fnorm": float(np.linalg.norm(fun(r.x))),
        "root_dist": float(min(np.max(np.abs(r.x - np.array(root))) for root in roots)),
    }


def rows():
    out = []
    for index, ((system, kind, x0), jac) in enumerate(itertools.product(starts(), ("fd", "jac"))):
        result = solve(system, jac, x0)
        out.append({
            "id": f"{index:03d}",
            "system": system,
            "kind": kind,
            "jac": jac,
            "x0": vector_cell(x0),
            **{k: float_cell(v) if isinstance(v, float) else v for k, v in result.items()},
        })
    return out


def render(new_rows):
    buf = io.StringIO(newline="")
    buf.write(header(
        "scripts/gen_minpack_rank_deficient_reference.py",
        scipy=scipy.__version__, numpy=np.__version__, python=platform.python_version(),
    ))
    buf.write("# root(method='hybr') results; nfev and njev count actual callback calls.\n")
    writer = csv.DictWriter(buf, fieldnames=list(new_rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(new_rows)
    return buf.getvalue()


def out_of_tolerance(row):
    if row["id"] in ROUNDING_STATUS_ROWS:
        if int(row["status"]) not in (1, 5):
            return True
    elif int(row["success"]) != 1:
        return True
    return not (float(row["fnorm"]) <= FNORM_TOL and float(row["root_dist"]) <= ROOT_TOL)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="compare regenerated rows with committed data")
    args = parser.parse_args()
    text = render(rows())
    if not args.check:
        DATA.write_text(text)
        print(f"wrote {DATA.relative_to(ROOT)}")
        return 0
    if not DATA.exists():
        print(f"missing committed reference data: {DATA}")
        return 1
    old_columns, old_rows = parse_csv(DATA.read_text())
    new_columns, new_rows = parse_csv(text)
    if old_columns != new_columns or len(old_rows) != len(new_rows):
        print(f"layout differs: {old_columns}/{len(old_rows)} vs {new_columns}/{len(new_rows)}")
        return 1
    bad = 0
    for old, new in zip(old_rows, new_rows):
        columns = ["id", "system", "kind", "jac", "x0"]
        if old["id"] not in ROUNDING_STATUS_ROWS:
            columns.append("success")
        for column in columns:
            if old[column] != new[column]:
                print(f"{old['id']}: {column} differs: committed={old[column]} regenerated={new[column]}")
                bad += 1
        for label, row in (("committed", old), ("regenerated", new)):
            if out_of_tolerance(row):
                print(f"{row['id']}: {label} run failed or out of tolerance: {row}")
                bad += 1
    if bad:
        return 1
    print(f"SciPy {scipy.__version__} rank-deficient characterization matches the committed data.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
