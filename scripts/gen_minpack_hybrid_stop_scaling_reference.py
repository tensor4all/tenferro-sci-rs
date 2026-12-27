# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["scipy==1.16.3", "numpy==2.3.5"]
# ///
"""Generate and check the hybrid scaling and stop-code references (#279).

Run with ``uv run scripts/gen_minpack_hybrid_stop_scaling_reference.py`` to write
the recorded SciPy 1.16.3 ``root(method="hybr")`` results, or add ``--check``.

Three groups of rows:

* ``path``: systems with a root in which a Jacobian column of norm below one
  becomes zero at a later Jacobian. Status, call count and every evaluation
  point are recorded.
* ``stop``: one unknown, no real root, with ``maxfev`` equal to the evaluation at
  which the slow-progress test (status 4 or 5) fires, so that two stop tests
  hold at once. Status, call count and every evaluation point are recorded.
* ``no_root``: two unknowns, no real root. Only status and success are compared;
  the path runs far along a rank-deficient direction, so points and counts are
  recorded as ``none``.
"""

from __future__ import annotations

import argparse
import csv
import io
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy import optimize

from reference_data import header, parse_csv, vector_cell

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "crates/tsci-optimize/tests/data/minpack/hybrid_stop_scaling.csv"
# Evaluation points, per component, relative with a floor of one (fixture README).
POINT_TOL = 1e-6
SMALL = 1e-3


def hinge_square(x1):
    return x1 * x1 if x1 > 0 else 0.0


def hinge_slope(x1):
    return 2.0 * x1 if x1 > 0 else 0.0


def rooted(x):
    h = hinge_square(x[1])
    return np.array([x[0] * x[0] * x[0] + x[0] - 1.0 + SMALL * h, SMALL * (h - 0.75 + x[0])])


def rootless(x):
    h = hinge_square(x[1])
    return np.array([x[0] * x[0] * x[0] + x[0] - 1.0 + SMALL * h, SMALL * (h - 0.25) + SMALL * x[0]])


def hinge_jac(x):
    d = hinge_slope(x[1])
    return np.array([[3.0 * x[0] * x[0] + 1.0, SMALL * d], [SMALL, SMALL * d]])


SYSTEMS = {
    "rooted": (rooted, hinge_jac),
    "rootless": (rootless, hinge_jac),
    "square_plus_one": (lambda x: np.array([x[0] * x[0] + 1.0]), lambda x: np.array([[2.0 * x[0]]])),
    "fourth_plus_one": (
        lambda x: np.array([x[0] * x[0] * x[0] * x[0] + 1.0]),
        lambda x: np.array([[4.0 * x[0] * x[0] * x[0]]]),
    ),
    "square_plus_hundredth": (lambda x: np.array([x[0] * x[0] + 0.01]), lambda x: np.array([[2.0 * x[0]]])),
}

# (id, group, system, jac, maxfev, x0)
CASES = [
    ("path_jac_3_3", "path", "rooted", "jac", None, [3.0, 3.0]),
    ("path_jac_2_1", "path", "rooted", "jac", None, [2.0, 1.0]),
    ("path_fd_3_2", "path", "rooted", "fd", None, [3.0, 2.0]),
    ("path_fd_3_5", "path", "rooted", "fd", None, [3.0, 5.0]),
    ("stop_jac_4_over_2", "stop", "square_plus_one", "jac", 22, [0.5]),
    ("stop_fd_4_over_2", "stop", "square_plus_one", "fd", 29, [0.5]),
    ("stop_jac_4_over_2_b", "stop", "square_plus_hundredth", "jac", 32, [3.0]),
    ("stop_jac_5_over_2", "stop", "fourth_plus_one", "jac", 13, [1.0]),
    ("stop_fd_5_over_2", "stop", "square_plus_one", "fd", 14, [1.0]),
    ("no_root_jac_a", "no_root", "rootless", "jac", None, [-2.4210976089815226, 0.01990269911070127]),
    ("no_root_jac_b", "no_root", "rootless", "jac", None, [-1.3916975834048686, 0.010197619906171063]),
]


def solve(case):
    name, group, system, jac, maxfev, x0 = case
    fun, jacobian = SYSTEMS[system]
    points = []

    def recorded(x):
        points.append(x.copy())
        return fun(x)

    r = optimize.root(
        recorded,
        np.array(x0, float),
        method="hybr",
        jac=jacobian if jac == "jac" else None,
        options={} if maxfev is None else {"maxfev": maxfev},
    )
    # The first two calls are the Python and C wrappers' checks at x0.
    kernel = points[2:]
    replayed = group != "no_root"
    return {
        "id": name,
        "group": group,
        "system": system,
        "jac": jac,
        "maxfev": "none" if maxfev is None else maxfev,
        "x0": vector_cell(x0),
        "status": int(r.status),
        "success": int(r.success),
        "calls": len(points) if replayed else "none",
        "points": vector_cell(np.concatenate(kernel)) if replayed else "none",
    }


def render(new_rows):
    buf = io.StringIO(newline="")
    buf.write(header(
        "scripts/gen_minpack_hybrid_stop_scaling_reference.py",
        scipy=scipy.__version__, numpy=np.__version__, python=platform.python_version(),
    ))
    buf.write("# calls: all SciPy residual calls; points: those after the two wrapper calls.\n")
    writer = csv.DictWriter(buf, fieldnames=list(new_rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(new_rows)
    return buf.getvalue()


def points_differ(old, new):
    if old == "none" or new == "none":
        return old != new
    a = [float(v) for v in old.split(";")]
    b = [float(v) for v in new.split(";")]
    return len(a) != len(b) or any(not abs(p - q) <= POINT_TOL * max(1.0, abs(p)) for p, q in zip(a, b))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="compare regenerated rows with committed data")
    args = parser.parse_args()
    text = render([solve(case) for case in CASES])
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
        for column in new_columns:
            differs = points_differ(old[column], new[column]) if column == "points" else old[column] != new[column]
            if differs:
                print(f"{old['id']}: {column} differs: committed={old[column]} regenerated={new[column]}")
                bad += 1
    if bad:
        return 1
    print(f"SciPy {scipy.__version__} hybrid scaling and stop-code data match the committed rows.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
