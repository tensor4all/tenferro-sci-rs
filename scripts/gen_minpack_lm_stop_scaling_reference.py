# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["scipy==1.16.3", "numpy==2.3.5"]
# ///
"""Generate and check the Levenberg-Marquardt scaling, radius and stop-code references (#289).

Run with ``uv run scripts/gen_minpack_lm_stop_scaling_reference.py`` to write the
recorded SciPy 1.16.3 results of ``leastsq``, ``root(method="lm")`` and
``least_squares(method="lm")``, or add ``--check``.

Three groups of rows:

* ``scale``: a system in which a Jacobian column of norm below one becomes zero
  at a later Jacobian.
* ``radius``: a system in which a retry after a rejected first step is shorter
  than the trust radius.
* ``stop``: all tolerances zero, so that status 6, 7 or 8 fires; each is run
  without a limit and with ``maxfev`` equal to the evaluation at which it fires.

Status, call count, final point and every solver evaluation point are recorded.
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
DATA = ROOT / "crates/tsci-optimize/tests/data/minpack/lm_stop_scaling.csv"
# Points, per component, relative with a floor of one (fixture README).
POINT_TOL = 1e-6
SMALL = 1e-3


def hinge_square(x1):
    return x1 * x1 if x1 > 0 else 0.0


def hinge_slope(x1):
    return 2.0 * x1 if x1 > 0 else 0.0


def rooted(x):
    h = hinge_square(x[1])
    return np.array([x[0] * x[0] * x[0] + x[0] - 1.0 + SMALL * h, SMALL * (h - 0.75 + x[0])])


def rooted_jac(x):
    d = hinge_slope(x[1])
    return np.array([[3.0 * x[0] * x[0] + 1.0, SMALL * d], [SMALL, SMALL * d]])


# The third variable is unused, so its column is zero from the start.
def unused(x):
    return np.array([np.arctan(4.69 * x[0]) + 1.4 * x[1], np.arctan(4.69 * x[1]) - 1.4 * x[0] * x[0] + 0.3, 0.5])


def unused_jac(x):
    return np.array([
        [4.69 / (1.0 + 4.69 * 4.69 * x[0] * x[0]), 1.4, 0.0],
        [-2.0 * 1.4 * x[0], 4.69 / (1.0 + 4.69 * 4.69 * x[1] * x[1]), 0.0],
        [0.0, 0.0, 0.0],
    ])


# One variable and a constant second residual. The first trial is rejected with
# an actual reduction of exactly zero and a predicted one of 1/offset^2; the
# cosine between the residual and the column is 1/offset.
def offset_1e9(x):
    return np.array([x[0] - 1.0, 1e9])


def offset_1e18(x):
    return np.array([x[0] - 1.0, 1e18])


def offset_jac(x):
    return np.array([[1.0], [0.0]])


# With factor 1e-17 the first radius is below the spacing of doubles at x0.
def short_step(x):
    return np.array([x[0] - 1.000001])


def short_step_jac(x):
    return np.array([[1.0]])


SYSTEMS = {
    "rooted": (rooted, rooted_jac),
    "unused": (unused, unused_jac),
    "offset_1e9": (offset_1e9, offset_jac),
    "offset_1e18": (offset_1e18, offset_jac),
    "short_step": (short_step, short_step_jac),
}

# id, group, system, api, mode, factor, zero tolerances, maxfev, x0
CASES = [
    ("scale_leastsq", "scale", "rooted", "leastsq", "jac", 100.0, False, None, [0.14, 0.58]),
    ("scale_root", "scale", "rooted", "root", "jac", 100.0, False, None, [0.14, 0.58]),
    ("scale_least_squares", "scale", "rooted", "least_squares", "jac", 100.0, False, None, [0.14, 0.58]),
    ("radius_leastsq", "radius", "unused", "leastsq", "jac", 3.0, False, None, [1.1, 0.16, 0.0]),
    ("radius_root", "radius", "unused", "root", "jac", 3.0, False, None, [1.1, 0.16, 0.0]),
    ("stop_6_leastsq_free", "stop", "offset_1e9", "leastsq", "jac", 100.0, True, None, [2.0]),
    ("stop_6_leastsq_cap", "stop", "offset_1e9", "leastsq", "jac", 100.0, True, 2, [2.0]),
    ("stop_6_root_free", "stop", "offset_1e9", "root", "jac", 100.0, True, None, [2.0]),
    ("stop_6_root_cap", "stop", "offset_1e9", "root", "jac", 100.0, True, 2, [2.0]),
    ("stop_7_leastsq_free", "stop", "short_step", "leastsq", "jac", 1e-17, True, None, [1.0]),
    ("stop_7_leastsq_cap", "stop", "short_step", "leastsq", "jac", 1e-17, True, 2, [1.0]),
    ("stop_7_root_free", "stop", "short_step", "root", "jac", 1e-17, True, None, [1.0]),
    ("stop_7_root_cap", "stop", "short_step", "root", "jac", 1e-17, True, 2, [1.0]),
    ("stop_8_leastsq_free", "stop", "offset_1e18", "leastsq", "jac", 100.0, True, None, [2.0]),
    ("stop_8_leastsq_cap", "stop", "offset_1e18", "leastsq", "jac", 100.0, True, 2, [2.0]),
    ("stop_8_root_free", "stop", "offset_1e18", "root", "jac", 100.0, True, None, [2.0]),
    ("stop_8_root_cap", "stop", "offset_1e18", "root", "jac", 100.0, True, 2, [2.0]),
]


def run(system, api, mode, factor, zero, max_nfev, x0):
    fun, jac = SYSTEMS[system]
    calls = []

    def recorded(x):
        calls.append(np.array(x, dtype=float))
        return fun(x)

    derivative = jac if mode == "jac" else None
    tol = dict(ftol=0.0, xtol=0.0, gtol=0.0) if zero else {}
    x0 = np.array(x0, dtype=float)
    if api == "leastsq":
        cap = {} if max_nfev is None else {"maxfev": max_nfev}
        x, _, info, _, status = optimize.leastsq(
            recorded, x0, Dfun=derivative, full_output=True, factor=factor, **tol, **cap
        )
        # Two wrapper calls at x0 precede the solver's own.
        return int(status), int(info["nfev"]), x, calls[2:]
    if api == "root":
        cap = {} if max_nfev is None else {"maxiter": max_nfev}
        result = optimize.root(
            recorded, x0, jac=derivative, method="lm", options={"factor": factor, **tol, **cap}
        )
        return int(result.status), len(calls) - 2, result.x, calls[2:]
    assert api == "least_squares" and mode == "jac" and not zero and max_nfev is None and factor == 100.0
    result = optimize.least_squares(recorded, x0, jac=derivative, method="lm")
    return int(result.status), int(result.nfev), result.x, calls


def rows():
    result = []
    for case_id, group, system, api, mode, factor, zero, max_nfev, x0 in CASES:
        status, nfev, x, points = run(system, api, mode, factor, zero, max_nfev, x0)
        result.append({
            "id": case_id,
            "group": group,
            "system": system,
            "api": api,
            "mode": mode,
            "factor": repr(float(factor)),
            "tol": "zero" if zero else "default",
            "max_nfev": "none" if max_nfev is None else str(max_nfev),
            "x0": vector_cell(x0),
            "status": str(status),
            "nfev": str(nfev),
            "x": vector_cell(x),
            "points": vector_cell(np.concatenate(points)),
        })
    return result


def render(values):
    out = io.StringIO()
    out.write(header("scripts/gen_minpack_lm_stop_scaling_reference.py",
                     scipy=scipy.__version__, numpy=np.__version__,
                     python=platform.python_version()))
    writer = csv.DictWriter(out, fieldnames=list(values[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(values)
    return out.getvalue()


def differs(old, new):
    a, b = old.split(";"), new.split(";")
    return len(a) != len(b) or any(
        not abs(float(x) - float(y)) <= POINT_TOL * max(1.0, abs(float(y))) for x, y in zip(a, b)
    )


def check(values):
    print(f"runner: scipy {scipy.__version__}, numpy {np.__version__}")
    _, committed = parse_csv(DATA.read_text())
    failures = []
    if [row["id"] for row in committed] != [row["id"] for row in values]:
        failures.append("row ids differ")
    else:
        for old, new in zip(committed, values):
            for key, value in new.items():
                if key in ("x", "points"):
                    changed = differs(old[key], value)
                else:
                    changed = old[key] != value
                if changed:
                    failures.append(f"{new['id']}: {key} {old[key]} != regenerated {value}")
    for failure in failures:
        print(failure)
    print(f"{len(values)} rows, {len(failures)} differences")
    return 1 if failures else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    values = rows()
    if args.check:
        sys.exit(check(values))
    DATA.write_text(render(values))
    print(f"wrote {len(values)} rows")


if __name__ == "__main__":
    main()
