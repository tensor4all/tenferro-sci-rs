# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["scipy==1.16.3", "numpy==2.3.5"]
# ///
"""Generate bounded L-BFGS-B reference runs from SciPy 1.16.3.

Run from the repository root:

    uv run scripts/gen_minimize_lbfgsb_reference.py
    uv run scripts/gen_minimize_lbfgsb_reference.py --check

The objective and gradient calls, accepted iterates, and final report come from
scipy.optimize.minimize(method="L-BFGS-B"). SciPy 1.16.3 is pinned above; the
commit is b9105ccc2237f57acb1060202cd77f6dd264fb34. The saved files include
the generation date and Python, SciPy, and NumPy versions. Regeneration is a
separate commit from the optimizer implementation.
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
import scipy.optimize as so

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "crates" / "tsci-optimize" / "tests" / "data" / "lbfgsb"

SCIPY_REPRO_RTOL = 1e-8
OPTIONS = {
    "maxcor": 10,
    "ftol": 0.0,
    "gtol": 1e-8,
    "maxfun": 1000,
    "maxiter": 500,
    "maxls": 20,
}


def rosen(x):
    return float(so.rosen(x)), np.asarray(so.rosen_der(x), dtype=float)


def active_quadratic(x):
    delta = np.asarray(x, dtype=float) - np.array([2.0, -1.0])
    return 0.5 * float(delta @ delta), delta


def interior_quadratic(x):
    delta = np.asarray(x, dtype=float) - np.array([0.3, -0.4])
    return 0.5 * float(delta @ delta), delta


def outside_quadratic(x):
    delta = np.asarray(x, dtype=float) - np.array([0.25, 0.5])
    return 0.5 * float(delta @ delta), delta


CASES = (
    {
        "id": "bounded_rosenbrock",
        "problem": "rosen2",
        "x0": [-1.2, 1.0],
        "bounds": [(0.0, 2.0), (0.0, 3.0)],
    },
    {
        "id": "active_bound_quadratic",
        "problem": "active_quadratic",
        "x0": [0.0, 0.0],
        "bounds": [(-0.5, 0.5), (None, None)],
    },
    {
        "id": "inactive_bounds_quadratic",
        "problem": "interior_quadratic",
        "x0": [1.0, 1.0],
        "bounds": [(-2.0, 2.0), (-2.0, 2.0)],
    },
    {
        "id": "partial_bounds_quadratic",
        "problem": "interior_quadratic",
        "x0": [1.0, 1.0],
        "bounds": [(-2.0, None), (None, 2.0)],
    },
    {
        "id": "start_outside_box",
        "problem": "outside_quadratic",
        "x0": [-3.0, 4.0],
        "bounds": [(-1.0, 2.0), (-2.0, 1.0)],
    },
)

PROBLEMS = {
    "rosen2": rosen,
    "active_quadratic": active_quadratic,
    "interior_quadratic": interior_quadratic,
    "outside_quadratic": outside_quadratic,
}


def f64(value) -> str:
    return repr(float(value))


def vector(value) -> str:
    return ";".join(f64(x) for x in value)


def bound_text(bounds) -> str:
    return ";".join(
        f"{('-inf' if lower is None else f64(lower))}:{('inf' if upper is None else f64(upper))}"
        for lower, upper in bounds
    )


def run_case(case):
    objective = PROBLEMS[case["problem"]]
    calls = []
    accepted = []

    def logged(x):
        value, gradient = objective(x)
        x = np.asarray(x, dtype=float).copy()
        gradient = np.asarray(gradient, dtype=float).copy()
        calls.append((x, float(value), gradient))
        return value, gradient

    def callback(intermediate_result):
        x = np.asarray(intermediate_result.x, dtype=float).copy()
        # SciPy's callback OptimizeResult contains x and fun, but does not
        # promise a jac entry. Recover the gradient from the matching logged
        # objective call without invoking the objective an extra time.
        for called_x, value, gradient in reversed(calls):
            if np.array_equal(x, called_x):
                accepted.append((x, float(intermediate_result.fun), gradient.copy()))
                break
        else:
            raise AssertionError(f"accepted point was not evaluated: {x!r}")

    result = so.minimize(
        logged,
        np.asarray(case["x0"], dtype=float),
        jac=True,
        method="L-BFGS-B",
        bounds=case["bounds"],
        callback=callback,
        options=dict(OPTIONS),
    )
    assert len(calls) == result.nfev, (case["id"], len(calls), result.nfev)
    assert len(accepted) == result.nit, (case["id"], len(accepted), result.nit)

    run_row = {
        "id": case["id"],
        "problem": case["problem"],
        "x0": vector(case["x0"]),
        "bounds": bound_text(case["bounds"]),
        "options": ";".join(f"{key}={value!r}" for key, value in OPTIONS.items()),
        "nit": str(result.nit),
        "nfev": str(result.nfev),
        "status": str(result.status),
        "termination": termination_name(result.message),
        "message": str(result.message).replace(",", ";"),
        "x": vector(result.x),
        "fun": f64(result.fun),
        "jac": vector(result.jac),
    }
    eval_rows = [
        {
            "id": case["id"],
            "eval": str(i),
            "x": vector(x),
            "fun": f64(value),
            "jac": vector(gradient),
            "accepted_iter": str(accepted_index(x, accepted)),
        }
        for i, (x, value, gradient) in enumerate(calls)
    ]
    iterate_rows = [
        {
            "id": case["id"],
            "iter": str(i + 1),
            "x": vector(x),
            "fun": f64(value),
            "jac": vector(gradient),
        }
        for i, (x, value, gradient) in enumerate(accepted)
    ]
    return run_row, eval_rows, iterate_rows


def accepted_index(x, accepted):
    for i, (accepted_x, _, _) in enumerate(accepted, 1):
        if np.array_equal(x, accepted_x):
            return str(i)
    return "none"


def termination_name(message):
    message = str(message)
    if "PROJECTED GRADIENT" in message:
        return "grad_tol"
    if "RELATIVE REDUCTION" in message:
        return "f_tol"
    if "ITERATIONS REACHED LIMIT" in message:
        return "max_iter"
    if "EVALUATIONS EXCEEDS LIMIT" in message:
        return "max_eval"
    if "ABNORMAL_TERMINATION" in message:
        return "line_search_failed"
    raise AssertionError(f"unmapped SciPy termination: {message}")


def render(filename, fields, rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    header = (
        f"# generated by scripts/gen_minimize_lbfgsb_reference.py on {datetime.date.today().isoformat()}\n"
        f"# scipy {scipy.__version__}, numpy {np.__version__}, python {platform.python_version()}\n"
        f"# comparison tolerance: SCIPY_REPRO_RTOL={SCIPY_REPRO_RTOL:g} per component, scaled by max(1, |a|, |b|)\n"
        f"# source: SciPy v1.16.3, commit b9105ccc2237f57acb1060202cd77f6dd264fb34\n"
    )
    return header + buffer.getvalue()


def parse(text):
    rows = [line for line in text.splitlines() if line and not line.startswith("#")]
    return list(csv.DictReader(rows))


FLOAT_FIELDS = {"x", "fun", "jac"}
EXACT_FIELDS = {
    "id",
    "problem",
    "x0",
    "bounds",
    "options",
    "nit",
    "nfev",
    "status",
    "termination",
    "message",
    "eval",
    "accepted_iter",
    "iter",
}


def float_vector(value):
    return [float(part) for part in value.split(";")]


def compare_file(path, expected_text):
    if not path.exists():
        print(f"missing reference file: {path.relative_to(ROOT)}")
        return False
    old_rows, new_rows = parse(path.read_text()), parse(expected_text)
    if len(old_rows) != len(new_rows):
        print(f"{path.name}: row count {len(old_rows)} != {len(new_rows)}")
        return False
    okay = True
    for index, (old, new) in enumerate(zip(old_rows, new_rows)):
        if old.keys() != new.keys():
            print(f"{path.name}[{index}]: columns changed")
            return False
        for field in old:
            if field in EXACT_FIELDS and old[field] != new[field]:
                print(f"{path.name}[{index}].{field}: {old[field]!r} != {new[field]!r}")
                okay = False
            elif field in FLOAT_FIELDS:
                old_values, new_values = float_vector(old[field]), float_vector(new[field])
                if len(old_values) != len(new_values):
                    print(f"{path.name}[{index}].{field}: vector lengths differ")
                    okay = False
                    continue
                for component, (a, b) in enumerate(zip(old_values, new_values)):
                    scale = max(1.0, abs(a), abs(b))
                    error = abs(a - b) / scale
                    if not math.isfinite(error) or error > SCIPY_REPRO_RTOL:
                        print(
                            f"{path.name}[{index}].{field}[{component}]: "
                            f"{a:.17e} != {b:.17e}; scaled error {error:.3e} "
                            f"> {SCIPY_REPRO_RTOL:.3e}"
                        )
                        okay = False
    if okay:
        print(f"{path.name}: {len(old_rows)} rows match (SCIPY_REPRO_RTOL={SCIPY_REPRO_RTOL:g})")
    return okay


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="compare regenerated rows; write nothing")
    args = parser.parse_args(argv)

    run_rows, eval_rows, iterate_rows = [], [], []
    for case in CASES:
        run_row, case_evals, case_iterates = run_case(case)
        run_rows.append(run_row)
        eval_rows.extend(case_evals)
        iterate_rows.extend(case_iterates)

    outputs = {
        "runs.csv": render(
            "runs.csv",
            ["id", "problem", "x0", "bounds", "options", "nit", "nfev", "status", "termination", "message", "x", "fun", "jac"],
            run_rows,
        ),
        "evals.csv": render(
            "evals.csv",
            ["id", "eval", "x", "fun", "jac", "accepted_iter"],
            eval_rows,
        ),
        "iterates.csv": render(
            "iterates.csv",
            ["id", "iter", "x", "fun", "jac"],
            iterate_rows,
        ),
    }
    if args.check:
        okay = True
        for filename, content in outputs.items():
            okay = compare_file(DATA / filename, content) and okay
        if not okay:
            return 1
        print("all bounded L-BFGS-B references match")
        return 0

    DATA.mkdir(parents=True, exist_ok=True)
    for filename, content in outputs.items():
        path = DATA / filename
        path.write_text(content)
        print(f"wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
