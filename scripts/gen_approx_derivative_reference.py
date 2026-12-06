# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["scipy==1.16.3", "numpy==2.3.5"]
# ///
"""Generate SciPy 1.16.3 finite-difference and check_grad references.

Run from the repository root:

    uv run scripts/gen_approx_derivative_reference.py
    uv run scripts/gen_approx_derivative_reference.py --check

SciPy source: optimize/_optimize.py and optimize/_numdiff.py at
b9105ccc2237f57acb1060202cd77f6dd264fb34.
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
from scipy.optimize._numdiff import approx_derivative

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "crates" / "tsci-optimize" / "tests" / "data" / "finite_diff"
# NumPy and Rust libm operations can differ by one ulp in callback values; dividing by a step
# near sqrt(eps) can amplify that difference. A linear case pins the rounded-displacement rule.
SCIPY_REPRO_RTOL = 2e-8


def quadratic(x):
    return x[0] ** 2 + 3.0 * x[1] - 0.5 * x[1] ** 2


def linear(x):
    return x[0]


def vector_map(x):
    return np.array([x[0] ** 2 + x[1], x[0] * x[1] + np.sin(x[1])])


def bounded_map(x):
    return np.array([x[0] ** 2 + 2.0 * x[1], x[0] * x[1]])


def complex_map(x):
    return np.array([np.exp(x[0]) * np.cos(x[1]), x[0] ** 2 + x[1]])


def check_func(x):
    return x[0] ** 2 - 0.5 * x[1] ** 3


def check_grad(x):
    return np.array([2.0 * x[0], -1.5 * x[1] ** 2])


def vector_check_grad(x):
    return np.array([[2.0 * x[0], 1.0], [x[1], x[0] + np.cos(x[1])]])


CASES = (
    {
        "id": "approx_fprime_scalar_signed_abs",
        "api": "approx_fprime",
        "problem": "quadratic",
        "x0": [0.25, -0.75],
        "epsilon": [1e-6, -3e-6],
    },
    {
        "id": "approx_fprime_vector_default",
        "api": "approx_fprime",
        "problem": "vector_map",
        "x0": [0.2, -0.7],
        "epsilon": None,
    },
    {
        "id": "three_point_vector_default",
        "api": "approx_derivative",
        "problem": "vector_map",
        "x0": [0.2, -0.7],
        "method": "3-point",
        "rel_step": None,
        "abs_step": None,
        "bounds": None,
    },
    {
        "id": "two_point_signed_relative",
        "api": "approx_derivative",
        "problem": "quadratic",
        "x0": [2.0, -3.0],
        "method": "2-point",
        "rel_step": [0.01, 0.02],
        "abs_step": None,
        "bounds": None,
    },
    {
        "id": "rounded_dx_fallback",
        "api": "approx_derivative",
        "problem": "square",
        "x0": [1e16],
        "method": "2-point",
        "rel_step": None,
        "abs_step": [0.1],
        "bounds": None,
    },
    {
        "id": "approx_fprime_actual_rounded_dx",
        "api": "approx_fprime",
        "problem": "linear",
        "x0": [0.7],
        "epsilon": [1e-16],
    },
    {
        "id": "bounded_three_point_one_sided",
        "api": "approx_derivative",
        "problem": "bounded_map",
        "x0": [0.0, 0.95],
        "method": "3-point",
        "rel_step": None,
        "abs_step": [0.1, 0.1],
        "bounds": ([0.0, -1.0], [1.0, 1.0]),
    },
    {
        "id": "bounded_three_point_central_threshold",
        "api": "approx_derivative",
        "problem": "square",
        "x0": [0.25],
        "method": "3-point",
        "rel_step": None,
        "abs_step": [0.2],
        "bounds": ([0.0], [1.0]),
    },
    {
        "id": "complex_step_default",
        "api": "approx_derivative",
        "problem": "complex_map",
        "x0": [0.4, -0.6],
        "method": "cs",
        "rel_step": None,
        "abs_step": None,
        "bounds": None,
    },
    {
        "id": "check_grad_all",
        "api": "check_grad",
        "problem": "check_func",
        "x0": [1.5, -1.5],
        "epsilon": None,
        "direction": "all",
    },
    {
        "id": "check_grad_vector_all",
        "api": "check_grad",
        "problem": "vector_map",
        "x0": [0.2, -0.7],
        "epsilon": None,
        "direction": "all",
    },
    {
        "id": "check_grad_direction",
        "api": "check_grad",
        "problem": "check_func",
        "x0": [1.5, -1.5],
        "epsilon": None,
        "direction": "random",
        "seed": 13,
    },
)

FUNCTIONS = {
    "quadratic": quadratic,
    "linear": linear,
    "vector_map": vector_map,
    "bounded_map": bounded_map,
    "complex_map": complex_map,
    "square": lambda x: x[0] ** 2,
    "check_func": check_func,
}

GRADIENTS = {
    "check_func": check_grad,
    "vector_map": vector_check_grad,
}


def encode_numbers(values):
    values = np.asarray(values).reshape(-1)
    if np.iscomplexobj(values):
        return ";".join(f"{float(v.real)!r}:{float(v.imag)!r}" for v in values)
    return ";".join(repr(float(v)) for v in values)


def encode_steps(values):
    if values is None:
        return "none"
    if np.isscalar(values):
        return repr(float(values))
    return encode_numbers(values)


def encode_bounds(bounds):
    if bounds is None:
        return "none"
    lower, upper = bounds
    return ";".join(
        f"{float(lo)!r}:{float(hi)!r}" for lo, hi in zip(lower, upper)
    )


def run_case(case):
    function = FUNCTIONS[case["problem"]]
    calls = []

    def logged(x):
        value = function(x)
        calls.append((np.asarray(x).copy(), np.asarray(value).copy()))
        return value

    direction = ""
    check_error = ""
    if case["api"] == "approx_fprime":
        epsilon = case["epsilon"]
        jacobian = so.approx_fprime(np.asarray(case["x0"]), logged, epsilon)
    elif case["api"] == "approx_derivative":
        bounds = case["bounds"]
        if bounds is None:
            bounds = (-np.inf, np.inf)
        jacobian = approx_derivative(
            logged,
            np.asarray(case["x0"]),
            method=case["method"],
            rel_step=case["rel_step"],
            abs_step=case["abs_step"],
            bounds=bounds,
        )
    else:
        epsilon = case["epsilon"]
        analytic_gradient = GRADIENTS[case["problem"]]
        if case["direction"] == "random":
            rng = np.random.default_rng(case["seed"])
            direction_values = rng.standard_normal(size=len(case["x0"]))
            direction = encode_numbers(direction_values)
            error = so.check_grad(
                logged,
                analytic_gradient,
                np.asarray(case["x0"]),
                epsilon=epsilon if epsilon is not None else np.sqrt(np.finfo(float).eps),
                direction="random",
                rng=case["seed"],
            )
        else:
            error = so.check_grad(
                logged,
                analytic_gradient,
                np.asarray(case["x0"]),
                epsilon=epsilon if epsilon is not None else np.sqrt(np.finfo(float).eps),
                direction="all",
            )
        check_error = repr(float(error))
        jacobian = np.empty((1, 0))

    jacobian = np.asarray(jacobian)
    if jacobian.ndim == 1:
        jacobian = jacobian.reshape(1, -1)
    if case["api"] == "check_grad":
        jac_text = ""
    else:
        jac_text = encode_numbers(jacobian.ravel(order="F"))

    run = {
        "id": case["id"],
        "api": case["api"],
        "problem": case["problem"],
        "x0": encode_numbers(case["x0"]),
        "method": case.get("method", ""),
        "rel_step": encode_steps(case.get("rel_step")),
        "abs_step": encode_steps(case.get("abs_step")),
        "epsilon": encode_steps(case.get("epsilon")),
        "bounds": encode_bounds(case.get("bounds")),
        "jac": jac_text,
        "check_error": check_error,
        "direction": direction,
        "nfev": str(len(calls)),
    }
    evals = [
        {
            "id": case["id"],
            "eval": str(i),
            "x": encode_numbers(x),
            "value": encode_numbers(value),
        }
        for i, (x, value) in enumerate(calls)
    ]
    return run, evals


def render(fields, rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    header = (
        f"# generated by scripts/gen_approx_derivative_reference.py on {datetime.date.today().isoformat()}\n"
        f"# scipy {scipy.__version__}, numpy {np.__version__}, python {platform.python_version()}\n"
        f"# source: SciPy v1.16.3, commit b9105ccc2237f57acb1060202cd77f6dd264fb34\n"
        f"# float comparison: SCIPY_REPRO_RTOL={SCIPY_REPRO_RTOL:g}, scaled by max(1, |a|, |b|)\n"
        "# Jacobian values are serialized column-major.\n"
    )
    return header + buffer.getvalue()


def data_rows(text):
    return list(csv.DictReader(line for line in text.splitlines() if line and not line.startswith("#")))


FLOAT_FIELDS = {"jac", "check_error", "x", "value"}
EXACT_FIELDS = {
    "id", "api", "problem", "x0", "method", "rel_step", "abs_step", "epsilon",
    "bounds", "direction", "nfev", "eval",
}


def parse_numbers(value):
    if not value:
        return []
    result = []
    for entry in value.split(";"):
        if ":" in entry:
            real, imag = entry.split(":", 1)
            result.extend((float(real), float(imag)))
        else:
            result.append(float(entry))
    return result


def compare_file(path, expected_text):
    if not path.exists():
        print(f"missing reference file: {path.relative_to(ROOT)}")
        return False
    old_rows, new_rows = data_rows(path.read_text()), data_rows(expected_text)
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
                old_values, new_values = parse_numbers(old[field]), parse_numbers(new[field])
                if len(old_values) != len(new_values):
                    print(f"{path.name}[{index}].{field}: value counts differ")
                    okay = False
                    continue
                for component, (a, b) in enumerate(zip(old_values, new_values)):
                    error = abs(a - b) / max(1.0, abs(a), abs(b))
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
    runs, evals = [], []
    for case in CASES:
        run, case_evals = run_case(case)
        runs.append(run)
        evals.extend(case_evals)
    outputs = {
        "runs.csv": render(
            ["id", "api", "problem", "x0", "method", "rel_step", "abs_step", "epsilon", "bounds", "jac", "check_error", "direction", "nfev"],
            runs,
        ),
        "evals.csv": render(["id", "eval", "x", "value"], evals),
    }
    if args.check:
        okay = True
        for filename, content in outputs.items():
            okay = compare_file(DATA / filename, content) and okay
        if not okay:
            return 1
        print("all finite-difference references match")
        return 0
    DATA.mkdir(parents=True, exist_ok=True)
    for filename, content in outputs.items():
        path = DATA / filename
        path.write_text(content)
        print(f"wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
