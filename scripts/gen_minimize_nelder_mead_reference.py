# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["scipy==1.16.3", "numpy==2.3.5"]
# ///
"""Generate and check SciPy's Nelder–Mead reference runs.

Run from the repository root:

    uv run scripts/gen_minimize_nelder_mead_reference.py
    uv run scripts/gen_minimize_nelder_mead_reference.py --check

The SciPy target is v1.16.3, commit b9105ccc2237f57acb1060202cd77f6dd264fb34:
``scipy/optimize/_optimize.py::_minimize_neldermead`` and ``fmin``.  The
``adaptive15_*``, ``entropy3_*``, ``upper_bound_*`` and ``slow_limit_*`` cases
follow ``scipy/optimize/tests/test_optimize.py``; Rosenbrock and the shifted
quadratic give compact replay paths with known solutions.

The CSVs preserve every objective request, every best point SciPy reports
after a completed/interrupted iteration, and final report fields.  Regenerate
the committed tables in a separate commit from implementation changes.
"""

from __future__ import annotations

import argparse
import datetime
import io
import math
import platform
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy
import scipy.optimize as so

from reference_data import check, header, parse_csv, write_csv

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "crates" / "tsci-optimize" / "tests" / "data" / "nelder_mead"
SCIPY_COMMIT = "b9105ccc2237f57acb1060202cd77f6dd264fb34"

if scipy.__version__ != "1.16.3" or np.__version__ != "2.3.5":
    raise RuntimeError(
        f"expected SciPy 1.16.3 and NumPy 2.3.5, got {scipy.__version__} and {np.__version__}"
    )

HEADER = (
    header(
        "scripts/gen_minimize_nelder_mead_reference.py",
        scipy=scipy.__version__,
        numpy=np.__version__,
        python=platform.python_version(),
        date=datetime.date.today().isoformat(),
    )
    + f"# scipy_commit={SCIPY_COMMIT}\n"
    + "# target=scipy.optimize._optimize._minimize_neldermead and fmin\n"
)

RUN_COLUMNS = [
    "id", "api", "objective", "x0", "xatol", "fatol", "maxiter", "maxfev",
    "adaptive", "bounds", "initial_simplex", "status", "success", "nit", "nfev", "nallvecs",
    "x", "fun", "final_simplex_x", "final_simplex_fun",
]
EVAL_COLUMNS = ["key", "id", "eval", "x", "fun"]
ITER_COLUMNS = ["key", "id", "iteration", "x", "fun"]
CASE_COLUMNS = [
    "id", "api", "objective", "x0", "xatol", "fatol", "maxiter", "maxfev",
    "adaptive", "bounds", "initial_simplex",
]


@dataclass(frozen=True)
class Case:
    id: str
    api: str
    objective: str
    x0: tuple[float, ...]
    xatol: float | None = None
    fatol: float | None = None
    maxiter: int | None = None
    maxfev: int | None = None
    adaptive: bool = False
    bounds: tuple[tuple[float | None, float | None], ...] | None = None
    initial_simplex: tuple[tuple[float, ...], ...] | None = None


ENTROPY_F = np.array([[1, 1, 1], [1, 1, 0], [1, 0, 1], [1, 0, 0], [1, 0, 0]], dtype=float)
ENTROPY_K = np.array([1.0, 0.3, 0.5])
ADAPTIVE15_X0 = (
    0.15746215, 0.48087031, 0.44519198, 0.4223638, 0.61505159,
    0.32308456, 0.9692297, 0.4471682, 0.77411992, 0.80441652,
    0.35994957, 0.75487856, 0.99973421, 0.65063887, 0.09626474,
)


def objective(name: str):
    if name == "rosen2":
        return so.rosen
    if name == "quadratic2":
        def quadratic(x):
            a, b = x[0] - 1.25, x[1] + 0.75
            return float(4.0 * a * a + 2.0 * a * b + 2.0 * b * b)
        return quadratic
    if name == "squares":
        return lambda x: float(np.sum(np.asarray(x) ** 2))
    if name == "entropy3":
        def entropy(x):
            log_pdot = np.dot(ENTROPY_F, x)
            log_z = np.log(sum(np.exp(log_pdot)))
            return float(log_z - np.dot(ENTROPY_K, x))
        return entropy
    if name == "slow_limit":
        def slow(x):
            r = np.sqrt(x[0] ** 2 + x[1] ** 2)
            theta = np.arctan2(x[0], x[1])
            return float(np.sin(r * 20.0 + theta) + r * 0.5)
        return slow
    raise ValueError(f"unknown objective {name}")


def cases() -> list[Case]:
    entropy_start = (0.0, 0.0, 0.0)
    entropy_simplex = (
        entropy_start,
        (0.1, 0.0, 0.0),
        (0.0, 0.1, 0.0),
        (0.0, 0.0, 0.1),
    )
    return [
        Case("rosen2", "minimize", "rosen2", (-1.2, 1.0), xatol=1e-8, fatol=1e-8),
        Case("quadratic2", "minimize", "quadratic2", (-3.0, 2.0), xatol=1e-9, fatol=1e-12),
        Case("quadratic2_fmin", "fmin", "quadratic2", (-3.0, 2.0), xatol=1e-9, fatol=1e-12),
        # scipy/optimize/tests/test_optimize.py::CheckOptimizeParameterized.test_neldermead
        Case("entropy3_minimize", "minimize", "entropy3", entropy_start, maxiter=1000),
        Case(
            "entropy3_initial_simplex", "minimize", "entropy3", entropy_start,
            maxiter=1000, initial_simplex=entropy_simplex,
        ),
        # scipy/optimize/tests/test_optimize.py::test_neldermead_adaptive
        Case("adaptive15_default", "minimize", "squares", ADAPTIVE15_X0),
        Case("adaptive15_adaptive", "minimize", "squares", ADAPTIVE15_X0, adaptive=True),
        # scipy/optimize/tests/test_optimize.py::test_neldermead_x0_ub
        Case("upper_bound_1d", "minimize", "squares", (1.0,), bounds=((0.0, 1.0),)),
        Case(
            "upper_bound_2d", "minimize", "squares", (1.0, 2.0),
            bounds=((0.0, 1.0), (1.0, 3.0)),
        ),
        # scipy/optimize/tests/test_optimize.py::TestLimits.test_neldermead_limit
        Case("slow_limit_maxfev50", "minimize", "slow_limit", (0.1, 0.1), maxfev=50),
        Case("quadratic_maxiter4", "minimize", "quadratic2", (-3.0, 2.0), maxiter=4),
        Case("quadratic_maxfev5", "minimize", "quadratic2", (-3.0, 2.0), maxfev=5),
        Case(
            "quadratic_both_limits", "minimize", "quadratic2", (-3.0, 2.0),
            maxiter=2, maxfev=4,
        ),
        Case(
            "quadratic_tolerances", "minimize", "quadratic2", (-3.0, 2.0),
            xatol=1e-3, fatol=1e-3, maxiter=2,
        ),
    ]


def fcell(value: float) -> str:
    value = float(value)
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return repr(value)


def vec(values) -> str:
    return ";".join(fcell(v) for v in np.asarray(values, dtype=float).ravel())


def bound_cell(bounds) -> str:
    if bounds is None:
        return "none"
    def endpoint(value):
        return "none" if value is None else fcell(value)
    return "|".join(f"{endpoint(lo)}:{endpoint(hi)}" for lo, hi in bounds)


def simplex_cell(simplex) -> str:
    if simplex is None:
        return "none"
    return "|".join(vec(row) for row in simplex)


def optional_int(value: int | None) -> str:
    return "none" if value is None else str(value)


def case_row(c: Case):
    return {
        "id": c.id,
        "api": c.api,
        "objective": c.objective,
        "x0": vec(c.x0),
        "xatol": "default" if c.xatol is None else fcell(c.xatol),
        "fatol": "default" if c.fatol is None else fcell(c.fatol),
        "maxiter": optional_int(c.maxiter),
        "maxfev": optional_int(c.maxfev),
        "adaptive": str(c.adaptive).lower(),
        "bounds": bound_cell(c.bounds),
        "initial_simplex": simplex_cell(c.initial_simplex),
    }


def run_case(c: Case):
    fun = objective(c.objective)
    evals: list[tuple[np.ndarray, float]] = []

    def logged(x):
        x_copy = np.asarray(x, dtype=float).copy()
        value = float(fun(x_copy))
        evals.append((x_copy, value))
        return value

    options = {"return_all": True}
    if c.xatol is not None:
        options["xatol"] = c.xatol
    if c.fatol is not None:
        options["fatol"] = c.fatol
    if c.maxiter is not None:
        options["maxiter"] = c.maxiter
    if c.maxfev is not None:
        options["maxfev"] = c.maxfev
    if c.adaptive:
        options["adaptive"] = True
    if c.initial_simplex is not None:
        options["initial_simplex"] = np.asarray(c.initial_simplex, dtype=float)
    bounds = None if c.bounds is None else c.bounds

    if c.api == "minimize":
        result = so.minimize(
            logged,
            np.asarray(c.x0, dtype=float),
            method="Nelder-Mead",
            bounds=bounds,
            options=options,
        )
        x, fval = result.x, result.fun
        nit, nfev, status, success = result.nit, result.nfev, result.status, result.success
        history = result.allvecs
        final_x, final_fun = result.final_simplex
    else:
        # SciPy's fmin wrapper has no adaptive or bounds options; those cases use minimize.
        x, fval, nit, nfev, status, history = so.fmin(
            logged,
            np.asarray(c.x0, dtype=float),
            maxiter=c.maxiter,
            maxfun=c.maxfev,
            full_output=True,
            disp=False,
            retall=True,
            xtol=1e-4 if c.xatol is None else c.xatol,
            ftol=1e-4 if c.fatol is None else c.fatol,
            initial_simplex=None if c.initial_simplex is None else np.asarray(c.initial_simplex, dtype=float),
        )
        success = status == 0
        final_x, final_fun = np.empty((0, len(c.x0))), np.empty((0,))

    run = {
        **case_row(c),
        "status": str(int(status)),
        "success": str(bool(success)).lower(),
        "nit": str(int(nit)),
        "nfev": str(int(nfev)),
        "nallvecs": str(len(history)),
        "x": vec(x),
        "fun": fcell(fval),
        "final_simplex_x": vec(final_x),
        "final_simplex_fun": vec(final_fun),
    }
    eval_rows = [
        {"key": f"{c.id}:{i+1}", "id": c.id, "eval": str(i + 1), "x": vec(point), "fun": fcell(value)}
        for i, (point, value) in enumerate(evals)
    ]
    iter_rows = [
        {"key": f"{c.id}:{i}", "id": c.id, "iteration": str(i), "x": vec(point), "fun": fcell(fun(point))}
        for i, point in enumerate(history)
    ]
    return run, eval_rows, iter_rows


def generated_tables():
    all_runs, all_evals, all_iters = [], [], []
    for c in cases():
        run, evals, iters = run_case(c)
        all_runs.append(run)
        all_evals.extend(evals)
        all_iters.extend(iters)
    return {
        "cases.csv": (CASE_COLUMNS, [case_row(c) for c in cases()]),
        "runs.csv": (RUN_COLUMNS, all_runs),
        "evals.csv": (EVAL_COLUMNS, all_evals),
        "iterations.csv": (ITER_COLUMNS, all_iters),
    }


def exact(name: str):
    return lambda old, new: 0.0 if old[name] == new[name] else math.inf


def check_tables(data_dir: Path) -> int:
    tables = generated_tables()
    failures = 0
    float_columns = {
        "runs.csv": ("x", "fun", "final_simplex_x", "final_simplex_fun"),
        "evals.csv": ("x", "fun"),
        "iterations.csv": ("x", "fun"),
    }
    for name, (columns, rows) in tables.items():
        current = write_csv(None, columns, rows, preamble=HEADER)
        path = data_dir / name
        if not path.exists():
            print(f"missing reference table: {path}")
            failures += 1
            continue
        old_columns, old_rows = parse_csv(path.read_text())
        new_columns, new_rows = parse_csv(current)
        if old_columns != new_columns:
            print(f"{name}: columns differ: committed={old_columns}, regenerated={new_columns}")
            failures += 1
            continue
        numeric = set(float_columns.get(name, ()))
        exact_columns = [column for column in columns if column not in numeric]
        comparators = {column: exact(column) for column in exact_columns}
        comparators.update({column: None for column in numeric})
        failures += check(
            old_rows,
            new_rows,
            comparators,
            {"*": 0.0, **{column: 2e-12 for column in numeric}},
            {},
            row_key="key" if name in ("evals.csv", "iterations.csv") else "id",
            labels={column: f"{column} (relative to max(1, |a|, |b|))" for column in numeric},
        )
        if failures == 0:
            print(f"{name}: rows match ({len(new_rows)} rows)")
    return failures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="compare generated tables without writing")
    parser.add_argument("--data", type=Path, default=DATA, help="reference directory")
    args = parser.parse_args()
    if args.check:
        sys.exit(1 if check_tables(args.data) else 0)
    args.data.mkdir(parents=True, exist_ok=True)
    for name, (columns, rows) in generated_tables().items():
        write_csv(args.data / name, columns, rows, preamble=HEADER)
        print(f"wrote {args.data / name} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
