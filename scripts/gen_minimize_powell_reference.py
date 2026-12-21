# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["scipy==1.16.3", "numpy==2.3.5"]
# ///
"""Generate and check SciPy's Powell reference runs.

Run from the repository root:

    uv run scripts/gen_minimize_powell_reference.py
    uv run scripts/gen_minimize_powell_reference.py --check

The SciPy target is v1.16.3, commit b9105ccc2237f57acb1060202cd77f6dd264fb34:
``scipy/optimize/_optimize.py::_minimize_powell`` and ``fmin_powell``. The
committed tables are canonical for SciPy 1.16.3 / NumPy 2.3.5 on Linux x86_64
(matching CI ``ubuntu-24.04``). Cases follow
``scipy/optimize/tests/test_optimize.py`` (CheckOptimize Powell tests and
the bounded Powell tests) plus Rosenbrock, a bound-active quadratic, and limit
cases. ``--check`` compares freshly regenerated SciPy values with the committed
CSVs using the tolerances stated below; ``cargo test --test powell_reference``
compares the Rust output with the same CSVs. Regenerate the committed tables in
a separate commit from implementation changes.
"""

from __future__ import annotations

import argparse
import datetime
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
DATA = ROOT / "crates" / "tsci-optimize" / "tests" / "data" / "powell"
SCIPY_COMMIT = "b9105ccc2237f57acb1060202cd77f6dd264fb34"
REPRO_RTOL = 1e-8

if scipy.__version__ != "1.16.3" or np.__version__ != "2.3.5":
    raise RuntimeError(
        f"expected SciPy 1.16.3 and NumPy 2.3.5, got {scipy.__version__} and {np.__version__}"
    )

HEADER = (
    header(
        "scripts/gen_minimize_powell_reference.py",
        scipy=scipy.__version__,
        numpy=np.__version__,
        python=platform.python_version(),
        date=datetime.date.today().isoformat(),
    )
    + f"# scipy_commit={SCIPY_COMMIT}\n"
    + f"# platform={platform.system().lower()}-{platform.machine()}\n"
    + "# target=scipy.optimize._optimize._minimize_powell and fmin_powell\n"
)

CASE_COLUMNS = [
    "id", "api", "objective", "x0", "xtol", "ftol", "maxiter", "maxfev",
    "bounds", "direc", "return_all",
]
RUN_COLUMNS = [
    "id", "status", "success", "nit", "nfev", "x", "fun", "direc", "nallvecs",
    "allvecs",
]


@dataclass(frozen=True)
class Case:
    id: str
    api: str
    objective: str
    x0: tuple[float, ...]
    xtol: float | None = None
    ftol: float | None = None
    maxiter: int | None = None
    maxfev: int | None = None
    bounds: tuple[tuple[float | None, float | None], ...] | None = None
    direc: tuple[tuple[float, ...], ...] | None = None
    return_all: bool = False


ENTROPY_F = np.array(
    [[1, 1, 1], [1, 1, 0], [1, 0, 1], [1, 0, 0], [1, 0, 0]], dtype=float
)
ENTROPY_K = np.array([1.0, 0.3, 0.5])


def objective(name: str):
    if name == "rosen2":
        return so.rosen
    if name == "squares":
        return lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2))
    if name == "entropy3":
        def entropy(x):
            log_pdot = ENTROPY_F @ np.asarray(x, dtype=float)
            log_z = np.log(np.sum(np.exp(log_pdot)))
            return float(log_z - ENTROPY_K @ np.asarray(x, dtype=float))
        return entropy
    if name == "quad_bounds":
        def quadratic(x):
            x = np.asarray(x, dtype=float)
            return float((x[0] - 2.0) ** 2 + (x[1] + 1.0) ** 2)
        return quadratic
    if name == "trig3":
        def trig(x):
            x = np.asarray(x, dtype=float)
            t = np.sin(-x[0]) * np.cos(x[1]) * np.sin(-x[0] * x[1]) * np.cos(x[1])
            t -= np.cos(np.sin(x[1] * x[2]) * np.cos(x[2]))
            return float(t ** 2)
        return trig
    raise ValueError(f"unknown objective {name}")


def cases() -> list[Case]:
    return [
        # CheckOptimizeParameterized.test_powell (unbounded and bounded)
        Case("entropy_unbounded", "minimize", "entropy3", (0.0, 0.0, 0.0), maxiter=1000),
        Case(
            "entropy_bounded", "minimize", "entropy3", (0.0, 0.0, 0.0),
            maxiter=1000, bounds=((-math.pi, math.pi),) * 3,
        ),
        # test_bounded_powell_outsidebounds
        Case(
            "outside_bounds", "minimize", "squares", (-4.0, 0.5, -0.8),
            bounds=((-1.0, 1.0),) * 3,
        ),
        Case(
            "outside_bounds_direc", "minimize", "squares", (-4.0, 0.5, -0.8),
            bounds=((-1.0, 1.0),) * 3,
            direc=((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        ),
        # A bounded problem whose solution lies on both bounds.
        Case(
            "bound_active_quad", "minimize", "quad_bounds", (0.0, 0.0),
            bounds=((0.0, 1.0), (-1.0, 1.0)),
        ),
        # Rosenbrock unbounded, bounded, and with limits.
        Case("rosen_unbounded", "minimize", "rosen2", (-1.2, 1.0)),
        Case(
            "rosen_bounded", "minimize", "rosen2", (-1.2, 1.0),
            bounds=((-1.0, 2.0), (-1.0, 3.0)),
        ),
        Case("rosen_maxfev5", "minimize", "rosen2", (-1.2, 1.0), maxfev=5),
        Case("rosen_maxiter2", "minimize", "rosen2", (-1.2, 1.0), maxiter=2),
        Case("rosen_return_all", "minimize", "rosen2", (-1.2, 1.0), return_all=True),
        Case(
            "rosen_custom_direc", "minimize", "rosen2", (-1.2, 1.0),
            direc=((1.0, 0.0), (1.0, 1.0)),
        ),
        # test_bounded_powell_vs_powell: bounded, unbounded, mixed infinite bounds.
        Case(
            "squares5_unbounded", "minimize", "squares",
            (-2.1, -5.2, 1.9, 0.0, -2.0), xtol=1e-10, ftol=1e-10,
        ),
        Case(
            "squares5_bounded", "minimize", "squares",
            (-2.1, -5.2, 1.9, 0.0, -2.0), xtol=1e-10, ftol=1e-10,
            bounds=((-5.0, -1.0), (-10.0, -0.1), (1.0, 9.2), (-4.0, 7.6), (-15.9, -2.0)),
        ),
        Case(
            "squares5_mixed_inf", "minimize", "squares",
            (-2.1, -5.2, 1.9, 0.0, -2.0), xtol=1e-10, ftol=1e-10,
            bounds=((None, -1.0), (-math.inf, -0.1), (1.0, None), (-4.0, None), (-15.9, -2.0)),
        ),
        # test_bounded_powell_vs_powell: trigonometric objective.
        Case("trig3_unbounded", "minimize", "trig3", (-0.5, -0.5, -0.5)),
        Case(
            "trig3_bounded", "minimize", "trig3", (-0.5, -0.5, -0.5),
            bounds=((-2.0, 5.0),) * 3,
        ),
        Case(
            "trig3_all_inf_bounds", "minimize", "trig3", (-0.5, -0.5, -0.5),
            bounds=((-math.inf, math.inf),) * 3,
        ),
        Case(
            "trig3_outside_bounds", "minimize", "trig3",
            (45.46254415, -26.52351498, 31.74830248),
            bounds=((-2.0, 5.0),) * 3,
        ),
        # fmin_powell API.
        Case("rosen_fmin_powell", "fmin_powell", "rosen2", (-1.2, 1.0)),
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
        if value is None:
            return "none"
        return fcell(value)

    return "|".join(f"{endpoint(lo)}:{endpoint(hi)}" for lo, hi in bounds)


def direc_cell(direc) -> str:
    if direc is None:
        return "none"
    return "|".join(vec(row) for row in np.asarray(direc, dtype=float))


def optional_int(value: int | None) -> str:
    return "none" if value is None else str(value)


def optional_float(value: float | None) -> str:
    return "default" if value is None else fcell(value)


def case_row(case: Case):
    return {
        "id": case.id,
        "api": case.api,
        "objective": case.objective,
        "x0": vec(case.x0),
        "xtol": optional_float(case.xtol),
        "ftol": optional_float(case.ftol),
        "maxiter": optional_int(case.maxiter),
        "maxfev": optional_int(case.maxfev),
        "bounds": bound_cell(case.bounds),
        "direc": direc_cell(case.direc),
        "return_all": str(case.return_all).lower(),
    }


def run_case(case: Case):
    fun = objective(case.objective)
    options = {"return_all": case.return_all}
    if case.xtol is not None:
        options["xtol"] = case.xtol
    if case.ftol is not None:
        options["ftol"] = case.ftol
    if case.maxiter is not None:
        options["maxiter"] = case.maxiter
    if case.maxfev is not None:
        options["maxfev"] = case.maxfev
    if case.direc is not None:
        options["direc"] = np.asarray(case.direc, dtype=float)
    if case.api == "minimize":
        result = so.minimize(
            fun,
            np.asarray(case.x0, dtype=float),
            method="Powell",
            bounds=case.bounds,
            options=options,
        )
        x, fval = result.x, result.fun
        status, nit, nfev = result.status, result.nit, result.nfev
        direc = result.direc
        history = result.get("allvecs", [])
    else:
        result = so.fmin_powell(
            fun,
            np.asarray(case.x0, dtype=float),
            xtol=1e-4 if case.xtol is None else case.xtol,
            ftol=1e-4 if case.ftol is None else case.ftol,
            maxiter=case.maxiter,
            maxfun=case.maxfev,
            full_output=True,
            disp=False,
            retall=case.return_all,
            direc=None if case.direc is None else np.asarray(case.direc, dtype=float),
        )
        x, fval, direc, nit, nfev, status = result[:6]
        history = result[6] if case.return_all else []
    return {
        **case_row(case),
        "status": str(int(status)),
        "success": str(status == 0).lower(),
        "nit": str(int(nit)),
        "nfev": str(int(nfev)),
        "x": vec(x),
        "fun": fcell(fval),
        "direc": direc_cell(direc),
        "nallvecs": str(len(history)),
        "allvecs": "|".join(vec(point) for point in history) if history else "none",
    }


def generated_tables():
    runs = [run_case(case) for case in cases()]
    return {
        "cases.csv": (CASE_COLUMNS, [case_row(case) for case in cases()]),
        "runs.csv": (RUN_COLUMNS, runs),
    }


def exact(name: str):
    return lambda old, new: 0.0 if old[name] == new[name] else math.inf


def _count_absrel(a: str, b: str) -> float:
    if a == b:
        return 0.0
    try:
        x, y = int(a), int(b)
    except ValueError:
        return math.inf
    if str(x) != a or str(y) != b:
        return math.inf
    return abs(x - y) / max(1, abs(x), abs(y))


def _absrel(a: str, b: str, scale: float = 1.0) -> float:
    if a == b:
        return 0.0
    try:
        x, y = float(a), float(b)
    except ValueError:
        return math.inf
    if math.isnan(x) and math.isnan(y):
        return 0.0
    if not (math.isfinite(x) and math.isfinite(y)):
        return math.inf
    return abs(x - y) / max(scale, abs(x), abs(y))


def _vec_absrel(a: str, b: str, skip=None, matrix=False) -> float:
    if matrix:
        xs = [] if a == "none" else [cell for row in a.split("|") for cell in row.split(";")]
        ys = [] if b == "none" else [cell for row in b.split("|") for cell in row.split(";")]
        if a == "none" or b == "none":
            return 0.0 if a == b else math.inf
        if len(xs) != len(ys):
            return math.inf
        return max((_absrel(x, y) for x, y in zip(xs, ys)), default=0.0)
    xs, ys = a.split(";"), b.split(";")
    if len(xs) != len(ys):
        return math.inf
    indices = [i for i in range(len(xs)) if skip is None or i not in skip]
    return max((_absrel(xs[i], ys[i]) for i in indices), default=0.0)


def _direc_absrel(a: str, b: str, skip_columns=None) -> float:
    if a == "none" or b == "none":
        return 0.0 if a == b else math.inf
    rows_a = [row.split(";") for row in a.split("|")]
    rows_b = [row.split(";") for row in b.split("|")]
    if len(rows_a) != len(rows_b):
        return math.inf
    worst = 0.0
    for ra, rb in zip(rows_a, rows_b):
        if len(ra) != len(rb):
            return math.inf
        for i, (x, y) in enumerate(zip(ra, rb)):
            if skip_columns is not None and i in skip_columns:
                continue
            worst = max(worst, _absrel(x, y))
    return worst


def check_tables(data_dir: Path) -> int:
    tables = generated_tables()
    failures = 0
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
        if name == "cases.csv":
            comparators = {column: exact(column) for column in columns}
            tolerances = {"*": 0.0}
            exceptions = {}
        else:
            comparators = {column: exact(column) for column in columns}
            comparators["nfev"] = lambda old, new: _count_absrel(old["nfev"], new["nfev"])
            comparators["x"] = lambda old, new: _vec_absrel(
                old["x"], new["x"], skip={0} if old["id"].startswith("entropy") else None
            )
            comparators["fun"] = lambda old, new: _absrel(old["fun"], new["fun"])
            comparators["direc"] = lambda old, new: (
                None
                if old["id"] == "entropy_bounded"
                else _direc_absrel(
                    old["direc"],
                    new["direc"],
                    skip_columns={0} if old["id"].startswith("entropy") else None,
                )
            )
            comparators["allvecs"] = lambda old, new: _vec_absrel(
                old["allvecs"], new["allvecs"], matrix=True
            )
            tolerances = {
                "*": 0.0,
                "nfev": 0.0,
                "x": 1e-6,
                "fun": REPRO_RTOL,
                "direc": 1e-6,
                "allvecs": 1e-6,
            }
            exceptions = {
                ("entropy_unbounded", "x"): (
                    1e-4,
                    "flat x0 direction; SciPy rounds it differently",
                ),
                ("entropy_unbounded", "direc"): (
                    1e-4,
                    "flat x0 direction; SciPy rounds it differently",
                ),
                ("entropy_unbounded", "nfev"): (
                    0.4,
                    "flat x0 direction changes the Brent iteration count",
                ),
                # Observed between the committed AVX2 table and a GitHub Actions AVX-512 host
                # (CI run 50765594225): x[1:] rel 7.6e-3, fun rel 7.2e-6. Bounds are the next
                # decade up; the AVX2 host reproduces the table exactly.
                ("entropy_bounded", "x"): (
                    1e-2,
                    "flat x0 direction meets [-pi, pi] bounds; AVX-512 vs AVX2 np.exp; observed 7.6e-3",
                ),
                ("entropy_bounded", "fun"): (
                    1e-5,
                    "flat x0 direction meets [-pi, pi] bounds; AVX-512 vs AVX2 np.exp; observed 7.2e-6 (SciPy test_powell_bounded rtol=1e-5)",
                ),
                ("entropy_bounded", "nfev"): (
                    0.4,
                    "flat x0 direction changes the Brent iteration count",
                ),
            }
            from reference_data import ToleranceException

            exceptions = {
                key: ToleranceException(bound, reason) for key, (bound, reason) in exceptions.items()
            }
        table_failures = check(
            old_rows,
            new_rows,
            comparators,
            tolerances,
            exceptions,
            labels={
                column: f"{column} (relative to max(1, |a|, |b|))"
                for column in ("nfev", "x", "fun", "direc", "allvecs")
            },
        )
        failures += table_failures
        if table_failures == 0:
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
