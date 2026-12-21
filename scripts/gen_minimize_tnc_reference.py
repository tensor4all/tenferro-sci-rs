# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["scipy==1.16.3", "numpy==2.3.5"]
# ///
"""Generate and check SciPy's TNC reference runs.

Run from the repository root:

    uv run scripts/gen_minimize_tnc_reference.py
    uv run scripts/gen_minimize_tnc_reference.py --check

The SciPy target is v1.16.3, commit b9105ccc2237f57acb1060202cd77f6dd264fb34:
``scipy/optimize/_tnc.py`` (``_minimize_tnc``, ``fmin_tnc``, ``RCSTRINGS``) and
``scipy/optimize/tnc/tnc.c``. Cases follow
``scipy/optimize/tests/test_tnc.py`` (the Schittkowski bounded problems), plus a
bound-active quadratic, the callback-equivalence Rosenbrock problem, and a
small-evaluation-limit case. ``--check`` compares freshly regenerated SciPy
values with the committed CSVs using the tolerances stated below;
``cargo test --test tnc_reference`` compares the Rust output with the same
CSVs. Regenerate the committed tables in a separate commit from implementation
changes.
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
DATA = ROOT / "crates" / "tsci-optimize" / "tests" / "data" / "tnc"
SCIPY_COMMIT = "b9105ccc2237f57acb1060202cd77f6dd264fb34"
REPRO_RTOL = 1e-8

if scipy.__version__ != "1.16.3" or np.__version__ != "2.3.5":
    raise RuntimeError(
        f"expected SciPy 1.16.3 and NumPy 2.3.5, got {scipy.__version__} and {np.__version__}"
    )

HEADER = (
    header(
        "scripts/gen_minimize_tnc_reference.py",
        scipy=scipy.__version__,
        numpy=np.__version__,
        python=platform.python_version(),
        date=datetime.date.today().isoformat(),
    )
    + f"# scipy_commit={SCIPY_COMMIT}\n"
    + "# target=scipy.optimize._tnc._minimize_tnc, fmin_tnc and optimize/tnc/tnc.c\n"
)

CASE_COLUMNS = [
    "id", "api", "objective", "x0", "bounds", "scale", "offset", "analytic",
    "maxfun", "max_cgit", "eta", "stepmx", "accuracy", "ftol", "xtol", "pgtol",
    "rescale", "eps",
]
RUN_COLUMNS = [
    "id", "status", "success", "message", "nit", "nfev", "x", "fun", "grad",
]


@dataclass(frozen=True)
class Case:
    id: str
    api: str
    objective: str
    x0: tuple[float, ...]
    bounds: tuple[tuple[float | None, float | None], ...] | None = None
    scale: tuple[float, ...] | None = None
    offset: tuple[float, ...] | None = None
    analytic: bool = True
    maxfun: int | None = 200
    max_cgit: int = -1
    eta: float = -1.0
    stepmx: float = 0.0
    accuracy: float = 0.0
    ftol: float = -1.0
    xtol: float = -1.0
    pgtol: float = -1.0
    rescale: float = -1.0
    eps: float = 1e-8


def f1(x, a=100.0):
    return float(a * (x[1] - x[0] ** 2) ** 2 + (1.0 - x[0]) ** 2)


def g1(x, a=100.0):
    dif1 = 2.0 * a * (x[1] - x[0] ** 2)
    dif0 = -2.0 * (x[0] * (dif1 - 1.0) + 1.0)
    return np.array([dif0, dif1])


def f3(x):
    return float(x[1] + (x[1] - x[0]) ** 2 * 1.0e-5)


def g3(x):
    dif0 = -2.0 * (x[1] - x[0]) * 1.0e-5
    return np.array([dif0, 1.0 - dif0])


def f4(x):
    return float((x[0] + 1.0) ** 3 / 3.0 + x[1])


def g4(x):
    return np.array([(x[0] + 1.0) ** 2, 1.0])


def f5(x):
    return float(
        np.sin(x[0] + x[1]) + (x[0] - x[1]) ** 2 - 1.5 * x[0] + 2.5 * x[1] + 1.0
    )


def g5(x):
    v1 = np.cos(x[0] + x[1])
    v2 = 2.0 * (x[0] - x[1])
    return np.array([v1 + v2 - 1.5, v1 - v2 + 2.5])


def f38(x):
    return float(
        (
            100.0 * (x[1] - x[0] ** 2) ** 2
            + (1.0 - x[0]) ** 2
            + 90.0 * (x[3] - x[2] ** 2) ** 2
            + (1.0 - x[2]) ** 2
            + 10.1 * ((x[1] - 1.0) ** 2 + (x[3] - 1.0) ** 2)
            + 19.8 * (x[1] - 1.0) * (x[3] - 1.0)
        )
        * 1.0e-5
    )


def g38(x):
    return np.array(
        [
            (-400.0 * x[0] * (x[1] - x[0] ** 2) - 2.0 * (1.0 - x[0])) * 1.0e-5,
            (200.0 * (x[1] - x[0] ** 2) + 20.2 * (x[1] - 1.0) + 19.8 * (x[3] - 1.0))
            * 1.0e-5,
            (-360.0 * x[2] * (x[3] - x[2] ** 2) - 2.0 * (1.0 - x[2])) * 1.0e-5,
            (180.0 * (x[3] - x[2] ** 2) + 20.2 * (x[3] - 1.0) + 19.8 * (x[1] - 1.0))
            * 1.0e-5,
        ]
    )


def f45(x):
    return float(2.0 - x[0] * x[1] * x[2] * x[3] * x[4] / 120.0)


def g45(x):
    return np.array(
        [
            -x[1] * x[2] * x[3] * x[4] / 120.0,
            -x[0] * x[2] * x[3] * x[4] / 120.0,
            -x[0] * x[1] * x[3] * x[4] / 120.0,
            -x[0] * x[1] * x[2] * x[4] / 120.0,
            -x[0] * x[1] * x[2] * x[3] / 120.0,
        ]
    )


def f_quad(x):
    return float((x[0] - 2.0) ** 2 + (x[1] + 1.0) ** 2)


def g_quad(x):
    return np.array([2.0 * (x[0] - 2.0), 2.0 * (x[1] + 1.0)])


def f_rosen4(x):
    return float(so.rosen(x))


OBJECTIVES = {
    "f1": (f1, g1),
    "f3": (f3, g3),
    "f4": (f4, g4),
    "f5": (f5, g5),
    "f38": (f38, g38),
    "f45": (f45, g45),
    "quad_bounds": (f_quad, g_quad),
    "rosen4": (f_rosen4, None),
}


def cases() -> list[Case]:
    return [
        # scipy/optimize/tests/test_tnc.py::TestTnc
        Case("tnc1_analytic", "minimize", "f1", (-2.0, 1.0), ((-math.inf, None), (-1.5, None))),
        Case("tnc1_approx", "minimize", "f1", (-2.0, 1.0), ((-math.inf, None), (-1.5, None)), analytic=False),
        Case("tnc1_fmin_analytic", "fmin_tnc", "f1", (-2.0, 1.0), ((-math.inf, None), (-1.5, None))),
        Case("tnc1_fmin_approx", "fmin_tnc", "f1", (-2.0, 1.0), ((-math.inf, None), (-1.5, None)), analytic=False),
        Case("tnc1_maxfun5", "minimize", "f1", (-2.0, 1.0), ((-math.inf, None), (-1.5, None)), maxfun=5),
        Case(
            "tnc1_scale_offset", "minimize", "f1", (-2.0, 1.0),
            ((-math.inf, None), (-1.5, None)), scale=(2.0, 1.5), offset=(0.5, -0.25),
        ),
        Case("tnc2", "minimize", "f1", (-2.0, 1.0), ((-math.inf, None), (1.5, None))),
        Case("tnc3", "minimize", "f3", (10.0, 1.0), ((-math.inf, None), (0.0, None))),
        Case("tnc4", "minimize", "f4", (1.125, 0.125), ((1.0, None), (0.0, None))),
        Case("tnc5", "minimize", "f5", (0.0, 0.0), ((-1.5, 4.0), (-3.0, 3.0))),
        Case("tnc38", "minimize", "f38", (-3.0, -1.0, -3.0, -1.0), ((-10.0, 10.0),) * 4),
        Case(
            "tnc45", "minimize", "f45", (2.0, 2.0, 2.0, 2.0, 2.0),
            ((0.0, 1.0), (0.0, 2.0), (0.0, 3.0), (0.0, 4.0), (0.0, 5.0)),
        ),
        # A bounded problem whose solution lies on both bounds.
        Case("quad_bounds", "minimize", "quad_bounds", (0.0, 0.0), ((0.0, 1.0), (-1.0, 1.0))),
        # test_callback_shouldnt_affect_minimization (numerical gradient).
        Case(
            "rosen4_approx", "minimize", "rosen4", (1.0, 2.0, 3.0, 4.0),
            ((0.0, 10.0),) * 4, analytic=False, maxfun=1000,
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
        if value is None:
            return "none"
        return fcell(value)

    return "|".join(f"{endpoint(lo)}:{endpoint(hi)}" for lo, hi in bounds)


def optional_int(value: int | None) -> str:
    return "none" if value is None else str(value)


def case_row(case: Case):
    return {
        "id": case.id,
        "api": case.api,
        "objective": case.objective,
        "x0": vec(case.x0),
        "bounds": bound_cell(case.bounds),
        "scale": "none" if case.scale is None else vec(case.scale),
        "offset": "none" if case.offset is None else vec(case.offset),
        "analytic": str(case.analytic).lower(),
        "maxfun": optional_int(case.maxfun),
        "max_cgit": str(case.max_cgit),
        "eta": fcell(case.eta),
        "stepmx": fcell(case.stepmx),
        "accuracy": fcell(case.accuracy),
        "ftol": fcell(case.ftol),
        "xtol": fcell(case.xtol),
        "pgtol": fcell(case.pgtol),
        "rescale": fcell(case.rescale),
        "eps": fcell(case.eps),
    }


def run_case(case: Case):
    fun, grad = OBJECTIVES[case.objective]
    evals: list[tuple[np.ndarray, float]] = []

    def logged(x):
        point = np.asarray(x, dtype=float).copy()
        value = float(fun(point))
        evals.append((point, value))
        return value

    options = {
        "maxfun": case.maxfun,
        "maxCGit": case.max_cgit,
        "eta": case.eta,
        "stepmx": case.stepmx,
        "accuracy": case.accuracy,
        "ftol": case.ftol,
        "xtol": case.xtol,
        "gtol": case.pgtol,
        "rescale": case.rescale,
        "eps": case.eps,
        "scale": None if case.scale is None else np.asarray(case.scale, dtype=float),
        "offset": None if case.offset is None else np.asarray(case.offset, dtype=float),
        "disp": False,
    }
    bounds = None
    if case.bounds is not None:
        bounds = [
            (None if lo is None else lo, None if hi is None else hi)
            for lo, hi in case.bounds
        ]
    if case.api == "minimize":
        if case.analytic:
            result = so.minimize(
                logged,
                np.asarray(case.x0, dtype=float),
                jac=grad,
                method="TNC",
                bounds=bounds,
                options=options,
            )
        else:
            result = so.minimize(
                logged,
                np.asarray(case.x0, dtype=float),
                method="TNC",
                bounds=bounds,
                options=options,
            )
        x, fval, jac = result.x, result.fun, result.jac
        status, nit, nfev = result.status, result.nit, result.nfev
        message = result.message
        success = result.success
    else:
        # fmin_tnc returns (x, nfev, rc); compute fun/grad for the row.
        if case.analytic:
            x, nfev, status = so.fmin_tnc(
                logged,
                np.asarray(case.x0, dtype=float),
                fprime=grad,
                bounds=bounds,
                messages=0,
                maxfun=case.maxfun,
            )
        else:
            x, nfev, status = so.fmin_tnc(
                logged,
                np.asarray(case.x0, dtype=float),
                approx_grad=True,
                bounds=bounds,
                messages=0,
                maxfun=case.maxfun,
                epsilon=case.eps,
            )
        x = np.asarray(x, dtype=float)
        fval = float(fun(x))
        jac = grad(x) if grad is not None else np.full(len(x), np.nan)
        nit = -1
        message = so._tnc.RCSTRINGS[status]
        success = -1 < status < 3
    return {
        **case_row(case),
        "status": str(int(status)),
        "success": str(bool(success)).lower(),
        "message": message.replace(",", ";"),
        "nit": str(int(nit)),
        "nfev": str(int(nfev)),
        "x": vec(x),
        "fun": fcell(fval),
        "grad": vec(jac),
    }


def generated_tables():
    runs = [run_case(case) for case in cases()]
    return {
        "cases.csv": (CASE_COLUMNS, [case_row(case) for case in cases()]),
        "runs.csv": (RUN_COLUMNS, runs),
    }


def exact(name: str):
    return lambda old, new: 0.0 if old[name] == new[name] else math.inf


def _absrel(a: str, b: str) -> float:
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
    return abs(x - y) / max(1.0, abs(x), abs(y))


def _vec_absrel(a: str, b: str) -> float:
    xs, ys = a.split(";"), b.split(";")
    if len(xs) != len(ys):
        return math.inf
    return max((_absrel(x, y) for x, y in zip(xs, ys)), default=0.0)


def check_tables(data_dir: Path) -> int:
    from reference_data import ToleranceException

    tables = generated_tables()
    failures = 0
    approximate_rows = {
        "tnc1_approx",
        "tnc1_fmin_approx",
        "rosen4_approx",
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
        if name == "cases.csv":
            comparators = {column: exact(column) for column in columns}
            tolerances = {"*": 0.0}
            exceptions = {}
        else:
            comparators = {column: exact(column) for column in columns}
            comparators["x"] = lambda old, new: _vec_absrel(old["x"], new["x"])
            comparators["fun"] = lambda old, new: _absrel(old["fun"], new["fun"])
            comparators["grad"] = lambda old, new: _vec_absrel(old["grad"], new["grad"])
            comparators["nit"] = lambda old, new: _absrel(old["nit"], new["nit"])
            comparators["nfev"] = lambda old, new: _absrel(old["nfev"], new["nfev"])
            tolerances = {
                "*": 0.0,
                "x": 2e-3,
                "fun": REPRO_RTOL,
                "grad": 1e-2,
                "nit": 0.0,
                "nfev": 0.0,
            }
            exceptions = {}
            for row_id in approximate_rows:
                for column in ("nit", "nfev"):
                    exceptions[(row_id, column)] = ToleranceException(
                        0.25,
                        "numerical-gradient iteration count depends on the host compiler's "
                        "floating-point contraction in tnc.c",
                    )
            exceptions[("rosen4_approx", "fun")] = ToleranceException(
                1e-6,
                "numerical-gradient final function value depends on the host compiler's "
                "floating-point contraction in tnc.c",
            )
        failures += check(
            old_rows,
            new_rows,
            comparators,
            tolerances,
            exceptions,
            labels={
                column: f"{column} (relative to max(1, |a|, |b|))"
                for column in ("x", "fun", "grad", "nit", "nfev")
            },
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
