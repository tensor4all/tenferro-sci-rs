# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["scipy==1.16.3", "numpy==2.3.5"]
# ///
"""Generate and check SciPy 1.16.3 scalar minimization reference runs.

Run from the repository root:

    uv run scripts/gen_minimize_scalar_reference.py
    uv run scripts/gen_minimize_scalar_reference.py --check

The recorded cases are based on ``TestOptimizeScalar`` and ``TestBracket``
from SciPy's ``optimize/tests/test_optimize.py`` at commit
``b9105ccc2237f57acb1060202cd77f6dd264fb34``. Each traced callback is stored
in order so the Rust ask/tell state can replay the request sequence.
"""

from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy import optimize
from scipy.optimize._optimize import BracketError

import reference_data

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "crates" / "tsci-optimize" / "tests" / "data" / "minimize_scalar"
SCIPY_REVISION = "b9105ccc2237f57acb1060202cd77f6dd264fb34"
TOL = 1e-12
HEADER = reference_data.header(
    "scripts/gen_minimize_scalar_reference.py",
    scipy=scipy.__version__,
    numpy=np.__version__,
    python=platform.python_version(),
)


def objective(x: float, a: float = 1.5) -> float:
    """The objective used by SciPy's ``TestOptimizeScalar.fun``."""
    return (x - a) ** 2 - 0.8


def _record_minimize_run(
    run_id: str,
    method: str,
    input_kind: str,
    points: tuple[float, ...],
    xtol: float,
    maxiter: int,
    result: object,
    calls: list[tuple[float, float]],
) -> tuple[dict[str, object], list[dict[str, object]]]:
    trace = [
        {"id": run_id, "seq": seq, "x": x, "fun": value}
        for seq, (x, value) in enumerate(calls)
    ]
    values = list(points) + [""] * (3 - len(points))
    run = {
        "id": run_id,
        "method": method,
        "input_kind": input_kind,
        "x0": values[0],
        "x1": values[1],
        "x2": values[2],
        "xtol": xtol,
        "maxiter": maxiter,
        "success": bool(result.success),
        "x": float(result.x),
        "fun": float(result.fun),
        "nit": int(result.nit),
        "nfev": int(result.nfev),
    }
    return run, trace


def _generate_minimize_runs() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    runs: list[dict[str, object]] = []
    requests: list[dict[str, object]] = []
    specs = [
        ("brent:pair", "brent", "pair", (-3.0, -2.0), {}, 1.48e-8, 500),
        ("brent:triple", "brent", "triple", (-15.0, -1.0, 15.0), {}, 1.48e-8, 500),
        ("brent:limit", "brent", "triple", (-15.0, -1.0, 15.0), {"maxiter": 3}, 1.48e-8, 3),
        ("golden:pair", "golden", "pair", (-3.0, -2.0), {}, float(np.sqrt(np.finfo(float).eps)), 5000),
        ("golden:triple", "golden", "triple", (-15.0, -1.0, 15.0), {}, float(np.sqrt(np.finfo(float).eps)), 5000),
        ("golden:zero_iterations", "golden", "pair", (-3.0, -2.0), {"maxiter": 0}, float(np.sqrt(np.finfo(float).eps)), 0),
        ("bounded:interior", "bounded", "bounds", (1.0, 5.0), {}, 1e-5, 500),
        ("bounded:edge", "bounded", "bounds", (0.0, 1.0), {}, 1e-5, 500),
        ("bounded:limit", "bounded", "bounds", (1.0, 5.0), {"maxiter": 3}, 1e-5, 3),
        ("bounded:zero_limit", "bounded", "bounds", (1.0, 5.0), {"maxiter": 0}, 1e-5, 0),
    ]
    for suffix, method, input_kind, points, options, xtol, maxiter in specs:
        run_id = f"minimize_scalar:{suffix}"
        calls: list[tuple[float, float]] = []

        def traced(x: float, *args: object) -> float:
            value = float(objective(float(x), *args))
            calls.append((float(x), value))
            return value

        kwargs: dict[str, object] = {"method": method, "options": dict(options)}
        if input_kind == "pair":
            kwargs["bracket"] = points
        elif input_kind == "triple":
            kwargs["bracket"] = points
        else:
            kwargs["bounds"] = points
        result = optimize.minimize_scalar(traced, **kwargs)
        run, trace = _record_minimize_run(
            run_id, method, input_kind, points, xtol, maxiter, result, calls
        )
        runs.append(run)
        requests.extend(trace)
    return runs, requests


def _generate_bracket_runs() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    runs: list[dict[str, object]] = []
    requests: list[dict[str, object]] = []
    cases = (
        ("quadratic_right", 0.0, 1.0, 110.0, 1000, objective),
        ("quadratic_left", 2.0, 1.0, 110.0, 1000, objective),
        ("invalid_equal_values", -1.0, 1.0, 110.0, 1000, lambda x: x * x if -1 < x < 1 else 100.0),
    )
    for name, xa, xb, grow_limit, maxiter, func in cases:
        run_id = f"bracket:{name}"
        calls: list[tuple[float, float]] = []

        def traced(x: float) -> float:
            value = float(func(float(x)))
            calls.append((float(x), value))
            return value

        try:
            result = optimize.bracket(
                traced, xa=xa, xb=xb, grow_limit=grow_limit, maxiter=maxiter
            )
            xs = tuple(float(x) for x in result[:3])
            fs = tuple(float(x) for x in result[3:6])
            status = "bracketed"
        except BracketError as error:
            xs = tuple(float(x) for x in error.data[:3])
            fs = tuple(float(x) for x in error.data[3:6])
            status = "invalid"
        trace = [
            {"id": run_id, "seq": seq, "x": x, "fun": value}
            for seq, (x, value) in enumerate(calls)
        ]
        runs.append(
            {
                "id": run_id,
                "source_case": f"TestBracket.{name}",
                "xa": xa,
                "xb": xb,
                "grow_limit": grow_limit,
                "maxiter": maxiter,
                "status": status,
                "xa_out": xs[0],
                "xb_out": xs[1],
                "xc_out": xs[2],
                "fa": fs[0],
                "fb": fs[1],
                "fc": fs[2],
                "function_calls": len(calls),
            }
        )
        requests.extend(trace)
    return runs, requests


def _outputs() -> dict[str, tuple[list[str], list[dict[str, object]]]]:
    if scipy.__version__ != "1.16.3" or np.__version__ != "2.3.5":
        raise RuntimeError(
            f"generator requires SciPy 1.16.3 and NumPy 2.3.5; got {scipy.__version__}, {np.__version__}"
        )
    runs, requests = _generate_minimize_runs()
    bracket_runs, bracket_requests = _generate_bracket_runs()
    return {
        "runs.csv": (
            ["id", "method", "input_kind", "x0", "x1", "x2", "xtol", "maxiter", "success", "x", "fun", "nit", "nfev"],
            runs,
        ),
        "requests.csv": (["id", "seq", "x", "fun"], requests),
        "bracket_runs.csv": (
            ["id", "source_case", "xa", "xb", "grow_limit", "maxiter", "status", "xa_out", "xb_out", "xc_out", "fa", "fb", "fc", "function_calls"],
            bracket_runs,
        ),
        "bracket_requests.csv": (["id", "seq", "x", "fun"], bracket_requests),
    }


EXACT_COLUMNS = {
    "runs.csv": ["id", "method", "input_kind", "maxiter", "success", "nit", "nfev"],
    "requests.csv": ["id", "seq"],
    "bracket_runs.csv": ["id", "source_case", "maxiter", "status", "function_calls"],
    "bracket_requests.csv": ["id", "seq"],
}
FLOAT_COLUMNS = {
    "runs.csv": ["x0", "x1", "x2", "xtol", "x", "fun"],
    "requests.csv": ["x", "fun"],
    "bracket_runs.csv": ["xa", "xb", "grow_limit", "xa_out", "xb_out", "xc_out", "fa", "fb", "fc"],
    "bracket_requests.csv": ["x", "fun"],
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare regenerated rows without writing")
    parser.add_argument("--data", type=Path, default=DATA, help="directory containing the reference CSVs")
    args = parser.parse_args()
    outputs = _outputs()
    failures = 0
    for name, (columns, rows) in outputs.items():
        rendered = reference_data.write_csv(None, columns, rows, preamble=HEADER)
        if not args.check:
            reference_data.write_csv(args.data / name, columns, rows, preamble=HEADER)
            print(f"wrote {args.data / name} ({len(rows)} rows)")
            continue

        old_columns, old_rows = reference_data.read_csv(args.data / name)
        new_columns, new_rows = reference_data.parse_csv(rendered)
        if old_columns != new_columns:
            print(f"{name}: columns differ: committed={old_columns}, regenerated={new_columns}")
            failures += 1
            continue
        old_keyed = [dict(row, id=f"{row['id']}:{row['seq']}") for row in old_rows] if "seq" in columns else old_rows
        new_keyed = [dict(row, id=f"{row['id']}:{row['seq']}") for row in new_rows] if "seq" in columns else new_rows
        failures += reference_data.check(old_keyed, new_keyed, EXACT_COLUMNS[name], 0.0, {}, row_key="id")
        failures += reference_data.check(old_keyed, new_keyed, FLOAT_COLUMNS[name], TOL, {}, row_key="id")
        print(f"checked {args.data / name} ({len(new_rows)} rows)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
