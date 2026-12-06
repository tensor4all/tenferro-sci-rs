# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["scipy==1.16.3", "numpy==2.3.5", "mpmath==1.3.0", "pytest==9.2.0"]
# ///
"""Generate and check SciPy 1.16.3 scalar-root reference runs.

Run from the repository root:

    uv run scripts/gen_root_scalar_reference.py
    uv run scripts/gen_root_scalar_reference.py --check

The recorded bracketed cases are the smooth Alefeld–Potra–Shi collection used
by ``scipy.optimize.tests.test_zeros.TestBracketMethods``. The Newton,
secant, and Halley cases use the scalar APS collection used by
``TestNewton``. Fixed-point cases mirror ``TestFixedPoint`` in
``scipy.optimize.tests.test_minpack``. SciPy v1.16.3 is pinned above and its
source revision is b9105ccc2237f57acb1060202cd77f6dd264fb34.

``--check`` regenerates all four CSVs in memory, compares discrete fields
exactly, and checks floating-point fields within the stated relative
tolerance. Regeneration is a separate commit from the implementation.
"""

from __future__ import annotations

import argparse
import math
import platform
import sys
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy
from scipy import optimize
from scipy.optimize._tstutils import get_tests
from scipy.optimize.tests.test_zeros import f1, f1_1, f1_2, f2, f2_1, f2_2

import reference_data

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "crates" / "tsci-optimize" / "tests" / "data" / "root_scalar"
SCIPY_REVISION = "b9105ccc2237f57acb1060202cd77f6dd264fb34"
TOL = 1e-12
EPS = np.finfo(float).eps
BRACKET_METHODS = ("bisect", "brentq", "brenth", "ridder", "toms748")
ROOT_METHODS = ("secant", "newton", "halley")
HEADER = reference_data.header(
    "scripts/gen_root_scalar_reference.py",
    scipy=scipy.__version__,
    numpy=np.__version__,
    mpmath=mp.__version__,
    python=platform.python_version(),
)


def _record_function_run(
    run_id: str,
    method: str,
    source_case: str,
    root: float,
    iterations: int,
    function_calls: int,
    status: str,
    options: dict[str, object],
    calls: list[tuple[str, float, float]],
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Preserve every scalar or derivative callback as one ask request."""
    requests: list[dict[str, object]] = []
    for kind, x, value in calls:
        value_column = {"f": "f", "fprime": "fprime", "fprime2": "fprime2"}[kind]
        row: dict[str, object] = {
            "id": run_id,
            "seq": len(requests),
            "kind": {"f": "function", "fprime": "derivative", "fprime2": "second_derivative"}[kind],
            "x": x,
            "f": "",
            "fprime": "",
            "fprime2": "",
        }
        row[value_column] = value
        requests.append(row)

    run = {
        "id": run_id,
        "method": method,
        "source_case": source_case,
        "a_or_x0": options.get("a_or_x0", ""),
        "b_or_x1": options.get("b_or_x1", ""),
        "xtol": options.get("xtol", ""),
        "rtol": options.get("rtol", ""),
        "maxiter": options.get("maxiter", ""),
        "status": status,
        "root": root,
        "iterations": iterations,
        "function_calls": function_calls,
    }
    return run, requests


def _generate_root_runs() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    runs: list[dict[str, object]] = []
    requests: list[dict[str, object]] = []

    # This is the same smooth collection selected by SciPy's APS test method.
    aps_smooth = get_tests("aps", smoothness=1)
    for method in BRACKET_METHODS:
        for case in aps_smooth:
            run_id = f"{method}:{case['ID']}"
            calls: list[tuple[str, float, float]] = []

            def traced(x: float, *args: object) -> float:
                value = float(case["f"](x, *args))
                calls.append(("f", float(x), value))
                return value

            a, b = map(float, case["bracket"])
            result = optimize.root_scalar(
                traced,
                args=case["args"],
                method=method,
                bracket=(a, b),
                xtol=4 * EPS,
                rtol=4 * EPS,
            )
            if not result.converged:
                raise RuntimeError(f"SciPy did not converge: {run_id}: {result.flag}")
            run, trace = _record_function_run(
                run_id,
                method,
                case["ID"],
                float(result.root),
                int(result.iterations),
                int(result.function_calls),
                str(result.flag),
                {
                    "a_or_x0": a,
                    "b_or_x1": b,
                    "xtol": 4 * EPS,
                    "rtol": 4 * EPS,
                },
                calls,
            )
            runs.append(run)
            requests.extend(trace)

    # SciPy's own scalar Newton tests use the APS cases. Three cases cover
    # smooth trigonometric, polynomial, and parameterized functions.
    aps_by_id = {case["ID"]: case for case in get_tests("aps", smoothness=2)}
    chosen_ids = ("aps.01.00", "aps.02.00", "aps.03.00")
    for method in ROOT_METHODS:
        for case_id in chosen_ids:
            case = aps_by_id[case_id]
            calls: list[tuple[str, float, float]] = []

            def traced_f(x: float, *args: object) -> float:
                value = float(case["f"](x, *args))
                calls.append(("f", float(x), value))
                return value

            def traced_fp(x: float, *args: object) -> float:
                value = float(case["fprime"](x, *args))
                calls.append(("fprime", float(x), value))
                return value

            def traced_fpp(x: float, *args: object) -> float:
                value = float(case["fprime2"](x, *args))
                calls.append(("fprime2", float(x), value))
                return value

            options: dict[str, object] = {
                "a_or_x0": float(case["x0"]),
                "xtol": 4 * EPS,
                "rtol": 0.0,
                "maxiter": 50,
            }
            kwargs: dict[str, object] = {
                "args": case["args"],
                "tol": 4 * EPS,
                "maxiter": 50,
                "full_output": True,
                "disp": False,
            }
            if method in ("newton", "halley"):
                kwargs["fprime"] = traced_fp
            if method == "halley":
                kwargs["fprime2"] = traced_fpp
            root, result = optimize.newton(traced_f, float(case["x0"]), **kwargs)
            if not result.converged:
                raise RuntimeError(f"SciPy did not converge: {method}:{case_id}")
            run, trace = _record_function_run(
                f"{method}:{case_id}",
                method,
                case_id,
                float(root),
                int(result.iterations),
                int(result.function_calls),
                str(result.flag),
                options,
                calls,
            )
            runs.append(run)
            requests.extend(trace)

    # Verify the equivalent root_scalar dispatch path on SciPy's two standard
    # scalar functions. The result rows are checked along with the direct API
    # runs; the request sequence above comes from scipy.optimize.newton so it
    # retains every callback in source order.
    for method, func, fp, fpp, name in (
        ("newton", f1, f1_1, f1_2, "f1"),
        ("newton", f2, f2_1, f2_2, "f2"),
        ("halley", f1, f1_1, f1_2, "f1"),
        ("halley", f2, f2_1, f2_2, "f2"),
        ("secant", f1, f1_1, f1_2, "f1"),
        ("secant", f2, f2_1, f2_2, "f2"),
    ):
        calls: list[tuple[str, float, float]] = []

        def wrapped_f(x: float) -> float:
            value = float(func(x))
            calls.append(("f", float(x), value))
            return value

        def wrapped_fp(x: float) -> float:
            value = float(fp(x))
            calls.append(("fprime", float(x), value))
            return value

        def wrapped_fpp(x: float) -> float:
            value = float(fpp(x))
            calls.append(("fprime2", float(x), value))
            return value

        kwargs: dict[str, object] = {"method": method, "x0": 3.0, "xtol": 1e-6}
        if method in ("newton", "halley"):
            kwargs["fprime"] = wrapped_fp
        if method == "halley":
            kwargs["fprime2"] = wrapped_fpp
        result = optimize.root_scalar(wrapped_f, **kwargs)
        if not result.converged:
            raise RuntimeError(f"SciPy root_scalar did not converge: {method}:{name}")
        run, trace = _record_function_run(
            f"root_scalar:{method}:{name}",
            f"root_scalar/{method}",
            name,
            float(result.root),
            int(result.iterations),
            int(result.function_calls),
            str(result.flag),
            {"a_or_x0": 3.0, "xtol": 1e-6, "rtol": 0.0},
            calls,
        )
        runs.append(run)
        requests.extend(trace)

    return runs, requests


def _generate_fixed_point_runs() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    runs: list[dict[str, object]] = []
    requests: list[dict[str, object]] = []
    for method in ("del2", "iteration"):
        run_id = f"fixed_point:{method}:sqrt"
        calls: list[dict[str, object]] = []

        def traced(x: float) -> float:
            value = math.sqrt(x)
            calls.append({"id": run_id, "seq": len(calls), "x": float(x), "g_x": value})
            return value

        root = float(optimize.fixed_point(traced, 1.05, xtol=1e-8, maxiter=500, method=method))
        runs.append(
            {
                "id": run_id,
                "method": method,
                "source_case": "TestFixedPoint.test_scalar_basic2",
                "x0": 1.05,
                "xtol": 1e-8,
                "maxiter": 500,
                "root": root,
                "function_calls": len(calls),
            }
        )
        requests.extend(calls)
    return runs, requests


def _generate_mathematical_roots() -> list[dict[str, object]]:
    roots: list[dict[str, object]] = []
    with mp.workdps(100):
        low = mp.findroot(lambda x: mp.sin(x) - x / 2, (mp.mpf("1.5"), mp.mpf("2")))
    with mp.workdps(200):
        high = mp.findroot(lambda x: mp.sin(x) - x / 2, (mp.mpf("1.5"), mp.mpf("2")))
    with mp.workdps(100):
        if abs(low - high) > mp.mpf("1e-90"):
            raise RuntimeError("mpmath root did not agree at 100 and 200 decimal digits")
    roots.append({"id": "aps.01.00", "root_decimal": mp.nstr(high, 80), "agreement_digits": 90})
    return roots


def _outputs() -> dict[str, tuple[list[str], list[dict[str, object]]]]:
    if scipy.__version__ != "1.16.3" or np.__version__ != "2.3.5" or mp.__version__ != "1.3.0":
        raise RuntimeError(
            f"generator requires SciPy 1.16.3, NumPy 2.3.5 and mpmath 1.3.0; got "
            f"{scipy.__version__}, {np.__version__}, {mp.__version__}"
        )
    runs, requests = _generate_root_runs()
    fixed_runs, fixed_requests = _generate_fixed_point_runs()
    return {
        "runs.csv": (
            ["id", "method", "source_case", "a_or_x0", "b_or_x1", "xtol", "rtol", "maxiter", "status", "root", "iterations", "function_calls"],
            runs,
        ),
        "requests.csv": (
            ["id", "seq", "kind", "x", "f", "fprime", "fprime2"],
            requests,
        ),
        "fixed_point_runs.csv": (
            ["id", "method", "source_case", "x0", "xtol", "maxiter", "root", "function_calls"],
            fixed_runs,
        ),
        "fixed_point_requests.csv": (["id", "seq", "x", "g_x"], fixed_requests),
        "mathematical_roots.csv": (
            ["id", "root_decimal", "agreement_digits"],
            _generate_mathematical_roots(),
        ),
    }


EXACT_COLUMNS = {
    "runs.csv": ["id", "method", "source_case", "maxiter", "status", "iterations", "function_calls"],
    "requests.csv": ["id", "seq", "kind"],
    "fixed_point_runs.csv": ["id", "method", "source_case", "maxiter", "function_calls"],
    "fixed_point_requests.csv": ["id", "seq"],
    "mathematical_roots.csv": ["id", "root_decimal", "agreement_digits"],
}
FLOAT_COLUMNS = {
    "runs.csv": ["a_or_x0", "b_or_x1", "xtol", "rtol", "root"],
    "requests.csv": ["x", "f", "fprime", "fprime2"],
    "fixed_point_runs.csv": ["x0", "xtol", "root"],
    "fixed_point_requests.csv": ["x", "g_x"],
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
        failures += reference_data.check(
            old_keyed,
            new_keyed,
            EXACT_COLUMNS.get(name, []),
            0.0,
            {},
            row_key="id",
        ) if name in EXACT_COLUMNS else 0
        if name in FLOAT_COLUMNS:
            failures += reference_data.check(old_keyed, new_keyed, FLOAT_COLUMNS[name], TOL, {}, row_key="id")
        print(f"checked {args.data / name} ({len(new_rows)} rows)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
