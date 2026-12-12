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

Each callback value handed to SciPy is the same formula evaluated in MP_DPS-digit
mpmath arithmetic and rounded to binary64 (see MP_FUNCTIONS), so the recorded
request streams do not depend on the host libm.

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
from scipy.optimize import _tstutils as tst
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


# Platform-independent callback values. SciPy's APS functions evaluate exp, sin, pow and sums through the host libm and
# NumPy, whose last-ulp results differ between hosts (the generation host and one Ubuntu 24.04 GitHub runner host, CI run
# 47725828278; runners of the same image differ among themselves). Near a root those functions cancel, so one ulp changed signs, iteration counts and even
# the returned root. The generator therefore hands SciPy each function's value rounded from MP_DPS-digit mpmath arithmetic
# on the same binary64 argument: the same formula as SciPy's (including its constants, derivative expressions and branch
# conditions), but a value every platform computes identically. SciPy's root-finding loops then use only IEEE arithmetic.
# _check_translations() compares each translation with SciPy's own float evaluation away from the roots.
MP_DPS = 60


def _aps02_sum(x, power):
    return mp.fsum(mp.mpf((2 * i - 5) ** 2) / (x - i * i) ** power for i in range(1, 21))


def _aps13_scale(x):
    """SciPy's aps13 returns 0 at x = 0 and where 1/x**2 exceeds log(DBL_MAX); otherwise 1/exp(1/x**2)."""
    if x == 0:
        return None
    y = 1 / (x * x)
    if y > mp.log(mp.mpf(sys.float_info.max)):
        return None
    return y


def _aps15_inside(x, n):
    return 0 <= x <= mp.mpf("2e-3") / (1 + n)


MP_FUNCTIONS = {
    f1: lambda x: x * x - 2 * x - 1,
    f1_1: lambda x: 2 * x - 2,
    f1_2: lambda x: mp.mpf(2),
    f2: lambda x: mp.exp(x) - mp.cos(x),
    f2_1: lambda x: mp.exp(x) + mp.sin(x),
    f2_2: lambda x: mp.exp(x) + mp.cos(x),
    tst.aps01_f: lambda x: mp.sin(x) - x / 2,
    tst.aps01_fp: lambda x: mp.cos(x) - mp.mpf(1) / 2,
    tst.aps01_fpp: lambda x: -mp.sin(x),
    tst.aps02_f: lambda x: -2 * _aps02_sum(x, 3),
    tst.aps02_fp: lambda x: 6 * _aps02_sum(x, 4),
    tst.aps02_fpp: lambda x: 24 * _aps02_sum(x, 5),
    tst.aps03_f: lambda x, a, b: a * x * mp.exp(b * x),
    tst.aps03_fp: lambda x, a, b: a * (b * x + 1) * mp.exp(b * x),
    tst.aps03_fpp: lambda x, a, b: a * (b * (b * x + 1) + b) * mp.exp(b * x),
    tst.aps04_f: lambda x, n, a: x**n - a,
    tst.aps04_fp: lambda x, n, a: n * x ** (n - 1),
    tst.aps04_fpp: lambda x, n, a: n * (n - 1) * x ** (n - 2),
    tst.aps05_f: lambda x: mp.sin(x) - mp.mpf(1) / 2,
    tst.aps05_fp: lambda x: mp.cos(x),
    tst.aps05_fpp: lambda x: -mp.sin(x),
    tst.aps06_f: lambda x, n: 2 * x * mp.exp(-n) - 2 * mp.exp(-n * x) + 1,
    tst.aps06_fp: lambda x, n: 2 * mp.exp(-n) + 2 * n * mp.exp(-n * x),
    tst.aps06_fpp: lambda x, n: -2 * n * n * mp.exp(-n * x),
    tst.aps07_f: lambda x, n: (1 + (1 - n) ** 2) * x - (1 - n * x) ** 2,
    tst.aps07_fp: lambda x, n: (1 + (1 - n) ** 2) + 2 * n * (1 - n * x),
    tst.aps07_fpp: lambda x, n: -2 * n * n,
    tst.aps08_f: lambda x, n: x * x - (1 - x) ** n,
    tst.aps08_fp: lambda x, n: 2 * x + n * (1 - x) ** (n - 1),
    tst.aps08_fpp: lambda x, n: 2 - n * (n - 1) * (1 - x) ** (n - 2),
    tst.aps09_f: lambda x, n: (1 + (1 - n) ** 4) * x - (1 - n * x) ** 4,
    tst.aps09_fp: lambda x, n: (1 + (1 - n) ** 4) + 4 * n * (1 - n * x) ** 3,
    # SciPy's expression, kept as written (the exact second derivative has n**2).
    tst.aps09_fpp: lambda x, n: -12 * n * (1 - n * x) ** 2,
    tst.aps10_f: lambda x, n: mp.exp(-n * x) * (x - 1) + x**n,
    tst.aps10_fp: lambda x, n: mp.exp(-n * x) * (-n * (x - 1) + 1) + n * x ** (n - 1),
    tst.aps10_fpp: lambda x, n: mp.exp(-n * x) * (-n * (-n * (x - 1) + 1) + -n * x) + n * (n - 1) * x ** (n - 2),
    tst.aps11_f: lambda x, n: (n * x - 1) / ((n - 1) * x),
    tst.aps11_fp: lambda x, n: 1 / (n - 1) / x**2,
    tst.aps11_fpp: lambda x, n: -2 / (n - 1) / x**3,
    tst.aps12_f: lambda x, n: mp.power(x, 1 / n) - mp.power(n, 1 / n),
    tst.aps12_fp: lambda x, n: mp.power(x, (1 - n) / n) / n,
    tst.aps12_fpp: lambda x, n: mp.power(x, (1 - 2 * n) / n) * (1 / n) * (1 - n) / n,
    tst.aps13_f: lambda x: 0 if (y := _aps13_scale(x)) is None else x / mp.exp(y),
    tst.aps13_fp: lambda x: 0 if (y := _aps13_scale(x)) is None else (1 + 2 / x**2) / mp.exp(y),
    tst.aps13_fpp: lambda x: 0 if (y := _aps13_scale(x)) is None else 2 * (2 - x**2) / x**5 / mp.exp(y),
    tst.aps14_f: lambda x, n: -n / 20 if x <= 0 else n / 20 * (x / mp.mpf("1.5") + mp.sin(x) - 1),
    tst.aps14_fp: lambda x, n: 0 if x <= 0 else n / 20 * (1 / mp.mpf("1.5") + mp.cos(x)),
    tst.aps14_fpp: lambda x, n: 0 if x <= 0 else -n / 20 * mp.sin(x),
    tst.aps15_f: lambda x, n: (
        mp.mpf("-0.859") if x < 0
        else mp.e - mp.mpf("1.859") if x > mp.mpf("2e-3") / (1 + n)
        else mp.exp((n + 1) * x / 2 * 1000) - mp.mpf("1.859")
    ),
    tst.aps15_fp: lambda x, n: (
        mp.exp((n + 1) * x / 2 * 1000) * (n + 1) / 2 * 1000 if _aps15_inside(x, n) else mp.e - mp.mpf("1.859")
    ),
    tst.aps15_fpp: lambda x, n: (
        mp.exp((n + 1) * x / 2 * 1000) * (n + 1) / 2 * 1000 * (n + 1) / 2 * 1000
        if _aps15_inside(x, n) else mp.e - mp.mpf("1.859")
    ),
}


def rounded(func):
    """Return func's value rounded from MP_DPS-digit mpmath arithmetic on the same binary64 argument."""
    impl = MP_FUNCTIONS[func]

    def evaluate(x, *args):
        with mp.workdps(MP_DPS):
            value = impl(mp.mpf(float(x)), *(mp.mpf(arg) for arg in args))
            if not isinstance(value, (int, mp.mpf)):
                raise ValueError(f"{func.__name__}({x!r}, {args!r}) is not real: {value!r}")
            return float(value)

    evaluate.__name__ = func.__name__
    return evaluate


def _check_translations(cases) -> None:
    """Each translation must agree with SciPy's own float evaluation at points away from the root."""
    worst = 0.0
    for case in cases:
        points = [float(case["x0"])] + [float(v) for v in case.get("bracket", ())]
        for key in ("f", "fprime", "fprime2"):
            func = case[key]
            for x in points:
                try:
                    expected = float(func(x, *case["args"]))
                except ZeroDivisionError:
                    continue  # SciPy's own callback is undefined there (0.0 to a negative power).
                if not math.isfinite(expected):
                    continue
                actual = rounded(func)(x, *case["args"])
                scale = max(abs(expected), abs(actual))
                if scale == 0.0:
                    continue
                difference = abs(expected - actual) / scale
                worst = max(worst, difference)
                if difference > 1e-9:
                    raise AssertionError(
                        f"{case['ID']} {func.__name__}({x!r}): mpmath {actual!r} vs SciPy {expected!r}"
                    )
    print(f"mpmath translations agree with SciPy's float callbacks within {worst:.1e} relative away from the roots")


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
    _check_translations(get_tests("aps"))
    for method in BRACKET_METHODS:
        for case in aps_smooth:
            run_id = f"{method}:{case['ID']}"
            calls: list[tuple[str, float, float]] = []

            def traced(x: float, *args: object) -> float:
                value = rounded(case["f"])(x, *args)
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
                value = rounded(case["f"])(x, *args)
                calls.append(("f", float(x), value))
                return value

            def traced_fp(x: float, *args: object) -> float:
                value = rounded(case["fprime"])(x, *args)
                calls.append(("fprime", float(x), value))
                return value

            def traced_fpp(x: float, *args: object) -> float:
                value = rounded(case["fprime2"])(x, *args)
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
            value = rounded(func)(x)
            calls.append(("f", float(x), value))
            return value

        def wrapped_fp(x: float) -> float:
            value = rounded(fp)(x)
            calls.append(("fprime", float(x), value))
            return value

        def wrapped_fpp(x: float) -> float:
            value = rounded(fpp)(x)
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
