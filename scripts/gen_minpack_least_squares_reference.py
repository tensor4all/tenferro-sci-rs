# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["scipy==1.16.3", "numpy==2.3.5"]
# ///
"""Generate and check SciPy MINPACK least-squares reference rows.

Run with ``uv run scripts/gen_minpack_least_squares_reference.py`` to write the
recorded SciPy 1.16.3 results, or add ``--check`` to regenerate in memory and
compare without writing.  The reference code is pinned at SciPy commit
``b9105ccc2237f57acb1060202cd77f6dd264fb34``.
"""

from __future__ import annotations

import argparse
import datetime
import math
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import least_squares, leastsq as scipy_leastsq

from reference_data import ToleranceException

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "crates/tsci-optimize/tests/data/minpack/least_squares.csv"
LEASTSQ_DATA = ROOT / "crates/tsci-optimize/tests/data/minpack/leastsq.csv"
SCIPY_COMMIT = "b9105ccc2237f57acb1060202cd77f6dd264fb34"
SCIPY_REPRO_RTOL = 1e-7
# quadratic_jac stops on gtol, so its optimality ||J^T r||_inf (about 1.2e-11) is the rounding residue of 40 cancelling
# products. One Ubuntu 24.04 GitHub runner host (CI run 47725347097) gives a value 1.8e-5 relative, 2.2e-16 absolute, away
# from the generation host; another (CI run 47727554966) reproduces it exactly. x, fun and cost stay within SCIPY_REPRO_RTOL.
LEAST_SQUARES_EXCEPTIONS = {
    ("quadratic_jac", "optimality"): ToleranceException(
        1e-4, "gtol stop: optimality is the rounding residue of J^T r (1.8e-5 relative, 2.2e-16 absolute, on one runner host)"
    ),
}


def rosenbrock(x):
    return np.array([10.0 * (x[1] - x[0] * x[0]), 1.0 - x[0]])


def rosenbrock_jac(x):
    return np.array([[-20.0 * x[0], 10.0], [-1.0, 0.0]])


def linear(x):
    a = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 7.0]])
    b = np.array([1.0, 2.0, 3.0])
    return a @ x - b


def linear_jac(_x):
    return np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 7.0]])


def quadratic_data():
    x = np.linspace(0.0, 10.0, 40)
    a, b, c = 3.1, 42.0, -304.2
    y = a * x**2 + b * x + c
    rng = np.random.RandomState(0)
    return x, y + 0.01 * rng.standard_normal(y.shape)


def quadratic_residuals(p):
    x, y = quadratic_data()
    a, b, c = p
    return y - (a * x**2 + b * x + c)


def quadratic_jac(_p):
    x, _y = quadratic_data()
    return -np.column_stack((x**2, x, np.ones_like(x)))


CASES = [
    ("rosen_fd", rosenbrock, "2-point", [-1.2, 1.0], {}),
    ("rosen_jac", rosenbrock, rosenbrock_jac, [-1.2, 1.0], {}),
    ("linear_jac", linear, linear_jac, [0.0, 0.0], {}),
    ("quadratic_fd", quadratic_residuals, "2-point", [0.0, 0.0, 0.0], {}),
    ("quadratic_jac", quadratic_residuals, quadratic_jac, [0.0, 0.0, 0.0], {}),
    ("rosen_gtol", rosenbrock, rosenbrock_jac, [-1.2, 1.0], {"gtol": 1.0}),
    ("rosen_ftol", rosenbrock, rosenbrock_jac, [-1.2, 1.0], {"ftol": 0.5, "xtol": 1e-12, "gtol": 1e-12}),
    ("rosen_xtol", rosenbrock, rosenbrock_jac, [-1.2, 1.0], {"ftol": 1e-12, "xtol": 0.5, "gtol": 1e-12}),
    ("rosen_ftol_xtol", rosenbrock, rosenbrock_jac, [-1.2, 1.0], {"ftol": 100.0, "xtol": 0.5, "gtol": 1e-12}),
    ("rosen_max_nfev", rosenbrock, rosenbrock_jac, [-1.2, 1.0], {"max_nfev": 1}),
]

LEASTSQ_CASES = [
    ("rosen_fd", rosenbrock, None, [-1.2, 1.0]),
    ("rosen_jac", rosenbrock, rosenbrock_jac, [-1.2, 1.0]),
    ("quadratic_fd", quadratic_residuals, None, [0.0, 0.0, 0.0]),
    ("quadratic_jac", quadratic_residuals, quadratic_jac, [0.0, 0.0, 0.0]),
]


def cell(x) -> str:
    if x is None:
        return "none"
    if isinstance(x, (float, np.floating)):
        x = float(x)
        if math.isnan(x):
            return "nan"
        if math.isinf(x):
            return "inf" if x > 0 else "-inf"
        return repr(x)
    if isinstance(x, (np.ndarray, list, tuple)):
        return ";".join(cell(v) for v in np.asarray(x).ravel())
    return str(x)


def rows():
    out = []
    for case_id, fun, jac, x0, options in CASES:
        result = least_squares(fun, x0, jac=jac, method="lm", **options)
        option_text = ";".join(f"{key}={value!r}" for key, value in sorted(options.items())) or "defaults"
        out.append({
            "id": case_id,
            "jac": "finite_difference" if isinstance(jac, str) else "analytic",
            "options": option_text,
            "x0": cell(x0),
            "status": result.status,
            "nfev": result.nfev,
            "njev": "none" if result.njev is None else result.njev,
            "x": cell(result.x),
            "fun": cell(result.fun),
            "cost": cell(result.cost),
            "optimality": cell(result.optimality),
        })
    return out


def leastsq_rows():
    out = []
    for case_id, fun, jac, x0 in LEASTSQ_CASES:
        x, _cov, info, _message, ier = scipy_leastsq(
            fun, x0, Dfun=jac, full_output=True
        )
        out.append({
            "id": case_id,
            "jac": "finite_difference" if jac is None else "analytic",
            "x0": cell(x0),
            "ier": ier,
            "nfev": info["nfev"],
            "x": cell(x),
            "fun": cell(info["fvec"]),
        })
    return out


def render() -> str:
    import io
    import csv

    buf = io.StringIO(newline="")
    buf.write(
        f"# generated by scripts/gen_minpack_least_squares_reference.py on {datetime.date.today().isoformat()}\n"
        f"# scipy {scipy.__version__} ({SCIPY_COMMIT[:7]}), numpy {np.__version__}, python {platform.python_version()}\n"
        "# scipy.optimize.least_squares(method='lm'); status, nfev and njev exact; floats compared with relative tolerance 1e-7\n"
    )
    columns = ["id", "jac", "options", "x0", "status", "nfev", "njev", "x", "fun", "cost", "optimality"]
    writer = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows())
    return buf.getvalue()


def render_leastsq() -> str:
    import io
    import csv

    buf = io.StringIO(newline="")
    buf.write(
        f"# generated by scripts/gen_minpack_least_squares_reference.py on {datetime.date.today().isoformat()}\n"
        f"# scipy {scipy.__version__} ({SCIPY_COMMIT[:7]}), numpy {np.__version__}, python {platform.python_version()}\n"
        "# scipy.optimize.leastsq full_output=True; ier and nfev exact; floats compared with relative tolerance 1e-7\n"
    )
    columns = ["id", "jac", "x0", "ier", "nfev", "x", "fun"]
    writer = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(leastsq_rows())
    return buf.getvalue()


def render_quadratic_data() -> str:
    import io
    import csv

    x, y = quadratic_data()
    buf = io.StringIO(newline="")
    buf.write(
        f"# generated by scripts/gen_minpack_least_squares_reference.py on {datetime.date.today().isoformat()}\n"
        f"# scipy {scipy.__version__} ({SCIPY_COMMIT[:7]}), numpy {np.__version__}, python {platform.python_version()}\n"
        "# SciPy test_minpack.py TestLeastSq.setup_method; RandomState(0), y = 3.1*x^2 + 42*x - 304.2 + 0.01*N(0,1)\n"
    )
    writer = csv.DictWriter(buf, fieldnames=["x", "y"], lineterminator="\n")
    writer.writeheader()
    writer.writerow({"x": cell(x), "y": cell(y)})
    return buf.getvalue()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="compare regenerated rows with committed data")
    args = parser.parse_args()
    actual = render()
    leastsq_actual = render_leastsq()
    quadratic_actual = render_quadratic_data()
    if not args.check:
        DATA.parent.mkdir(parents=True, exist_ok=True)
        DATA.write_text(actual)
        LEASTSQ_DATA.write_text(leastsq_actual)
        DATA.with_name("quadratic_fit.csv").write_text(quadratic_actual)
        print(f"wrote {DATA.relative_to(ROOT)}")
        print(f"wrote {LEASTSQ_DATA.relative_to(ROOT)}")
        print(f"wrote {DATA.with_name('quadratic_fit.csv').relative_to(ROOT)}")
        return 0

    from reference_data import check, parse_csv

    if not DATA.exists():
        print(f"missing committed reference data: {DATA}")
        return 1
    input_path = DATA.with_name("quadratic_fit.csv")
    if not input_path.exists():
        print(f"missing committed input data: {input_path}")
        return 1
    input_columns, input_rows = parse_csv(input_path.read_text())
    generated_input_columns, generated_input_rows = parse_csv(quadratic_actual)
    if input_columns != generated_input_columns:
        print(
            "quadratic input columns differ: "
            f"committed={input_columns} regenerated={generated_input_columns}"
        )
        return 1
    if input_rows != generated_input_rows:
        print("quadratic fit inputs differ from the committed SciPy test inputs")
        return 1
    old_columns, old_rows = parse_csv(DATA.read_text())
    new_columns, new_rows = parse_csv(actual)
    if old_columns != new_columns:
        print(f"columns differ: committed={old_columns}, regenerated={new_columns}")
        return 1
    exact = ["jac", "options", "x0", "status", "nfev", "njev"]
    bad = 0
    for old, new in zip(old_rows, new_rows):
        for column in exact:
            if old[column] != new[column]:
                print(f"{old['id']}: {column} differs: committed={old[column]} regenerated={new[column]}")
                bad += 1
    bad += check(old_rows, new_rows, ["x", "fun", "cost", "optimality"], SCIPY_REPRO_RTOL, LEAST_SQUARES_EXCEPTIONS)
    if bad:
        return 1
    if not LEASTSQ_DATA.exists():
        print(f"missing committed reference data: {LEASTSQ_DATA}")
        return 1
    leastsq_columns, old_leastsq_rows = parse_csv(LEASTSQ_DATA.read_text())
    new_leastsq_columns, new_leastsq_rows = parse_csv(leastsq_actual)
    if leastsq_columns != new_leastsq_columns:
        print(f"leastsq columns differ: committed={leastsq_columns} regenerated={new_leastsq_columns}")
        return 1
    exact_leastsq = ["jac", "x0", "ier", "nfev"]
    for old, new in zip(old_leastsq_rows, new_leastsq_rows):
        for column in exact_leastsq:
            if old[column] != new[column]:
                print(f"leastsq {old['id']}: {column} differs: committed={old[column]} regenerated={new[column]}")
                bad += 1
    bad += check(old_leastsq_rows, new_leastsq_rows, ["x", "fun"], SCIPY_REPRO_RTOL, {})
    if bad:
        return 1
    print(f"SciPy {scipy.__version__} least-squares rows match the committed data (relative tolerance {SCIPY_REPRO_RTOL:g}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
