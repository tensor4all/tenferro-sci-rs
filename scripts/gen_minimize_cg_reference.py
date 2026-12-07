# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["scipy==1.16.3", "numpy==2.3.5"]
# ///
"""Generate and check SciPy 1.16.3 nonlinear-CG reference runs.

Run from the repository root:

    uv run scripts/gen_minimize_cg_reference.py
    uv run scripts/gen_minimize_cg_reference.py --check

The reference implementation is scipy/optimize/_optimize.py::_minimize_cg and
_line_search_wolfe12 at commit b9105ccc2237f57acb1060202cd77f6dd264fb34.
The fixtures include the SciPy test_optimize.py entropy problem and its
one-dimensional exponential corner case. The latter uses SciPy's default
absolute finite-difference step and checks every start in the upstream test.
The checker pins row/column structure, counts and decisions exactly, and
compares floating-point cells within a 1e-8 scaled difference: every cell of
runs.csv, and the line-search rows of each run up to its comparison prefix.
Past the prefix, the drift is reported without failing (see PLATFORM_FIRST_OUTSIDE).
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

import reference_data
import numpy as np
import scipy
import scipy.optimize as so
import scipy.optimize._optimize as oo

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "crates" / "tsci-optimize" / "tests" / "data" / "cg"
SCIPY_COMMIT = "b9105ccc2237f57acb1060202cd77f6dd264fb34"
SCIPY_REPRO_RTOL = 1e-8
# The rule of the BFGS and L-BFGS data: a run's line-search rows (searches.csv, extra_conditions.csv) are compared within
# SCIPY_REPRO_RTOL for its first (smallest first-outside search index observed on any checked platform) - PREFIX_MARGIN
# searches; later rows are reported, never failing. Counts, statuses, decisions and runs.csv compare on every row.
# The Rust replay compares against the committed rows, so it does not depend on the prefix.
PREFIX_MARGIN = 2
# First search with a cell outside SCIPY_REPRO_RTOL on one Ubuntu 24.04 GitHub runner host (CI run 47724050254, identical
# on its rerun). Every row agrees on the generation host and on another runner host (CI run 47727554966): runners of the
# same image differ in last-ulp results. Rosenbrock drifts in the ill-conditioned tail (|g| ~ 1e-5): from 1.3e-8 in alpha
# at search 26 to 3e-6 in g and p by search 32, while its final point stays within 1e-8. The exponential corner runs use SciPy's forward-difference
# gradient, whose step h ~ sqrt(eps) amplifies a one-ulp change of exp to about 1e-8 relative in g (observed up to 3.7e-8).
PLATFORM_FIRST_OUTSIDE = {
    "rosenbrock_wolfe2": 26,
    "exp_corner_06": 0,
    "exp_corner_15": 0,
    "exp_corner_31": 0,
    "exp_corner_36": 0,
    "exp_corner_49": 0,
}
SEARCH_COLUMN = {"searches.csv": "index", "extra_conditions.csv": "search"}

NUMERIC_COLUMNS = {
    "runs.csv": ("x0", "x", "fun", "jac"),
    "searches.csv": ("x", "g", "p", "f", "old_old_f", "alpha", "x_next"),
    "extra_conditions.csv": ("alpha", "x", "f", "g"),
}


def fl(x) -> str:
    if x is None:
        return "none"
    x = float(x)
    if math.isnan(x):
        return "nan"
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return repr(x)


def vec(x) -> str:
    return ";".join(fl(t) for t in np.asarray(x, dtype=float).ravel())


def run_case(ident, objective, x0, *, jac, options):
    """Run SciPy unchanged while observing line searches and extra-condition calls."""
    searches = []
    trials = []
    active = None
    original_search = oo._line_search_wolfe12
    original_wolfe2 = oo.line_search_wolfe2

    def observed_wolfe2(*args, **kwargs):
        if active is not None:
            active["wolfe2_calls"] += 1
        return original_wolfe2(*args, **kwargs)

    def observed_search(f, fprime, xk, pk, gfk, old_fval, old_old_fval, **kwargs):
        nonlocal active
        entry = {
            "run": ident,
            "index": len(searches),
            "x": vec(xk),
            "g": vec(gfk),
            "p": vec(pk),
            "f": fl(old_fval),
            "old_old_f": fl(old_old_fval),
            "wolfe2_calls": 0,
            "extra_checks": 0,
            "extra_rejections": 0,
            "alpha": "none",
            "fc": 0,
            "gc": 0,
        }
        searches.append(entry)
        active = entry
        condition = kwargs.get("extra_condition")
        if condition is not None:
            def observed_condition(alpha, x, fval, gval):
                accepted = bool(condition(alpha, x, fval, gval))
                phase = "wolfe2" if entry["wolfe2_calls"] else "wolfe1"
                trials.append({
                    "run": ident,
                    "search": entry["index"],
                    "phase": phase,
                    "alpha": fl(alpha),
                    "x": vec(x),
                    "f": fl(fval),
                    "g": vec(gval),
                    "accepted": str(accepted).lower(),
                })
                entry["extra_checks"] += 1
                entry["extra_rejections"] += int(not accepted)
                return accepted

            kwargs["extra_condition"] = observed_condition
        try:
            answer = original_search(f, fprime, xk, pk, gfk, old_fval, old_old_fval, **kwargs)
            if answer is not None:
                entry["alpha"] = fl(answer[0])
                entry["fc"] = int(answer[1])
                entry["gc"] = int(answer[2])
            return answer
        except Exception as exc:
            entry["error"] = type(exc).__name__
            raise
        finally:
            active = None

    oo._line_search_wolfe12 = observed_search
    oo.line_search_wolfe2 = observed_wolfe2
    trajectory = []
    try:
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            res = so.minimize(
                objective,
                np.asarray(x0, dtype=float),
                method="CG",
                jac=jac,
                callback=lambda x: trajectory.append(np.array(x, copy=True)),
                options=options,
            )
    finally:
        oo._line_search_wolfe12 = original_search
        oo.line_search_wolfe2 = original_wolfe2

    for index, entry in enumerate(searches):
        entry["x_next"] = vec(trajectory[index]) if index < len(trajectory) else "none"
    return res, searches, trials


def problems():
    F = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0], [1.0, 0.0, 1.0],
                  [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    K = np.array([1.0, 0.3, 0.5])

    A = np.array([[3.0, 1.0], [1.0, 2.0]])
    b = np.array([1.0, -2.0])

    def rosenbrock_value(x):
        a, b_ = x
        return (1.0 - a) ** 2 + 100.0 * (b_ - a * a) ** 2

    def rosenbrock_grad(x):
        a, b_ = x
        return np.array([
            -2.0 * (1.0 - a) - 400.0 * a * (b_ - a * a),
            200.0 * (b_ - a * a),
        ])

    def quadratic_value(x):
        return 0.5 * np.dot(x, np.dot(A, x)) - np.dot(b, x)

    def quadratic_grad(x):
        return np.dot(A, x) - b

    def entropy_value(x):
        log_pdot = np.dot(F, x)
        log_z = np.log(sum(np.exp(log_pdot)))
        return log_z - np.dot(K, x)

    def entropy_grad(x):
        log_pdot = np.dot(F, x)
        log_z = np.log(sum(np.exp(log_pdot)))
        p = np.exp(log_pdot - log_z)
        return np.dot(F.transpose(), p) - K

    cases = [
        ("rosenbrock_wolfe2", rosenbrock_value, rosenbrock_grad, [-1.2, 1.0]),
        ("quadratic", quadratic_value, quadratic_grad, [2.0, -1.0]),
        ("entropy", entropy_value, entropy_grad, [0.0, 0.0, 0.0]),
    ]

    def exponential(x):
        return 2.5 * (1.0 - np.exp(-1.5 * (x[0] - 0.5))) ** 2

    # scipy/optimize/tests/test_optimize.py::test_cg_cornercase (SciPy v1.16.3).
    for i, x0 in enumerate(np.linspace(-0.75, 3.0, 71)):
        cases.append((f"exp_corner_{i:02d}", exponential, None, [float(x0)]))
    return cases


def render(rows, headers):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=headers, lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    version = (
        f"# scipy {scipy.__version__} ({SCIPY_COMMIT[:7]}), numpy {np.__version__}, "
        f"python {platform.python_version()}\n"
    )
    return (
        f"# generated by scripts/gen_minimize_cg_reference.py on {datetime.date.today().isoformat()}\n"
        + version
        + "# method=CG gtol=1e-5 c1=1e-4 c2=0.4 maxiter=200*n line_search=wolfe1_then_wolfe2\n"
        + buf.getvalue()
    )


def generate():
    if scipy.__version__ != "1.16.3" or np.__version__ != "2.3.5":
        raise RuntimeError(f"expected scipy 1.16.3 and numpy 2.3.5, got {scipy.__version__} and {np.__version__}")
    runs, searches, trials = [], [], []
    for ident, objective, jac, x0 in problems():
        opts = {"gtol": 1e-5, "c1": 1e-4, "c2": 0.4, "maxiter": len(x0) * 200}
        res, local_searches, local_trials = run_case(ident, objective, x0, jac=jac, options=opts)
        runs.append({
            "id": ident,
            "x0": vec(x0),
            "x": vec(res.x),
            "fun": fl(res.fun),
            "jac": vec(res.jac),
            "success": str(bool(res.success)).lower(),
            "status": int(res.status),
            "nit": int(res.nit),
            "nfev": int(res.nfev),
            "njev": int(res.njev),
            "searches": len(local_searches),
            "wolfe2_calls": sum(e["wolfe2_calls"] for e in local_searches),
            "extra_checks": sum(e["extra_checks"] for e in local_searches),
            "extra_rejections": sum(e["extra_rejections"] for e in local_searches),
        })
        searches.extend(local_searches)
        trials.extend(local_trials)
    if len(runs) != 74:
        raise AssertionError(f"expected 74 runs, got {len(runs)}")
    exp_runs = [row for row in runs if row["id"].startswith("exp_corner_")]
    if not all(row["success"] == "true" for row in exp_runs):
        bad = [row["id"] for row in exp_runs if row["success"] != "true"]
        raise AssertionError(f"SciPy corner cases failed: {bad}")
    if not any(row["extra_rejections"] >= 2 for row in exp_runs):
        raise AssertionError("the exponential corner fixture no longer rejects several Wolfe steps")
    if not any(row["wolfe2_calls"] for row in runs if row["id"] == "rosenbrock_wolfe2"):
        raise AssertionError("Rosenbrock did not exercise the Wolfe2 fallback")
    return {
        "runs.csv": render(runs, ["id", "x0", "x", "fun", "jac", "success", "status", "nit", "nfev", "njev", "searches", "wolfe2_calls", "extra_checks", "extra_rejections"]),
        "searches.csv": render(searches, ["run", "index", "x", "g", "p", "f", "old_old_f", "alpha", "fc", "gc", "wolfe2_calls", "extra_checks", "extra_rejections", "x_next"]),
        "extra_conditions.csv": render(trials, ["run", "search", "phase", "alpha", "x", "f", "g", "accepted"]),
    }


def scaled_numeric_difference(old, new):
    """Largest component difference scaled by max(1, |old|, |new|)."""
    if old == new:
        return 0.0
    old_values, new_values = old.split(";"), new.split(";")
    if len(old_values) != len(new_values):
        return math.inf
    largest = 0.0
    try:
        for old_text, new_text in zip(old_values, new_values):
            old_value, new_value = float(old_text), float(new_text)
            if math.isnan(old_value) or math.isnan(new_value):
                if math.isnan(old_value) and math.isnan(new_value):
                    continue
                return math.inf
            if math.isinf(old_value) or math.isinf(new_value):
                if old_value == new_value:
                    continue
                return math.inf
            largest = max(
                largest,
                abs(old_value - new_value) / max(1.0, abs(old_value), abs(new_value)),
            )
    except ValueError:
        return math.inf
    return largest


def comparison_prefix(run):
    """Number of leading searches of a run whose line-search rows are compared."""
    first_outside = PLATFORM_FIRST_OUTSIDE.get(run)
    return math.inf if first_outside is None else max(first_outside - PREFIX_MARGIN, 0)


def check_file(name, expected, actual_text):
    """Check exact row structure and discrete fields, then tolerate float rounding."""
    expected_columns, expected_rows = reference_data.parse_csv(expected)
    actual_columns, actual_rows = reference_data.parse_csv(actual_text)
    if actual_columns != expected_columns:
        print(f"{name}: columns differ: committed {actual_columns}, regenerated {expected_columns}")
        return 1
    if len(actual_rows) != len(expected_rows):
        print(f"{name}: row count differs: committed {len(actual_rows)}, regenerated {len(expected_rows)}")
        return 1

    numeric = set(NUMERIC_COLUMNS[name])
    exact_columns = [column for column in expected_columns if column not in numeric]
    structural_errors = 0
    for index, (actual, expected_row) in enumerate(zip(actual_rows, expected_rows)):
        for column in exact_columns:
            if actual[column] != expected_row[column]:
                structural_errors += 1
                print(
                    f"{name}: row {index} {column} differs: "
                    f"committed {actual[column]!r}, regenerated {expected_row[column]!r}"
                )
        # The shared helper compares keyed rows; the index also pins their order.
        actual["_row_index"] = str(index)
        expected_row["_row_index"] = str(index)

    comparisons = {
        column: (
            lambda old, new, field=column: scaled_numeric_difference(old[field], new[field])
        )
        for column in NUMERIC_COLUMNS[name]
    }
    compared = list(range(len(actual_rows)))
    search_column = SEARCH_COLUMN.get(name)
    if search_column is not None:
        compared = [
            index for index, row in enumerate(actual_rows)
            if int(row[search_column]) < comparison_prefix(row["run"])
        ]
        past = sorted(set(range(len(actual_rows))) - set(compared))
        drift = max(
            (
                comparisons[column](actual_rows[index], expected_rows[index])
                for index in past
                for column in NUMERIC_COLUMNS[name]
            ),
            default=0.0,
        )
        print(
            f"{name}: {len(compared)} rows inside the comparison prefixes; "
            f"{len(past)} rows past them, largest scaled drift {drift:.1e} (reported, not failing)"
        )
    actual_rows = [actual_rows[index] for index in compared]
    expected_rows = [expected_rows[index] for index in compared]
    numeric_errors = reference_data.check(
        actual_rows,
        expected_rows,
        comparisons,
        SCIPY_REPRO_RTOL,
        {},
        row_key="_row_index",
        labels={column: f"{name}.{column}" for column in NUMERIC_COLUMNS[name]},
    )
    return structural_errors + numeric_errors


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare regenerated fixture data without writing it")
    args = parser.parse_args()
    generated = generate()
    if args.check:
        errors = 0
        run_ids = {row["id"] for row in reference_data.parse_csv(generated["runs.csv"])[1]}
        for run in sorted(PLATFORM_FIRST_OUTSIDE.keys() - run_ids):
            errors += 1
            print(f"PLATFORM_FIRST_OUTSIDE names a run that no longer exists: {run}")
        for name, expected in generated.items():
            path = DATA / name
            actual = path.read_text() if path.exists() else ""
            if not path.exists():
                errors += 1
                print(f"{name}: missing committed reference data")
                continue
            if f"scipy 1.16.3 ({SCIPY_COMMIT[:7]})" not in actual or "numpy 2.3.5" not in actual:
                errors += 1
                print(f"{name}: committed version metadata is missing or stale")
            errors += check_file(name, expected, actual)
        print(
            f"check: {'FAILED' if errors else 'ok'} "
            f"({SCIPY_REPRO_RTOL:g} scaled tolerance for floats inside the comparison prefixes; "
            f"structure, counts and decisions exact)"
        )
        return 1 if errors else 0
    DATA.mkdir(parents=True, exist_ok=True)
    for name, text in generated.items():
        (DATA / name).write_text(text)
    print(f"wrote {len(generated)} reference files for 74 SciPy CG runs to {DATA}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
