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
"""

from __future__ import annotations

import argparse
import csv
import datetime
import difflib
import io
import math
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
import scipy.optimize as so
import scipy.optimize._optimize as oo

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "crates" / "tsci-optimize" / "tests" / "data" / "cg"
SCIPY_COMMIT = "b9105ccc2237f57acb1060202cd77f6dd264fb34"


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


def data_lines(text):
    return "\n".join(line for line in text.splitlines() if not line.startswith("#")) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare regenerated fixture data without writing it")
    args = parser.parse_args()
    generated = generate()
    if args.check:
        failed = False
        for name, expected in generated.items():
            path = DATA / name
            actual = path.read_text() if path.exists() else ""
            if data_lines(actual) != data_lines(expected):
                failed = True
                print(f"{name}: differs from regenerated SciPy data")
                print("".join(difflib.unified_diff(data_lines(actual).splitlines(True), data_lines(expected).splitlines(True), fromfile=str(path), tofile="regenerated")))
            elif f"scipy 1.16.3 ({SCIPY_COMMIT[:7]})" not in actual or "numpy 2.3.5" not in actual:
                failed = True
                print(f"{name}: committed version metadata is missing or stale")
        print("check:", "FAILED" if failed else "ok")
        return 1 if failed else 0
    DATA.mkdir(parents=True, exist_ok=True)
    for name, text in generated.items():
        (DATA / name).write_text(text)
    print(f"wrote {len(generated)} reference files for 74 SciPy CG runs to {DATA}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
