# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["scipy==1.16.3", "numpy==2.3.5"]
# ///
"""Generate and check SciPy 1.16.3 dogleg reference runs.

Run from the repository root:

    uv run scripts/gen_dogleg_reference.py
    uv run scripts/gen_dogleg_reference.py --check

The reference implementation is scipy/optimize/_trustregion.py::_minimize_trust_region
and scipy/optimize/_trustregion_dogleg.py::DoglegSubproblem at commit
b9105ccc2237f57acb1060202cd77f6dd264fb34.

dogleg solves the trust-region subproblem by the dogleg method (Nocedal &
Wright, page 73): it computes the Newton point (global minimum of the
quadratic model, via Cholesky factorization of the dense Hessian) and the
Cauchy point (minimum along the steepest descent direction), then follows
the dogleg path from the Cauchy point toward the Newton point until it
hits the trust-region boundary. The Hessian must be positive definite.

Unlike trust-ncg, dogleg requires the dense Hessian (``hess``); there is no
``hessp``-only path. SciPy's ``nhev`` for dogleg counts
``sf.nhev + nhessp[0]`` where ``sf.nhev`` is the number of distinct points
where the dense Hessian was evaluated and ``nhessp[0]`` counts internal
``hessp(x, p) = sf.hess(x).dot(p)`` calls (Cauchy point + model prediction).

Outputs (committed; regenerating them is a separate commit), all in
crates/tsci-optimize/tests/data/dogleg/:

* runs.csv -- one row per problem run: SciPy status, final x/fun/jac,
              nit, nfev, njev, nhev
* scipy_cases.csv -- the same columns for the starts and tol of SciPy's
              test_trustregion.py

Floats are written with repr(float(x)) (shortest round-trip), vectors
``;``-separated. No cell contains a comma or a quote.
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

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "crates" / "tsci-optimize" / "tests" / "data" / "dogleg"
SCIPY_COMMIT = "b9105ccc2237f57acb1060202cd77f6dd264fb34"
SCIPY_REPRO_RTOL = 1e-8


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


# ---------------------------------------------------------------------------
# Test problems. Same as the trust-ncg reference data.
# ---------------------------------------------------------------------------


def rosenbrock():
    def fun(x):
        a, b = x
        return (1.0 - a) ** 2 + 100.0 * (b - a * a) ** 2

    def grad(x):
        a, b = x
        return np.array([
            -2.0 * (1.0 - a) - 400.0 * a * (b - a * a),
            200.0 * (b - a * a),
        ])

    def hess(x):
        a, b = x
        return np.array([
            [2.0 - 400.0 * b + 1200.0 * a * a, -400.0 * a],
            [-400.0 * a, 200.0],
        ])

    return fun, grad, hess, [-1.2, 1.0], "rosenbrock", {}


def quadratic():
    A = np.array([[3.0, 1.0], [1.0, 2.0]])
    b = np.array([1.0, -2.0])

    def fun(x):
        return 0.5 * x @ A @ x - b @ x

    def grad(x):
        return A @ x - b

    def hess(x):
        return A.copy()

    return fun, grad, hess, [2.0, -1.0], "quadratic", {}


def quadratic_small_radius():
    """Same quadratic, small initial trust radius: exercises the dogleg path
    (Cauchy point, boundary intersection) over several iterations."""
    A = np.array([[3.0, 1.0], [1.0, 2.0]])
    b = np.array([1.0, -2.0])

    def fun(x):
        return 0.5 * x @ A @ x - b @ x

    def grad(x):
        return A @ x - b

    def hess(x):
        return A.copy()

    return (fun, grad, hess, [2.0, -1.0], "quadratic_small_radius",
            {"initial_trust_radius": 0.1, "gtol": 1e-8})


def quad3d():
    """3D positive-definite quadratic with a small trust radius."""
    A = np.array([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]])
    b = np.array([1.0, -2.0, 0.5])

    def fun(x):
        return 0.5 * x @ A @ x - b @ x

    def grad(x):
        return A @ x - b

    def hess(x):
        return A.copy()

    return (fun, grad, hess, [2.0, -1.0, 3.0], "quad3d",
            {"initial_trust_radius": 0.5})


def cosine_1d():
    def fun(x):
        return np.cos(x[0])

    def grad(x):
        return np.array([-np.sin(x[0])])

    def hess(x):
        return np.array([[-np.cos(x[0])]])

    return fun, grad, hess, [0.1], "cosine_1d", {}


def himmelblau():
    def fun(x):
        a, b = x
        return (a * a + b - 11.0) ** 2 + (a + b * b - 7.0) ** 2

    def grad(x):
        a, b = x
        return np.array([
            4.0 * a * (a * a + b - 11.0) + 2.0 * (a + b * b - 7.0),
            2.0 * (a * a + b - 11.0) + 4.0 * b * (a + b * b - 7.0),
        ])

    def hess(x):
        a, b = x
        return np.array([
            [12.0 * a * a + 4.0 * b - 42.0, 4.0 * a + 4.0 * b],
            [4.0 * a + 4.0 * b, 4.0 * a + 12.0 * b * b - 26.0],
        ])

    return fun, grad, hess, [0.0, 0.0], "himmelblau", {}


def problems():
    """Test problems for dogleg.

    Dogleg requires a positive-definite Hessian at every iteration (it uses
    Cholesky factorization for the Newton point). Problems with indefinite
    Hessians fail with SciPy status 3 (LinalgError); those runs are included
    to pin the failure path.
    """
    return [
        # Converging runs (PD Hessian throughout).
        rosenbrock(),
        quadratic(),
        quadratic_small_radius(),
        quad3d(),
        # Non-convex starts: indefinite Hessian, Cholesky fails (status 3).
        himmelblau(),
        cosine_1d(),
    ]


# ---------------------------------------------------------------------------
# Run SciPy dogleg and record results.
# ---------------------------------------------------------------------------


def run_case(fun, grad, hess, x0, ident, options):
    """Run SciPy dogleg, returning the OptimizeResult."""
    x0 = np.asarray(x0, dtype=float)
    kwargs = {
        "method": "dogleg",
        "jac": grad,
        "hess": hess,
        "options": options,
    }
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        res = so.minimize(fun, x0, **kwargs)
    return res


# The starts and tolerance of SciPy's scipy/optimize/tests/test_trustregion.py:
# easy_guess (2, 2), hard_guess (-1.2, 1), the optimum (1, 1), and tol=1e-8.
# (hard_guess without tol is the "rosenbrock" run of runs.csv.)
SCIPY_CASES = (
    ("rosenbrock_easy", [2.0, 2.0], None),
    ("rosenbrock_easy_tol", [2.0, 2.0], 1e-8),
    ("rosenbrock_hard_tol", [-1.2, 1.0], 1e-8),
    ("rosenbrock_optimum_tol", [1.0, 1.0], 1e-8),
)


def scipy_case_rows() -> list[dict[str, str]]:
    """Run dogleg as SciPy's test does: its defaults, and ``tol`` for gtol."""
    fun, grad, hess = rosenbrock()[:3]
    rows = []
    for name, x0, tol in SCIPY_CASES:
        res = so.minimize(fun, np.array(x0), jac=grad, hess=hess,
                          method="dogleg", tol=tol)
        rows.append({
            "id": name,
            "problem": "rosenbrock",
            "options": "default" if tol is None else f"gtol={tol}",
            "x0": vec(x0),
            "x": vec(res.x),
            "fun": fl(res.fun),
            "jac": vec(res.jac),
            "success": str(bool(res.success)).lower(),
            "status": str(int(res.status)),
            "nit": str(int(res.nit)),
            "nfev": str(int(res.nfev)),
            "njev": str(int(res.njev)),
            "nhev": str(int(res.nhev)),
        })
    return rows


def generate() -> dict[str, str]:
    """Run all problems and return {filename: content}."""
    default_options = {
        "gtol": 1e-4,
        "initial_trust_radius": 1.0,
        "max_trust_radius": 1000.0,
        "eta": 0.15,
    }

    date = datetime.date.today().isoformat()
    py_ver = platform.python_version()
    np_ver = np.__version__
    sp_ver = scipy.__version__
    header = (
        f"# generated by scripts/gen_dogleg_reference.py on {date}\n"
        f"# scipy {sp_ver} ({SCIPY_COMMIT[:7]}), numpy {np_ver}, python {py_ver}\n"
        f"# method=dogleg; default options gtol=1e-4 initial_trust_radius=1.0"
        f" max_trust_radius=1000.0 eta=0.15 maxiter=200*n;"
        f" per-run overrides noted in runs.csv\n"
    )

    runs_rows = []
    for fun, grad, hess, x0, name, overrides in problems():
        options = {**default_options, **overrides}
        res = run_case(fun, grad, hess, x0, name, options)
        opts_str = ";".join(f"{k}={v}" for k, v in sorted(overrides.items())) or "default"
        runs_rows.append({
            "id": name,
            "problem": name,
            "options": opts_str,
            "x0": vec(x0),
            "x": vec(res.x),
            "fun": fl(res.fun),
            "jac": vec(res.jac),
            "success": str(bool(res.success)).lower(),
            "status": str(int(res.status)),
            "nit": str(int(res.nit)),
            "nfev": str(int(res.nfev)),
            "njev": str(int(res.njev)),
            "nhev": str(int(res.nhev)),
        })

    runs_headers = [
        "id", "problem", "options", "x0", "x", "fun", "jac",
        "success", "status", "nit", "nfev", "njev", "nhev",
    ]
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=runs_headers, lineterminator="\n")
    writer.writeheader()
    writer.writerows(runs_rows)

    cases = io.StringIO(newline="")
    writer = csv.DictWriter(cases, fieldnames=runs_headers, lineterminator="\n")
    writer.writeheader()
    writer.writerows(scipy_case_rows())

    return {"runs.csv": header + buf.getvalue(),
            "scipy_cases.csv": header + cases.getvalue()}


EXACT_COLUMNS = ("id", "problem", "options", "x0", "success", "status", "nit",
                 "nfev", "njev", "nhev")
NUMERIC_COLUMNS = ("x", "fun", "jac")


def scaled_numeric_difference(old: str, new: str) -> float:
    """Largest component difference scaled by max(1, |old|, |new|)."""
    if old == new:
        return 0.0
    old_values, new_values = old.split(";"), new.split(";")
    if len(old_values) != len(new_values):
        return math.inf
    largest = 0.0
    for old_text, new_text in zip(old_values, new_values):
        a, b = float(old_text), float(new_text)
        if math.isnan(a) or math.isnan(b) or math.isinf(a) or math.isinf(b):
            if a == b or (math.isnan(a) and math.isnan(b)):
                continue
            return math.inf
        largest = max(largest, abs(a - b) / max(1.0, abs(a), abs(b)))
    return largest


def check_file(name: str, committed: str, regenerated: str) -> bool:
    """Compare one CSV, ignoring the `#` header lines (generation date,
    Python version): exact columns exactly, floats within SCIPY_REPRO_RTOL,
    because the Newton point goes through LAPACK, whose rounding depends on
    the platform."""
    def rows(text):
        return list(csv.DictReader(
            ln for ln in text.splitlines() if not ln.startswith("#")))
    old_rows, new_rows = rows(committed), rows(regenerated)
    if len(old_rows) != len(new_rows):
        print(f"FAIL {name}: {len(old_rows)} rows committed, "
              f"{len(new_rows)} regenerated")
        return False
    ok = True
    largest = 0.0
    for ro, rn in zip(old_rows, new_rows):
        if list(ro) != list(rn):
            print(f"FAIL {name}: header mismatch")
            return False
        for col in EXACT_COLUMNS:
            if ro[col] != rn[col]:
                print(f"FAIL {name}[{ro['id']}].{col}: {ro[col]!r} != "
                      f"{rn[col]!r}")
                ok = False
        for col in NUMERIC_COLUMNS:
            diff = scaled_numeric_difference(ro[col], rn[col])
            largest = max(largest, diff)
            if diff > SCIPY_REPRO_RTOL:
                print(f"FAIL {name}[{ro['id']}].{col}: scaled diff "
                      f"{diff:.3e} > {SCIPY_REPRO_RTOL:.0e}")
                ok = False
    print(f"{name}: {len(old_rows)} rows, largest scaled diff {largest:.3e} "
          f"(bound {SCIPY_REPRO_RTOL:.0e})")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="compare committed files against fresh output")
    args = parser.parse_args()

    files = generate()
    if args.check:
        ok = True
        for name, content in files.items():
            path = DATA / name
            if not path.exists():
                print(f"MISSING: {path}")
                ok = False
                continue
            if not check_file(name, path.read_text(), content):
                ok = False
        if ok:
            print("OK: all files match")
        return 0 if ok else 1

    DATA.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (DATA / name).write_text(content)
        print(f"wrote {DATA / name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
