# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["scipy==1.16.3", "numpy==2.3.5"]
# ///
"""Generate and check SciPy 1.16.3 trust-exact reference runs.

Run from the repository root:

    uv run scripts/gen_trust_exact_reference.py
    uv run scripts/gen_trust_exact_reference.py --check

The reference implementation is scipy/optimize/_trustregion.py::_minimize_trust_region
and scipy/optimize/_trustregion_exact.py::IterativeSubproblem at commit
b9105ccc2237f57acb1060202cd77f6dd264fb34.

trust-exact solves the trust-region subproblem by a nearly exact iterative
method (Conn, Gould & Toint, "Trust region methods", 2000, pp. 169-200;
More & Sorensen, 1983). It iteratively adjusts a damping factor lambda so
that H + lambda*I is positive definite and the solution of
(H + lambda*I) p = -g approximately satisfies ||p|| = Delta. Unlike dogleg,
it handles indefinite Hessians by increasing lambda.

Counter conventions (verified against SciPy 1.16.3):
- nfev = 1 + nit (initial + one trial point per outer iteration)
- njev = 1 + accepted steps (gradient only at accepted points)
- nhev = 1 + nit (IterativeSubproblem.__init__ eagerly accesses self.hess
  for Gershgorin bounds and norms, so the Hessian is evaluated at every
  trial point, not just accepted ones)

Outputs (committed; regenerating them is a separate commit), all in
crates/tsci-optimize/tests/data/trust_exact/:

* runs.csv -- one row per problem run: SciPy status, final x/fun/jac,
              nit, nfev, njev, nhev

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
DATA = ROOT / "crates" / "tsci-optimize" / "tests" / "data" / "trust_exact"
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


# ---------------------------------------------------------------------------
# Test problems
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


def himmelblau():
    """Indefinite Hessian at start — trust-exact handles it via damping."""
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


def hard_case():
    """Hard case: gradient orthogonal to the minimum eigenvector.

    At x=[0,0]: H = diag([-1, 1]), g = [0, 1].
    lambda_min = -1 with eigenvector [1, 0].
    g · [1, 0] = 0 — the gradient is orthogonal to the minimum
    eigenvector, which is the defining property of the hard case.
    The quartic term 0.25*x0^4 bounds the function below.
    """
    def fun(x):
        return -0.5 * x[0] ** 2 + 0.5 * x[1] ** 2 + x[1] + 0.25 * x[0] ** 4

    def grad(x):
        return np.array([-x[0] + x[0] ** 3, x[1] + 1.0])

    def hess(x):
        return np.array([[-1.0 + 3.0 * x[0] ** 2, 0.0], [0.0, 1.0]])

    return (fun, grad, hess, [0.0, 0.0], "hard_case",
            {"initial_trust_radius": 0.5})


def problems():
    return [
        rosenbrock(),
        quadratic(),
        quadratic_small_radius(),
        himmelblau(),
        hard_case(),
    ]


# ---------------------------------------------------------------------------
# Run SciPy trust-exact and record results.
# ---------------------------------------------------------------------------


def run_case(fun, grad, hess, x0, ident, options):
    x0 = np.asarray(x0, dtype=float)
    kwargs = {
        "method": "trust-exact",
        "jac": grad,
        "hess": hess,
        "options": options,
    }
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        res = so.minimize(fun, x0, **kwargs)
    return res


def generate() -> dict[str, str]:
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
        f"# generated by scripts/gen_trust_exact_reference.py on {date}\n"
        f"# scipy {sp_ver} ({SCIPY_COMMIT[:7]}), numpy {np_ver}, python {py_ver}\n"
        f"# method=trust-exact; default options gtol=1e-4 initial_trust_radius=1.0"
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

    return {"runs.csv": header + buf.getvalue()}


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
            committed = path.read_text()
            # Strip `#` comment lines (they embed the generation date and
            # Python version, which change between runs) before comparing.
            committed_data = [ln for ln in committed.splitlines()
                              if not ln.startswith("#")]
            content_data = [ln for ln in content.splitlines()
                            if not ln.startswith("#")]
            if committed_data != content_data:
                print(f"DIFFERS: {path}")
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
