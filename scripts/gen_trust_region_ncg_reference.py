# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["scipy==1.16.3", "numpy==2.3.5"]
# ///
"""Generate and check SciPy 1.16.3 trust-ncg reference runs.

Run from the repository root:

    uv run scripts/gen_trust_region_ncg_reference.py
    uv run scripts/gen_trust_region_ncg_reference.py --check

The reference implementation is scipy/optimize/_trustregion.py::_minimize_trust_region
and scipy/optimize/_trustregion_ncg.py::CGSteihaugSubproblem at commit
b9105ccc2237f57acb1060202cd77f6dd264fb34.

trust-ncg solves the trust-region subproblem with Steihaug's conjugate gradient
method (Nocedal & Wright, algorithm 7.2). Only Hessian-vector products are
needed; the Hessian does not need to be positive semidefinite.

Each problem is run with two Hessian variants:
- ``hessp``: callable Hessian-vector product. SciPy counts one ``nhev`` per
  Hessian-vector product request (CG inner iterations + model predictions).
- ``hess``: callable dense Hessian. SciPy counts one ``nhev`` per distinct
  point where the dense Hessian is evaluated.

The two variants produce the same iterate sequence (``x``, ``fun``, ``nit``,
``nfev``, ``njev`` are identical); only ``nhev`` differs because the counting
conventions differ. This is the acceptance criterion "hessp and hess give the
same path on the same problem" from #197.

Outputs (committed; regenerating them is a separate commit), all in
crates/tsci-optimize/tests/data/trust_region_ncg/:

* runs.csv    -- one row per (problem, variant) run: SciPy status, final
                 x/fun/jac, nit, nfev, njev, nhev
* cg_path.csv -- one row per Hessian-vector product request observed by
                 wrapping the user-supplied hessp callable: outer/inner
                 index, x, direction d, curvature d^T H d, product H d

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
DATA = ROOT / "crates" / "tsci-optimize" / "tests" / "data" / "trust_region_ncg"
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
# Test problems. Same as the Newton-CG reference data.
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

    def hessp(x, p):
        return hess(x) @ p

    return fun, grad, hess, hessp, [-1.2, 1.0], "rosenbrock"


def quadratic():
    A = np.array([[3.0, 1.0], [1.0, 2.0]])
    b = np.array([1.0, -2.0])

    def fun(x):
        return 0.5 * x @ A @ x - b @ x

    def grad(x):
        return A @ x - b

    def hess(x):
        return A.copy()

    def hessp(x, p):
        return A @ p

    return fun, grad, hess, hessp, [2.0, -1.0], "quadratic"


def entropy():
    F = np.array([[1, 1, 1],
                  [1, 1, 0],
                  [1, 0, 1],
                  [1, 0, 0],
                  [1, 0, 0]], dtype=float)
    K = np.array([1.0, 0.3, 0.5])

    def fun(x):
        log_pdot = F @ x
        log_z = np.log(sum(np.exp(log_pdot)))
        return log_z - K @ x

    def grad(x):
        log_pdot = F @ x
        log_z = np.log(sum(np.exp(log_pdot)))
        p = np.exp(log_pdot - log_z)
        return F.T @ p - K

    def hess(x):
        log_pdot = F @ x
        log_z = np.log(sum(np.exp(log_pdot)))
        p = np.exp(log_pdot - log_z)
        mu = F.T @ p
        return F.T @ np.diag(p) @ (F - mu[np.newaxis, :])

    def hessp(x, p):
        return hess(x) @ p

    return fun, grad, hess, hessp, [0.0, 0.0, 0.0], "entropy"


def cosine_1d():
    def fun(x):
        return np.cos(x[0])

    def grad(x):
        return np.array([-np.sin(x[0])])

    def hess(x):
        return np.array([[-np.cos(x[0])]])

    def hessp(x, p):
        return np.array([-np.cos(x[0]) * p[0]])

    return fun, grad, hess, hessp, [0.1], "cosine_1d"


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

    def hessp(x, p):
        return hess(x) @ p

    return fun, grad, hess, hessp, [0.0, 0.0], "himmelblau"


def problems():
    return [rosenbrock(), quadratic(), entropy(), cosine_1d(), himmelblau()]


# ---------------------------------------------------------------------------
# Run SciPy trust-ncg, logging hessp calls and accepted iterates.
# ---------------------------------------------------------------------------


def run_case(fun, grad, hess, hessp, x0, ident, variant, options):
    """Run SciPy trust-ncg, logging hessp calls and accepted iterates."""
    cg_path = []
    accepted_xs = []
    x0 = np.asarray(x0, dtype=float)
    call_count = {"n": 0}

    # Wrap hessp to log each Hessian-vector product request.
    def logging_hessp(x, p, *args):
        hp = hessp(x, p, *args)
        curv = float(np.dot(p, hp))
        cg_path.append({
            "run": ident,
            "variant": variant,
            "call": call_count["n"],
            "x": vec(x),
            "d": vec(p),
            "curv": fl(curv),
            "hd": vec(hp),
        })
        call_count["n"] += 1
        return hp

    def callback(xk):
        accepted_xs.append(np.copy(xk))

    kwargs = {
        "method": "trust-ncg",
        "jac": grad,
        "options": options,
        "callback": callback,
    }
    if variant == "hessp":
        kwargs["hessp"] = logging_hessp
    else:
        kwargs["hess"] = hess

    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        res = so.minimize(fun, x0, **kwargs)

    return res, cg_path, accepted_xs


def render(rows, headers, extra_header=""):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=headers, lineterminator="\n",
                            extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    version = (
        f"# scipy {scipy.__version__} ({SCIPY_COMMIT[:7]}), numpy {np.__version__}, "
        f"python {platform.python_version()}\n"
    )
    return (
        f"# generated by scripts/gen_trust_region_ncg_reference.py on "
        f"{datetime.date.today().isoformat()}\n"
        + version
        + extra_header
        + buf.getvalue()
    )


# The starts and tolerance of SciPy's scipy/optimize/tests/test_trustregion.py:
# easy_guess (2, 2), hard_guess (-1.2, 1), the optimum (1, 1), and tol=1e-8.
# (hard_guess without tol is the "rosenbrock" run of runs.csv.)
SCIPY_CASES = (
    ("rosenbrock_easy", [2.0, 2.0], None),
    ("rosenbrock_easy_tol", [2.0, 2.0], 1e-8),
    ("rosenbrock_hard_tol", [-1.2, 1.0], 1e-8),
    ("rosenbrock_optimum_tol", [1.0, 1.0], 1e-8),
)


def scipy_case_rows():
    """Run trust-ncg as SciPy's test does: its defaults, and ``tol`` for gtol."""
    fun, grad, hess, hessp = rosenbrock()[:4]
    rows = []
    for name, x0, tol in SCIPY_CASES:
        for variant, kwargs in (("hessp", {"hessp": hessp}), ("hess", {"hess": hess})):
            res = so.minimize(fun, np.array(x0), jac=grad, method="trust-ncg",
                              tol=tol, **kwargs)
            rows.append({
                "id": f"{name}_{variant}",
                "problem": "rosenbrock",
                "variant": variant,
                "x0": vec(x0),
                "x": vec(res.x),
                "fun": fl(res.fun),
                "jac": vec(res.jac),
                "success": str(bool(res.success)).lower(),
                "status": int(res.status),
                "nit": int(res.nit),
                "nfev": int(res.nfev),
                "njev": int(res.njev),
                "nhev": int(res.nhev),
            })
    return rows


def generate():
    if scipy.__version__ != "1.16.3" or np.__version__ != "2.3.5":
        raise RuntimeError(
            f"expected scipy 1.16.3 and numpy 2.3.5, got "
            f"{scipy.__version__} and {np.__version__}"
        )

    runs, all_cg = [], []

    for fun, grad, hess, hessp, x0, name in problems():
        n = len(x0)
        for variant in ("hessp", "hess"):
            ident = f"{name}_{variant}"
            opts = {
                "gtol": 1e-4,
                "initial_trust_radius": 1.0,
                "max_trust_radius": 1000.0,
                "eta": 0.15,
                "maxiter": n * 200,
            }
            res, cg, _accepted = run_case(fun, grad, hess, hessp, x0, ident,
                                          variant, opts)
            runs.append({
                "id": ident,
                "problem": name,
                "variant": variant,
                "x0": vec(x0),
                "x": vec(res.x),
                "fun": fl(res.fun),
                "jac": vec(res.jac),
                "success": str(bool(res.success)).lower(),
                "status": int(res.status),
                "nit": int(res.nit),
                "nfev": int(res.nfev),
                "njev": int(res.njev),
                "nhev": int(res.nhev),
            })
            all_cg.extend(cg)

    header = ("# method=trust-ncg gtol=1e-4 initial_trust_radius=1.0 "
              "max_trust_radius=1000.0 eta=0.15 maxiter=200*n\n")
    return {
        "runs.csv": render(
            runs,
            ["id", "problem", "variant", "x0", "x", "fun", "jac",
             "success", "status", "nit", "nfev", "njev", "nhev"],
            header,
        ),
        "scipy_cases.csv": render(
            scipy_case_rows(),
            ["id", "problem", "variant", "x0", "x", "fun", "jac",
             "success", "status", "nit", "nfev", "njev", "nhev"],
            "# method=trust-ncg SciPy defaults; tol=1e-8 where the id has _tol\n",
        ),
        "cg_path.csv": render(
            all_cg,
            ["run", "variant", "call", "x", "d", "curv", "hd"],
            header,
        ),
    }


def scaled_numeric_difference(old, new):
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
            scale = max(1.0, abs(old_value), abs(new_value))
            largest = max(largest, abs(old_value - new_value) / scale)
    except ValueError:
        return old != new
    return largest


NUMERIC_COLUMNS = {
    "runs.csv": ("x0", "x", "fun", "jac"),
    "cg_path.csv": ("x", "d", "curv", "hd"),
}
NUMERIC_COLUMNS["scipy_cases.csv"] = NUMERIC_COLUMNS["runs.csv"]
EXACT_COLUMNS = {
    "runs.csv": ("id", "problem", "variant", "success", "status", "nit",
                 "nfev", "njev", "nhev"),
    "cg_path.csv": ("run", "variant", "call"),
}
EXACT_COLUMNS["scipy_cases.csv"] = EXACT_COLUMNS["runs.csv"]


def check(committed: dict[str, str], regenerated: dict[str, str]) -> bool:
    ok = True
    for name in committed:
        old_lines = [ln for ln in committed[name].splitlines()
                     if not ln.startswith("#")]
        new_lines = [ln for ln in regenerated[name].splitlines()
                     if not ln.startswith("#")]
        if len(old_lines) != len(new_lines):
            print(f"FAIL {name}: {len(old_lines)} rows committed, "
                  f"{len(new_lines)} regenerated")
            ok = False
            continue
        reader_old = csv.DictReader(old_lines)
        reader_new = csv.DictReader(new_lines)
        if reader_old.fieldnames != reader_new.fieldnames:
            print(f"FAIL {name}: header mismatch")
            ok = False
            continue
        numeric = NUMERIC_COLUMNS.get(name, ())
        exact = EXACT_COLUMNS.get(name, ())
        for i, (ro, rn) in enumerate(zip(reader_old, reader_new)):
            for col in exact:
                if ro[col] != rn[col]:
                    print(f"FAIL {name}[{i}].{col}: {ro[col]!r} != {rn[col]!r}")
                    ok = False
            for col in numeric:
                diff = scaled_numeric_difference(ro[col], rn[col])
                if diff > SCIPY_REPRO_RTOL:
                    print(f"FAIL {name}[{i}].{col}: scaled diff {diff:.3e} "
                          f"> {SCIPY_REPRO_RTOL:.3e}")
                    ok = False
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true",
                        help="compare with committed CSVs, write nothing")
    args = parser.parse_args()

    DATA.mkdir(parents=True, exist_ok=True)
    regenerated = generate()

    if args.check:
        committed = {}
        for name in regenerated:
            path = DATA / name
            if not path.exists():
                print(f"FAIL: {path} does not exist")
                sys.exit(1)
            committed[name] = path.read_text()
        if check(committed, regenerated):
            print("OK: all reference data matches SciPy 1.16.3")
            sys.exit(0)
        sys.exit(1)

    for name, content in regenerated.items():
        (DATA / name).write_text(content)
        print(f"wrote {DATA / name}")


if __name__ == "__main__":
    main()
