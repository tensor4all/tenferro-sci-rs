# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["scipy==1.16.3", "numpy==2.3.5"]
# ///
"""Generate and check SciPy 1.16.3 Newton-CG reference runs.

Run from the repository root:

    uv run scripts/gen_minimize_newton_cg_reference.py
    uv run scripts/gen_minimize_newton_cg_reference.py --check

The reference implementation is scipy/optimize/_optimize.py::_minimize_newtoncg
and _line_search_wolfe12 at commit b9105ccc2237f57acb1060202cd77f6dd264fb34.

Newton-CG solves the Newton system H p = -g by an inner conjugate-gradient
loop that needs only Hessian-vector products. SciPy accepts either a callable
``hessp(x, p)`` (one product per CG inner iteration, counted in ``nhev``) or a
callable ``hess(x)`` returning the dense Hessian (computed once per outer
iteration, also counted in ``nhev``; the CG loop then forms ``A @ p``). This
script records both variants on every problem so the Rust replay can check
that the two paths agree on the iterate sequence.

The fixtures are SciPy's own Newton-CG test problems from
scipy/optimize/tests/test_optimize.py (the Berger et al. entropy objective
with analytic gradient, Hessian and Hessian-vector product), the classical
Rosenbrock function, a positive-definite quadratic with constant Hessian, and
a one-dimensional cosine problem from ``test_newton_cg``.

Outputs (committed; regenerating them is a separate commit), all in
crates/tsci-optimize/tests/data/newton_cg/:

* runs.csv    -- one row per (problem, hessian-variant) run: SciPy status,
                 final x/fun/jac, nit, nfev, njev, nhev
* iters.csv   -- one row per outer iteration: x_k, f_k, g_k, the CG direction
                 p_k, its curvature along the CG path, the accepted step
                 alpha_k, and the CG inner iteration count
* cg_path.csv -- one row per CG inner iteration: the residual norm, the
                 direction, the curvature d^T H d, and the step alpha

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
import scipy.optimize._optimize as oo

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "crates" / "tsci-optimize" / "tests" / "data" / "newton_cg"
SCIPY_COMMIT = "b9105ccc2237f57acb1060202cd77f6dd264fb34"
# Calibrated between macOS arm64 and the Linux x86_64 CI runner. Analytic runs keep every count;
# their values drift along the path: final runs.csv values by at most 5.0e-9, iters.csv by 2.1e-7,
# cg_path.csv by 1.5e-6 (rosenbrock_hessp H·p late in the run). fd runs' final x drift by at most
# 7.3e-7 (entropy_fd). Every bound keeps a margin of at least 13x. Never raise one to make a check
# pass; investigate the drift instead.
SCIPY_REPRO_RTOL = {"runs.csv": 1e-7, "iters.csv": 2e-5, "cg_path.csv": 2e-5}
SCIPY_FD_REPRO_RTOL = 1e-5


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
# Test problems. Each returns (fun, grad, hess, hessp, x0, name).
# ---------------------------------------------------------------------------


def rosenbrock():
    """Classical 2-D Rosenbrock from (-1.2, 1)."""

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
    """2-D positive-definite quadratic with constant Hessian."""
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
    """Berger et al. entropy objective from SciPy's test_optimize.py."""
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
        mu = F.T @ p  # (3,)
        # H = F^T diag(p) (F - mu) = sum_i p_i outer(F[i], F[i] - mu)
        #     = F^T diag(p) F - outer(mu, mu)
        return F.T @ np.diag(p) @ (F - mu[np.newaxis, :])

    def hessp(x, p):
        return hess(x) @ p

    return fun, grad, hess, hessp, [0.0, 0.0, 0.0], "entropy"


def cosine_1d():
    """1-D cosine from SciPy's test_ncg_zero_xtol: cos(x), minimum at pi."""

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
    """Himmelblau's function from (0, 0); non-convex, exercises CG curvature."""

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
# Observation hooks: record every outer iteration and CG inner iteration.
# ---------------------------------------------------------------------------


def run_case(fun, grad, hess, hessp, x0, ident, variant, options):
    """Run SciPy Newton-CG unchanged while observing iterations and CG path.

    variant is "hessp" (pass hessp=...) or "hess" (pass hess=...).
    """
    iters = []
    cg_path = []
    x0 = np.asarray(x0, dtype=float)

    # Hook _line_search_wolfe12 to observe each outer iteration's direction.
    original_search = oo._line_search_wolfe12
    current_iter = {"index": 0, "cg_count": 0}

    def observed_search(f, fprime, xk, pk, gfk, old_fval, old_old_fval, **kwargs):
        iters.append({
            "run": ident,
            "variant": variant,
            "index": current_iter["index"],
            "x": vec(xk),
            "f": fl(old_fval),
            "g": vec(gfk),
            "p": vec(pk),
            "cg_iters": current_iter["cg_count"],
            "alpha": "none",
            "fc": 0,
            "gc": 0,
        })
        try:
            answer = original_search(f, fprime, xk, pk, gfk, old_fval,
                                     old_old_fval, **kwargs)
            if answer is not None and answer[0] is not None:
                iters[-1]["alpha"] = fl(answer[0])
                iters[-1]["fc"] = int(answer[1])
                iters[-1]["gc"] = int(answer[2])
            return answer
        finally:
            current_iter["index"] += 1
            current_iter["cg_count"] = 0

    # Hook the hessp callable (or approx_fhess_p for the FD variant) to observe
    # CG inner iterations.
    original_hessp = hessp
    original_approx_fhess_p = oo.approx_fhess_p

    def observed_hessp(x, p, *args):
        hp = original_hessp(x, p, *args)
        curv = float(np.dot(p, hp))
        cg_path.append({
            "run": ident,
            "variant": variant,
            "outer": current_iter["index"],
            "inner": current_iter["cg_count"],
            "x": vec(x),
            "p": vec(p),
            "curv": fl(curv),
            "hp": vec(hp),
        })
        current_iter["cg_count"] += 1
        return hp

    def observed_approx_fhess_p(x0, p, fprime, epsilon, *args):
        hp = original_approx_fhess_p(x0, p, fprime, epsilon, *args)
        curv = float(np.dot(p, hp))
        cg_path.append({
            "run": ident,
            "variant": variant,
            "outer": current_iter["index"],
            "inner": current_iter["cg_count"],
            "x": vec(x0),
            "p": vec(p),
            "curv": fl(curv),
            "hp": vec(hp),
        })
        current_iter["cg_count"] += 1
        return hp

    oo._line_search_wolfe12 = observed_search

    kwargs = {"method": "Newton-CG", "jac": grad, "options": options}
    if variant == "hessp":
        kwargs["hessp"] = observed_hessp
    elif variant == "hess":
        kwargs["hess"] = hess
    elif variant == "fd":
        oo.approx_fhess_p = observed_approx_fhess_p
        # No hess or hessp: SciPy uses approx_fhess_p internally.
    else:
        raise ValueError(f"unknown variant {variant}")

    try:
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            res = so.minimize(fun, x0, **kwargs)
    finally:
        oo._line_search_wolfe12 = original_search
        oo.approx_fhess_p = original_approx_fhess_p

    return res, iters, cg_path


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
        f"# generated by scripts/gen_minimize_newton_cg_reference.py on "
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
    """Run Newton-CG as SciPy's test does: its defaults, and ``tol`` for xtol."""
    fun, grad, hess, hessp = rosenbrock()[:4]
    rows = []
    for name, x0, tol in SCIPY_CASES:
        for variant, kwargs in (("hessp", {"hessp": hessp}), ("hess", {"hess": hess})):
            res = so.minimize(fun, np.array(x0), jac=grad, method="Newton-CG",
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

    runs, all_iters, all_cg = [], [], []

    for fun, grad, hess, hessp, x0, name in problems():
        n = len(x0)
        variants = [("hessp", {}), ("hess", {})]
        # FD variant: no hess/hessp, SciPy uses approx_fhess_p internally.
        # Only for problems where FD is meaningful (all of them).
        variants.append(("fd", {}))
        # xtol=0 edge case from SciPy's test_ncg_zero_xtol (cosine only).
        if name == "cosine_1d":
            variants.append(("hessp", {"xtol": 0.0}))
            variants.append(("fd", {"xtol": 0.0}))

        for variant, extra_opts in variants:
            suffix = variant
            if extra_opts.get("xtol") == 0.0:
                suffix = f"{variant}_xtol0"
            ident = f"{name}_{suffix}"
            opts = {"xtol": 1e-5, "maxiter": n * 200, "c1": 1e-4, "c2": 0.9}
            opts.update(extra_opts)
            res, iters, cg = run_case(fun, grad, hess, hessp, x0, ident,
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
            all_iters.extend(iters)
            all_cg.extend(cg)

    header = ("# method=Newton-CG xtol=1e-5 c1=1e-4 c2=0.9 "
              "maxiter=200*n line_search=wolfe1_then_wolfe2\n")
    return {
        "scipy_cases.csv": render(
            scipy_case_rows(),
            ["id", "problem", "variant", "x0", "x", "fun", "jac",
             "success", "status", "nit", "nfev", "njev", "nhev"],
            "# method=Newton-CG SciPy defaults; tol=1e-8 where the id has _tol\n",
        ),
        "runs.csv": render(
            runs,
            ["id", "problem", "variant", "x0", "x", "fun", "jac",
             "success", "status", "nit", "nfev", "njev", "nhev"],
            header,
        ),
        "iters.csv": render(
            all_iters,
            ["run", "variant", "index", "x", "f", "g", "p", "cg_iters",
             "alpha", "fc", "gc"],
            header,
        ),
        "cg_path.csv": render(
            all_cg,
            ["run", "variant", "outer", "inner", "x", "p", "curv", "hp"],
            header,
        ),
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
            scale = max(1.0, abs(old_value), abs(new_value))
            largest = max(largest, abs(old_value - new_value) / scale)
    except ValueError:
        return old != new
    return largest


NUMERIC_COLUMNS = {
    "runs.csv": ("x0", "x", "fun", "jac"),
    "iters.csv": ("x", "f", "g", "p", "alpha"),
    "cg_path.csv": ("x", "p", "curv", "hp"),
}
EXACT_COLUMNS = {
    "runs.csv": ("id", "problem", "variant", "success", "status", "nit",
                 "nfev", "njev", "nhev"),
    "iters.csv": ("run", "variant", "index", "cg_iters", "fc", "gc"),
    "cg_path.csv": ("run", "variant", "outer", "inner"),
}


def _rows(text: str) -> list[dict[str, str]]:
    return list(csv.DictReader(ln for ln in text.splitlines()
                               if not ln.startswith("#")))


def _run_key(name: str, row: dict[str, str]) -> str:
    return row["id"] if "id" in row else row["run"]


def _is_fd(name: str, row: dict[str, str]) -> bool:
    return row["variant"] == "fd"


NUMERIC_COLUMNS["scipy_cases.csv"] = NUMERIC_COLUMNS["runs.csv"]
EXACT_COLUMNS["scipy_cases.csv"] = EXACT_COLUMNS["runs.csv"]
SCIPY_REPRO_RTOL["scipy_cases.csv"] = SCIPY_REPRO_RTOL["runs.csv"]


def check(committed: dict[str, str], regenerated: dict[str, str]) -> bool:
    """Compare the regenerated data with the committed data.

    Two reproducibility classes (README, "Cross-platform reproducibility"):

    * analytic runs (``hessp``, ``hess``): every row of every file, the exact
      columns exactly and the numeric columns within SCIPY_REPRO_RTOL[file];
    * finite-difference runs (``fd``): the run identity exactly and the final
      ``x``/``fun`` within SCIPY_FD_REPRO_RTOL. Their path (counts, status,
      ``iters.csv``/``cg_path.csv`` rows) is reported, not compared: the
      forward-difference Hessian product amplifies the platform's BLAS/libm
      rounding enough to change the line-search path.
    """
    ok = True
    for name in committed:
        old_rows, new_rows = _rows(committed[name]), _rows(regenerated[name])
        if (old_rows[:1] and new_rows[:1]
                and list(old_rows[0]) != list(new_rows[0])):
            print(f"FAIL {name}: header mismatch")
            ok = False
            continue
        old_an = [r for r in old_rows if not _is_fd(name, r)]
        new_an = [r for r in new_rows if not _is_fd(name, r)]
        if len(old_an) != len(new_an):
            print(f"FAIL {name}: {len(old_an)} analytic rows committed, "
                  f"{len(new_an)} regenerated")
            ok = False
            continue
        numeric = NUMERIC_COLUMNS.get(name, ())
        exact = EXACT_COLUMNS.get(name, ())
        bound = SCIPY_REPRO_RTOL[name]
        largest = 0.0
        for ro, rn in zip(old_an, new_an):
            where = f"{name}[{_run_key(name, ro)}]"
            for col in exact:
                if ro[col] != rn[col]:
                    print(f"FAIL {where}.{col}: {ro[col]!r} != {rn[col]!r}")
                    ok = False
            for col in numeric:
                diff = scaled_numeric_difference(ro[col], rn[col])
                largest = max(largest, diff)
                if diff > bound:
                    print(f"FAIL {where}.{col}: scaled diff {diff:.3e} "
                          f"> {bound:.0e}")
                    ok = False
        print(f"{name}: analytic rows {len(old_an)}, largest scaled diff "
              f"{largest:.3e} (bound {bound:.0e})")

        if name != "runs.csv":
            old_fd = sum(_is_fd(name, r) for r in old_rows)
            new_fd = sum(_is_fd(name, r) for r in new_rows)
            print(f"{name}: fd rows {old_fd} committed, {new_fd} regenerated "
                  f"(reported, not compared)")
            continue
        old_fd = {r["id"]: r for r in old_rows if _is_fd(name, r)}
        new_fd = {r["id"]: r for r in new_rows if _is_fd(name, r)}
        if old_fd.keys() != new_fd.keys():
            print(f"FAIL {name}: fd run ids differ: {sorted(old_fd)} vs "
                  f"{sorted(new_fd)}")
            ok = False
            continue
        for rid, ro in old_fd.items():
            rn = new_fd[rid]
            for col in ("problem", "variant", "x0"):
                if ro[col] != rn[col]:
                    print(f"FAIL {name}[{rid}].{col}: {ro[col]!r} != "
                          f"{rn[col]!r}")
                    ok = False
            for col in ("x", "fun"):
                diff = scaled_numeric_difference(ro[col], rn[col])
                if diff > SCIPY_FD_REPRO_RTOL:
                    print(f"FAIL {name}[{rid}].{col}: scaled diff {diff:.3e} "
                          f"> {SCIPY_FD_REPRO_RTOL:.3e}")
                    ok = False
            changed = [c for c in ("success", "status", "nit", "nfev", "njev",
                                   "nhev") if ro[c] != rn[c]]
            if changed:
                print(f"  fd run {rid}: path differs on this platform "
                      f"(reported): " + ", ".join(
                          f"{c} {ro[c]}->{rn[c]}" for c in changed))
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
