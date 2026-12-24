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
* scipy_cases.csv -- the same columns for the starts and tol of SciPy's
              test_trustregion.py
* subproblem_problems.csv -- the (H, g) pairs of
              test_trustregion_exact.py::test_for_random_entries (seed 1)
* subproblem_solves.csv -- IterativeSubproblem's answer for each radius and
              stop criterion of that test

Floats are written with repr(float(x)) (shortest round-trip), vectors
``;``-separated. No cell contains a comma or a quote.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import inspect
import io
import math
import platform
import re
import textwrap
import sys
from pathlib import Path

import numpy as np
import scipy
import scipy.optimize as so
from scipy.linalg import qr
from scipy.optimize import _trustregion_exact as te

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "crates" / "tsci-optimize" / "tests" / "data" / "trust_exact"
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
    """Run trust-exact as SciPy's test does: its defaults, and ``tol`` for gtol."""
    fun, grad, hess = rosenbrock()[:3]
    rows = []
    for name, x0, tol in SCIPY_CASES:
        res = so.minimize(fun, np.array(x0), jac=grad, hess=hess,
                          method="trust-exact", tol=tol)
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


# ---------------------------------------------------------------------------
# SciPy's test_trustregion_exact.py::test_for_random_entries.
# ---------------------------------------------------------------------------
# random_entry and the case lists below are copied from
# scipy/optimize/tests/test_trustregion_exact.py at SCIPY_COMMIT.
# Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers. BSD-3-Clause,
# see crates/tsci-optimize/LICENSE-BSD-3-Clause-scipy.


def random_entry(n, min_eig, max_eig, case):
    rand = np.random.uniform(-1, 1, (n, n))
    Q, _, _ = qr(rand, pivoting="True")
    eigvalues = np.random.uniform(min_eig, max_eig, n)
    eigvalues = np.sort(eigvalues)[::-1]
    Qaux = np.multiply(eigvalues, Q)
    A = np.dot(Qaux, Q.T)
    if case == "hard":
        g = np.zeros(n)
        g[:-1] = np.random.uniform(-1, 1, n - 1)
        g = np.dot(Q, g)
    elif case == "jac_equal_zero":
        g = np.zeros(n)
    else:
        g = np.random.uniform(-1, 1, n)
    return A, g


CASES = ("easy", "hard", "jac_equal_zero")
EIG_LIMITS = ((-20, -15), (-10, -5), (-10, 0), (-5, 5), (-10, 10), (0, 10),
              (5, 10), (15, 20))
RADII = (0.1, 0.3, 0.6, 0.8, 1, 1.2, 3.3, 5.5, 10)
STOP_CRITERIA = ((0.1, 2), (0.5, 1.1), (0.9, 1.01))


def random_problems() -> list[tuple[str, np.ndarray, np.ndarray]]:
    np.random.seed(1)
    out = []
    for case in CASES:
        for i, (min_eig, max_eig) in enumerate(EIG_LIMITS):
            H, g = random_entry(5, min_eig, max_eig, case)
            out.append((f"{case}_{i}", H, g))
    return out


def patched_solve(fix_factor: bool):
    """A copy of IterativeSubproblem.solve that counts how often it keeps the
    old factor U after a successful refactorization at lambda_new; with
    ``fix_factor`` the new factor is assigned to U, as tsci-optimize does."""
    source = textwrap.dedent(inspect.getsource(te.IterativeSubproblem.solve))
    stale = "c, info = self.cholesky(H,"
    flag = re.compile(r"^( *)already_factorized = True$", re.MULTILINE)
    if source.count(stale) != 1 or len(flag.findall(source)) != 1:
        raise RuntimeError("IterativeSubproblem.solve is not the expected source")
    source = flag.sub(r"\1already_factorized = True\n\1self.stale += 1", source)
    if fix_factor:
        source = source.replace(stale, "U, info = self.cholesky(H,")
    namespace = dict(vars(te))
    exec(source, namespace)
    return namespace["solve"]


def subproblem_solves(problems_) -> list[dict[str, str]]:
    counted, fixed = patched_solve(False), patched_solve(True)

    def make(H, g, k_easy, k_hard):
        sub = te.IterativeSubproblem(0, lambda x: 0, lambda x: g, lambda x: H,
                                     k_easy=k_easy, k_hard=k_hard)
        sub.stale = 0
        return sub

    rows = []
    for name, H, g in problems_:
        for radius in RADII:
            stops = [("none", "none", 1e-10, 1e-10)]
            stops += [(k_opt, k_trf, min(k_trf - 1, 1 - np.sqrt(k_opt)),
                       1 - k_opt) for k_opt, k_trf in STOP_CRITERIA]
            for k_opt, k_trf, k_easy, k_hard in stops:
                sub = make(H, g, k_easy, k_hard)
                p, hits = sub.solve(radius)
                probe = make(H, g, k_easy, k_hard)
                p_probe, _ = counted(probe, radius)
                if not np.array_equal(p, p_probe):
                    raise RuntimeError("the counting copy changed the result")
                p_fixed, hits_fixed = fixed(make(H, g, k_easy, k_hard), radius)
                rows.append({
                    "problem": name,
                    "radius": fl(radius),
                    "k_opt": "none" if k_opt == "none" else fl(k_opt),
                    "k_trf": "none" if k_trf == "none" else fl(k_trf),
                    "k_easy": fl(k_easy),
                    "k_hard": fl(k_hard),
                    "p": vec(p),
                    "hits_boundary": str(bool(hits)).lower(),
                    "stale_factor": str(probe.stale > 0).lower(),
                    "p_fixed": vec(p_fixed),
                    "hits_boundary_fixed": str(bool(hits_fixed)).lower(),
                })
    return rows


PROBLEM_HEADERS = ["id", "h", "g"]
SOLVE_HEADERS = ["problem", "radius", "k_opt", "k_trf", "k_easy", "k_hard", "p",
                 "hits_boundary", "stale_factor", "p_fixed",
                 "hits_boundary_fixed"]


def data_rows(text: str) -> list[dict[str, str]]:
    return list(csv.DictReader(
        ln for ln in text.splitlines() if not ln.startswith("#")))


def mirror_vector(row, H, g):
    """The eigenvector v in which a recorded step may be reflected, or None.

    In the hard case the smallest eigenvalue of H is negative and g is orthogonal
    to its eigenvector v, so a boundary step and its reflection in v are both
    minimizers, and rounding picks one: SciPy's choice depends on the BLAS
    kernel. Only for an accurate solve of a ``hard_*`` problem, with a simple
    negative smallest eigenvalue and |g.v| at rounding level."""
    if not (row["problem"].startswith("hard_") and row["k_opt"] == "none"):
        return None
    w, Q = np.linalg.eigh(H)
    v = Q[:, 0]
    simple = w[1] - w[0] > 1e-8 * max(1.0, abs(w[0]))
    if w[0] < 0 and simple and abs(g @ v) <= 1e-12:
        return v
    return None


def reflected(p: str, v) -> str:
    p = np.array(p.split(";"), float)
    return vec(p - 2.0 * (p @ v) * v)


def compare_step(old, new, column, H, g) -> tuple[float, bool]:
    """(scaled difference, whether the reflection was used) of one step column."""
    diff = scaled_numeric_difference(old[column], new[column])
    hits = "hits_boundary" if column == "p" else "hits_boundary_fixed"
    v = mirror_vector(old, H, g)
    if (diff > SCIPY_REPRO_RTOL and v is not None
            and old[hits] == "true" and new[hits] == "true"):
        mirrored = scaled_numeric_difference(reflected(old[column], v), new[column])
        if mirrored <= SCIPY_REPRO_RTOL:
            return mirrored, True
    return diff, False


def self_test_reflection(rows, inputs) -> bool:
    """Negative controls of compare_step, on the committed rows."""
    def row(problem):
        return next(r for r in rows if r["problem"] == problem
                    and r["radius"] == "3.3" and r["k_opt"] == "none")

    def accepted(problem, k, **changes):
        H, g = inputs[problem]
        old = {**row(problem), **changes}
        v = np.linalg.eigh(H)[1][:, k]
        new = {**old, "p": reflected(old["p"], v)}
        if scaled_numeric_difference(old["p"], new["p"]) <= SCIPY_REPRO_RTOL:
            raise RuntimeError("self-test: the reflection does not move the step")
        diff, _ = compare_step(old, new, "p", H, g)
        return diff <= SCIPY_REPRO_RTOL

    ok = (accepted("hard_3", 0)                         # the hard case
          and not accepted("hard_3", 1)                 # another eigenvector
          and not accepted("hard_3", 0, k_opt="0.9")    # not an accurate solve
          and not accepted("easy_3", 0)                 # an easy problem
          and mirror_vector({**row("easy_3"), "problem": "hard_3"},
                            *inputs["easy_3"]) is None)  # g.v is not zero
    if not ok:
        print("FAIL self-test of the reflection rule")
    return ok


def check_subproblems(committed: dict[str, str]) -> bool:
    """The random (H, g) depend on QR and matrix products, so they are compared
    within 1e-12; SciPy is then run again on the *committed* (H, g), so that a
    platform difference in the inputs does not reach the outputs."""
    old_problems = data_rows(committed["subproblem_problems.csv"])
    new_problems = random_problems()
    ok = [r["id"] for r in old_problems] == [n for n, _, _ in new_problems]
    if not ok:
        print("FAIL subproblem_problems.csv: ids differ")
        return False
    inputs, largest = [], 0.0
    for row, (name, H, g) in zip(old_problems, new_problems):
        for col, value in (("h", H), ("g", g)):
            largest = max(largest, scaled_numeric_difference(row[col], vec(value)))
        inputs.append((name, np.array(row["h"].split(";"), float).reshape(5, 5),
                       np.array(row["g"].split(";"), float)))
    print(f"subproblem_problems.csv: {len(inputs)} rows, largest scaled diff "
          f"{largest:.3e} (bound 1e-12)")
    ok = largest <= 1e-12

    old = data_rows(committed["subproblem_solves.csv"])
    new = subproblem_solves(inputs)
    if len(old) != len(new):
        print(f"FAIL subproblem_solves.csv: {len(old)} rows committed, "
              f"{len(new)} regenerated")
        return False
    by_name = {name: (H, g) for name, H, g in inputs}
    ok = self_test_reflection(old, by_name) and ok
    largest, mirrored_rows = 0.0, []
    for ro, rn in zip(old, new):
        where = f"subproblem_solves.csv[{ro['problem']}, {ro['radius']}, {ro['k_opt']}]"
        for col in SOLVE_HEADERS:
            if col in ("p", "p_fixed", "k_easy", "k_hard"):
                if col in ("p", "p_fixed"):
                    diff, mirrored = compare_step(ro, rn, col,
                                                  *by_name[ro["problem"]])
                    if mirrored:
                        mirrored_rows.append(f"{ro['problem']} r={ro['radius']} {col}")
                else:
                    diff = scaled_numeric_difference(ro[col], rn[col])
                largest = max(largest, diff)
                if diff > SCIPY_REPRO_RTOL:
                    print(f"FAIL {where}.{col}: scaled diff {diff:.3e}")
                    ok = False
            elif ro[col] != rn[col]:
                print(f"FAIL {where}.{col}: {ro[col]!r} != {rn[col]!r}")
                ok = False
    print(f"subproblem_solves.csv: {len(old)} rows, largest scaled diff "
          f"{largest:.3e} (bound {SCIPY_REPRO_RTOL:.0e})")
    print(f"subproblem_solves.csv: steps equal to the other hard-case minimizer: "
          f"{mirrored_rows or 'none'}")
    return ok


def render_subproblems() -> dict[str, str]:
    header = (
        f"# generated by scripts/gen_trust_exact_reference.py on "
        f"{datetime.date.today().isoformat()}\n"
        f"# scipy {scipy.__version__} ({SCIPY_COMMIT[:7]}), numpy {np.__version__}, "
        f"python {platform.python_version()}\n"
        f"# inputs of SciPy's test_for_random_entries (seed 1); h is row-major 5x5\n"
    )
    inputs = random_problems()
    out = {}
    for name, headers, rows in (
        ("subproblem_problems.csv", PROBLEM_HEADERS,
         [{"id": n, "h": vec(H), "g": vec(g)} for n, H, g in inputs]),
        ("subproblem_solves.csv", SOLVE_HEADERS, subproblem_solves(inputs)),
    ):
        buf = io.StringIO(newline="")
        writer = csv.DictWriter(buf, fieldnames=headers, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        out[name] = header + buf.getvalue()
    return out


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
    because the subproblem goes through LAPACK, whose rounding depends on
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
        names = ("subproblem_problems.csv", "subproblem_solves.csv")
        missing = [name for name in names if not (DATA / name).exists()]
        if missing:
            print(f"MISSING: {missing}")
            ok = False
        elif not check_subproblems(
                {name: (DATA / name).read_text() for name in names}):
            ok = False
        if ok:
            print("OK: all files match")
        return 0 if ok else 1

    files.update(render_subproblems())
    DATA.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (DATA / name).write_text(content)
        print(f"wrote {DATA / name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
