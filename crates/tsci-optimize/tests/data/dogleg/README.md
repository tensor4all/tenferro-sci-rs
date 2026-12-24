# Reference data of `tsci_optimize::trust_region::dogleg`

SciPy 1.16.3 runs of `scipy.optimize.minimize(fun, x0, jac=grad, hess=hess, method="dogleg")`
(`_minimize_trust_region` + `DoglegSubproblem`, `scipy/optimize/_trustregion.py` and
`_trustregion_dogleg.py`), recorded for the replay test (`../../dogleg_replay.rs`).
SciPy v1.16.3 is commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`.

| File | Contents |
|---|---|
| `runs.csv` | one row per run: problem, option overrides, `x0`, final `x`, `fun`, `jac`, `success`, `status`, `nit`, `nfev`, `njev`, `nhev` |

6 runs covering both the success and failure paths of dogleg. Generate with
`uv run scripts/gen_dogleg_reference.py` from the repository root.
Produced on macOS 15.6.1 arm64, Python 3.12.11, SciPy 1.16.3, NumPy 2.3.5.
The `#` header lines record the versions and the date.

## The protocol

- **The call.** `minimize(fun, x0, jac=grad, hess=hess, method="dogleg")` with SciPy's
  defaults: `gtol=1e-4`, `initial_trust_radius=1.0`, `max_trust_radius=1000.0`, `eta=0.15`,
  `maxiter=200*n`. Some runs override `gtol` or `initial_trust_radius` (recorded in the
  `options` column).
- **Dogleg requires the dense Hessian.** Unlike trust-ncg, there is no `hessp`-only path:
  `_minimize_dogleg` raises `ValueError` if `hess` is not callable. The Newton point is
  computed by Cholesky factorization (`scipy.linalg.cho_factor` + `cho_solve`), so the
  Hessian must be positive definite at every iterate.
- **What is recorded.** SciPy's `OptimizeResult` fields directly: final `x`, `fun`, `jac`,
  `success`, `status`, `nit`, `nfev`, `njev`, `nhev`.

## The runs

| id | Purpose | Expected outcome |
|---|---|---|
| `rosenbrock` | Rosenbrock from `(-1.2, 1.0)`, SciPy defaults | Converges (status 0, nit=23) |
| `quadratic` | PD quadratic `A=[[3,1],[1,2]]`, SciPy defaults | Converges (status 0, nit=2) |
| `quadratic_small_radius` | Same quadratic, `initial_trust_radius=0.1`, `gtol=1e-8` | Converges (status 0, nit=4); exercises the dogleg path (Cauchy point, boundary intersection) |
| `quad3d` | 3D PD quadratic, `initial_trust_radius=0.5` | Converges (status 0, nit=3) |
| `himmelblau` | Himmelblau from `(0,0)`; indefinite Hessian at start | `LinalgError` (status 3, nit=0); Cholesky fails |
| `cosine_1d` | `cos(x)` from `0.1`; negative Hessian at start | `LinalgError` (status 3, nit=0); Cholesky fails |

The last two runs pin the non-convex-start acceptance criterion from #197: dogleg cannot
handle indefinite Hessians (unlike trust-ncg, whose Steihaug CG solver terminates at the
trust boundary on negative curvature). The expected behavior is a clean `LinalgError`
termination, not a panic or NaN propagation.

## Counter conventions

- `nfev` = 1 + `nit` (initial evaluation + one trial point per outer iteration).
- `njev` = 1 + accepted steps. SciPy's `ScalarFunction` evaluates `fun` at every trial
  point (counted in `nfev`) but only evaluates `jac` when the subproblem's `jac` property
  is accessed, which happens only for accepted steps (the convergence check
  `m.jac_mag < gtol`).
- `nhev` = number of distinct iterates where the dense Hessian was evaluated. On a
  rejected step the iterate is unchanged; SciPy's `ScalarFunction.hess(x)` cache means the
  Hessian is not re-evaluated. The subproblem is re-solved with the cached Hessian and the
  updated (reduced) trust radius.

SciPy reports `nhev = sf.nhev + nhessp[0]`. For dogleg, `nhessp[0]` is zero: the
subproblem's `hessp` method checks `if self._hessp is not None` and falls through to
`np.dot(self.hess, p)` because `_wrap_function(None, args)` returns `None` for the wrapped
callable. So SciPy's `nhev` equals `sf.nhev`, the number of distinct dense Hessian
evaluations — matching our `hessian_requests()` counter exactly.

## SciPy's `test_trustregion.py` cases

`scipy_cases.csv` (same columns as `runs.csv`) records Rosenbrock from SciPy's `easy_guess`
`(2, 2)` with the default tolerance and with `tol=1e-8`, from `hard_guess` `(-1.2, 1)` with
`tol=1e-8`, and from the optimum `(1, 1)` with `tol=1e-8`. The calls pass `tol` as SciPy's tests
do. It was generated on Linux x86_64 (2026-12-24); the other files keep their earlier rows. The
runs with `tol=1e-8` also meet SciPy's `assert_allclose(x_opt, x)` (`rtol = 1e-7`).

At the optimum SciPy reports `nhev = 1` for a Hessian that no step uses; the port requests none
(`nhev = 0`). The replay also checks SciPy's `test_solver_concordance` claim that dogleg takes
fewer iterations than Newton-CG from both starts.

## Tolerances

`x` and `fun` are compared with a tolerance of `8 * f64::EPSILON * max(|value|, 1)` (a few
ulps). Rust/colmat and numpy/SciPy round differently in the Cholesky factorization and
matrix-vector products, so last-bit differences are expected. Counters (`nit`, `nfev`,
`njev`, `nhev`) and termination status are compared exactly.
