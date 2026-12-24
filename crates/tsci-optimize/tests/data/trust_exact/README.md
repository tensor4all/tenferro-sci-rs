# Reference data of `tsci_optimize::trust_region::trust_exact`

SciPy 1.16.3 runs of `scipy.optimize.minimize(fun, x0, jac=grad, hess=hess, method="trust-exact")`
(`_minimize_trust_region` + `IterativeSubproblem`, `scipy/optimize/_trustregion.py` and
`_trustregion_exact.py`), recorded for the replay test (`../../trust_exact_replay.rs`).
SciPy v1.16.3 is commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`.

| File | Contents |
|---|---|
| `runs.csv` | one row per run: problem, option overrides, `x0`, final `x`, `fun`, `jac`, `success`, `status`, `nit`, `nfev`, `njev`, `nhev` |

5 runs. Generate with `uv run scripts/gen_trust_exact_reference.py` from the repository root.
Produced on macOS 15.6.1 arm64, Python 3.12.11, SciPy 1.16.3, NumPy 2.3.5.

## The runs

| id | Purpose | Expected outcome |
|---|---|---|
| `rosenbrock` | Rosenbrock from `(-1.2, 1.0)`, SciPy defaults | Converges (status 0, nit=25) |
| `quadratic` | PD quadratic `A=[[3,1],[1,2]]`, SciPy defaults | Converges (status 0, nit=2) |
| `quadratic_small_radius` | Same quadratic, `initial_trust_radius=0.1`, `gtol=1e-8` | Converges (status 0, nit=4); exercises boundary path |
| `himmelblau` | Himmelblau from `(0,0)`; indefinite Hessian at start | Converges (status 0, nit=7); trust-exact handles indefinite Hessians via damping |
| `hard_case` | `f = -0.5x₀² + 0.5x₁² + x₁ + 0.25x₀⁴` from `(0,0)`; at start H=diag([-1,1]), g=[0,1] is orthogonal to the minimum eigenvector [1,0] | Converges (status 0, nit=5); exercises the hard case detection via smallest-singular-value estimation |

## Counter conventions

- `nfev` = 1 + `nit` (initial evaluation + one trial point per outer iteration).
- `njev` = 1 + accepted steps (gradient only at accepted points).
- `nhev` = 1 + `nit` = `nfev`. SciPy's `IterativeSubproblem.__init__` eagerly
  accesses `self.hess` for Gershgorin bounds and norms, so the Hessian is
  evaluated at every trial point (when `m_proposed = subproblem(x_proposed, ...)`
  is created before the acceptance decision), not just accepted ones. This
  differs from dogleg where the Hessian is lazy and cached on rejected steps.
  A run that stops at `x0` (`nit` = 0) is the exception: the port requests no
  Hessian (`nhev` = 0), where SciPy reports 1. No recorded run does this.

## Algorithm

The trust-exact subproblem solver (Conn, Gould & Toint, *Trust region methods*,
2000, pp. 169-200; More & Sorensen, 1983) iteratively adjusts a damping factor
λ so that `H + λI` is positive definite and the solution of `(H + λI) p = -g`
approximately satisfies `‖p‖ = Δ`. Key components:

- **Gershgorin bounds** for initial λ bounds
- **Cholesky factorization** of `H + λI` at each inner iteration (through colmat;
  the partial factorization on failure is used for the singular leading submatrix)
- **Smallest singular value estimation** (Cline, Moler, Stewart & Wilkinson, 1979)
  for hard case detection
- **Singular leading submatrix** computation when Cholesky fails
- **Uncertainty bounds** on λ with geometric-mean updates (UPDATE_COEFF = 0.01)

## Differences from SciPy's subproblem solver

SciPy 1.16.3 refactorizes at an updated damping factor with `c, info = self.cholesky(...)` and then
keeps using the old factor `U`. The port uses the new factor. On 5000 random subproblems (n = 1 to 6,
one-off comparison on macOS arm64, 2026-12-22) the steps agree within `2e-9` of the trust radius on
4967, and all 5000 agree within `6e-12` once that line of SciPy assigns `U`. None of the runs
recorded here depends on it.

SciPy's loop also has no guard against a damping factor that rounding keeps from changing; the port
does (`stalled_damping_factor_still_gives_a_step` in `trust_exact.rs`).

## Convention note

SciPy uses LAPACK `potrf` with `lower=False` (upper triangular `U`, `H = UᵀU`).
colmat produces lower triangular `L` (`H = LLᵀ`). The two are related by `L = Uᵀ`.
All helper functions in the Rust port are written against colmat's `L` convention.

## Tolerances

`x` and `fun` are compared within `8 * f64::EPSILON * max(|value|, 1)` (a few ulps).
Counters and termination status are compared exactly.
