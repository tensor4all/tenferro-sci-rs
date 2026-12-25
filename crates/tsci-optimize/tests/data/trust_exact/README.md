# Reference data of `tsci_optimize::trust_region::trust_exact`

SciPy 1.16.3 runs of `scipy.optimize.minimize(fun, x0, jac=grad, hess=hess, method="trust-exact")`
(`_minimize_trust_region` + `IterativeSubproblem`, `scipy/optimize/_trustregion.py` and
`_trustregion_exact.py`), recorded for the replay test (`../../trust_exact_replay.rs`), and SciPy's subproblem answers for
the unit tests of `src/trust_region/trust_exact/scipy_cases.rs`.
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

## SciPy's `test_trustregion.py` cases

`scipy_cases.csv` (same columns as `runs.csv`) records Rosenbrock from SciPy's `easy_guess`
`(2, 2)` with the default tolerance and with `tol=1e-8`, from `hard_guess` `(-1.2, 1)` with
`tol=1e-8`, and from the optimum `(1, 1)` with `tol=1e-8`. The calls pass `tol` as SciPy's tests
do. It was generated on Linux x86_64 (2026-12-24); the other files keep their earlier rows. The
runs with `tol=1e-8` also meet SciPy's `assert_allclose(x_opt, x)` (`rtol = 1e-7`).

At the optimum SciPy reports `nhev = 1` and the port `nhev = 0` (see the counter conventions).

## Counter conventions

- `nfev` = 1 + `nit` (initial evaluation + one trial point per outer iteration).
- `njev` = 1 + accepted steps (gradient only at accepted points).
- `nhev` = 1 + `nit` = `nfev`. SciPy's `IterativeSubproblem.__init__` eagerly
  accesses `self.hess` for Gershgorin bounds and norms, so the Hessian is
  evaluated at every trial point (when `m_proposed = subproblem(x_proposed, ...)`
  is created before the acceptance decision), not just accepted ones. This
  differs from dogleg where the Hessian is lazy and cached on rejected steps.
  A run that stops at `x0` (`nit` = 0) is the exception: the port requests no
  Hessian (`nhev` = 0), where SciPy reports 1 (`rosenbrock_optimum_tol`).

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
in `runs.csv` or `scipy_cases.csv` is known to depend on it; rows of `subproblem_solves.csv` do
(below).

SciPy's loop also has no guard against a damping factor that rounding keeps from changing; the port
does (`stalled_damping_factor_still_gives_a_step` in `trust_exact.rs`).

The port solves a finite Hessian with `‖H‖∞` above `2^960` as `H / 2^128` with `g / 2^128`; SciPy solves `H` as it is.
Where an absolute row sum overflows, SciPy's `hess_inf`, and with it the threshold below which the gradient counts as
zero, is infinite, so it takes no step (`docs/upstream-issues.md`). The rows of `runs.csv`, `scipy_cases.csv` and
`subproblem_solves.csv` are all below `2^960`.

`huge_hessian.csv` holds the optimal model values, divided by `2^600`, of eight subproblems above `2^960`, computed by
mpmath 1.3.0 (`uv run scripts/gen_trust_exact_huge_hessian_reference.py`, `--check`): three whose row sums overflow and
five whose row sums are finite. `h` is column-major and `H` is symmetric.

## Convention note

SciPy uses LAPACK `potrf` with `lower=False` (upper triangular `U`, `H = UᵀU`).
colmat produces lower triangular `L` (`H = LLᵀ`). The two are related by `L = Uᵀ`.
All helper functions in the Rust port are written against colmat's `L` convention.

## Tolerances

`x` and `fun` are compared within `8 * f64::EPSILON * max(|value|, 1)` (a few ulps).
Counters and termination status are compared exactly.

## SciPy's `test_trustregion_exact.py`

All its tests are ported to `src/trust_region/trust_exact/scipy_cases.rs` with SciPy's
tolerances. The random ones use the inputs SciPy draws with `np.random.seed(1)`:

| File | Contents |
|---|---|
| `subproblem_problems.csv` | 24 pairs `(H, g)`, `n = 5` (3 cases x 8 eigenvalue ranges); `h` is row-major |
| `subproblem_solves.csv` | for each pair and 9 radii: the accurate solve (`k_easy = k_hard = 1e-10`) and the 3 `(k_opt, k_trf)` solves, 864 rows: SciPy's `p` and `hits_boundary`; `stale_factor`, whether SciPy kept the old Cholesky factor during that solve; `p_fixed` and `hits_boundary_fixed`, SciPy with the new factor assigned |

The port is held to the SciPy test's own inequalities on every row. It is also compared with
SciPy's step, within `1.5e-6` per component (SciPy's default `assert_array_almost_equal`). Two
kinds of rows differ, and the test names them:

- **Old Cholesky factor** (6 rows: `hard_4`, radii 0.3, 0.6, 0.8, 1, 1.2, 3.3, `k_opt = 0.9`).
  `stale_factor` is true and the port matches `p_fixed`.
- **The other hard-case minimizer.** A hard-case row has two minimizers: `g` is orthogonal to
  the eigenvector `v` of the smallest eigenvalue, which is negative, so a boundary step and its
  reflection in `v` have the same length and model value. Rounding picks the sign. Seen here:
  `hard_3`, radius 3.3, the port against the committed SciPy step (`g·v = 9e-17`; mpmath at 40 and
  80 digits gives `-23.10088188061092` and `-23.10088188061093`, `p·v = -3.0780272` and
  `+3.0780272`). The test accepts the reflected step only for the accurate solve of a `hard_*`
  problem, with both steps on the boundary, a simple negative smallest eigenvalue,
  `|g·v| < 1e-12`, and the reflected step within the same `1.5e-6`. It prints the rows concerned
  (their number depends on the host), requires the two model values to agree within `8 eps`, and
  has negative controls.

## The BLAS kernel

SciPy's sign in the hard case follows the rounding of its BLAS kernel, so
`gen_trust_exact_reference.py` sets `OPENBLAS_CORETYPE=Haswell`, overriding the environment. With
`Nehalem` (`hard_3`, radius 3.3) and `Prescott` (`hard_3`, radius 5.5) SciPy returns the other
minimizer of the accurate solve. `--check` prints the kernel that SciPy's OpenBLAS loaded and fails
if it is not Haswell (a CPU without AVX2, or not x86_64). The data was generated and checked on one
host only.

`--check` compares the drawn `(H, g)` within `1e-12` and then runs SciPy on the committed
`(H, g)`, with `p` within `1e-8` and the flags exactly.
