# Reference data of `tsci_optimize::trust_region`

SciPy 1.16.3 runs of `scipy.optimize.minimize(fun, x0, jac=grad, hessp=hessp, method="trust-ncg")`
(`_minimize_trust_region` + `CGSteihaugSubproblem`, `scipy/optimize/_trustregion.py` and
`_trustregion_ncg.py`), recorded for the replay test (`../../trust_region_replay.rs`).
SciPy v1.16.3 is commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`.

| File | Contents |
|---|---|
| `runs.csv` | one row per run: problem, variant (`hessp` or `hess`), `x0`, final `x`, `fun`, `jac`, `success`, `status`, `nit`, `nfev`, `njev`, `nhev` |
| `cg_path.csv` | every Hessian-vector product request in order: the point `x`, the vector `d`, the curvature `dᵀHd`, and the product `Hd` |

10 runs: 5 problems (rosenbrock, quadratic, entropy, cosine_1d, himmelblau) × 2 variants
(`hessp` callable, `hess` callable). Generate with
`uv run scripts/gen_trust_region_ncg_reference.py` from the repository root.
Produced on macOS 15.6.1 arm64, Python 3.12.11, SciPy 1.16.3, NumPy 2.3.5.
The `#` header lines record the versions and the date.

## The protocol

- **The call.** `minimize(fun, x0, jac=grad, hessp=hessp, method="trust-ncg")` with SciPy's
  defaults: `gtol=1e-4`, `initial_trust_radius=1.0`, `max_trust_radius=1000.0`, `eta=0.15`,
  `maxiter=200*n`. The `hess` variant passes `hess=hess` instead of `hessp=hessp`.
- **What is recorded.** The generator wraps the user's `hessp` callable to log every
  Hessian-vector product request (point, vector, curvature, product) to `cg_path.csv`, and
  wraps the callback to record accepted iterates. `runs.csv` records SciPy's `OptimizeResult`
  fields directly.
- **Counters.** `nfev` = 1 + `nit` (initial evaluation + one trial point per outer iteration).
  `njev` = 1 + accepted steps (SciPy's `ScalarFunction` evaluates `fun` at every trial point
  but only evaluates `jac` when the subproblem's `jac` property is accessed, which happens
  only for accepted steps). `nhev` for the `hessp` path = actual `hessp` calls + 1 (see below).

## The `nhev` counting difference

SciPy reports `nhev = sf.nhev + nhessp[0]` where `sf.nhev` is the `ScalarFunction`'s
Hessian-evaluation counter and `nhessp[0]` counts calls to the wrapped `hessp` callable.

For the `hessp=` path, `sf.nhev` is **1**, not 0: `_prepare_scalar_function` initialises the
`ScalarFunction` with `hess=None`, which triggers one finite-difference Hessian evaluation
during setup. So SciPy's `nhev` is always exactly one more than the actual number of `hessp`
calls. Verified empirically: the generator's `logging_hessp` wrapper counts 81 calls for
rosenbrock while SciPy reports `nhev=82`; the same +1 offset holds for all 5 problems.

Our `TrustRegionState::hess_vec_requests()` counts actual `Step::HessVec` requests, which
equals the true number of Hessian-vector products computed. The replay test asserts
`scipy_nhev == our_nhev + 1` on every run.

For the `hess=` path SciPy uses yet another convention: `sf.nhev` counts full Hessian
evaluations (cached per distinct `x` by `ScalarFunction`), and `nhessp[0]` counts
`hessp(x,p) = sf.hess(x).dot(p)` calls. The two counters overlap because each `hessp` call
triggers `sf.hess(x)`. Our ask/tell protocol always requests `H·p` products, so our counter
maps to the `hessp=` convention regardless of how the caller computes the product.

## hessp and hess give the same path

SciPy's acceptance criterion: the `hessp` and `hess` variants produce identical `x`, `fun`,
`nit`, `nfev`, `njev`, and `status` on every problem. Only `nhev` differs (counting
convention). The replay test `trust_region_ncg_hessp_and_hess_paths_agree` verifies this
against the recorded data.

## Tolerances

`x` and `fun` are compared with a tolerance of `8 * f64::EPSILON * max(|value|, 1)` (a few
ulps). Rust and numpy sum in different orders (e.g. numpy's `x @ A @ x` evaluates
`(x @ A) @ x` while the Rust port expands the quadratic form), so last-bit differences are
expected. Counters (`nit`, `nfev`, `njev`) and termination status are compared exactly.
`nhev` is compared with the documented +1 offset.
