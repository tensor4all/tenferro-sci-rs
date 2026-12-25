//! Trust-region optimization with three subproblem solvers:
//! Steihaug CG (SciPy's `minimize(method="trust-ncg")`), dogleg
//! (SciPy's `minimize(method="dogleg")`), and nearly exact
//! (SciPy's `minimize(method="trust-exact")`).
//!
//! Semantics derived from reading SciPy `scipy/optimize/_trustregion.py`
//! (`_minimize_trust_region`, `BaseQuadraticSubproblem`),
//! `scipy/optimize/_trustregion_ncg.py` (`CGSteihaugSubproblem`),
//! `scipy/optimize/_trustregion_dogleg.py` (`DoglegSubproblem`) and
//! `scipy/optimize/_trustregion_exact.py` (`IterativeSubproblem`), v1.16.3
//! (commit b9105ccc2237f57acb1060202cd77f6dd264fb34); the Rust is not a
//! translation. SciPy is BSD-3-Clause (`LICENSE-BSD-3-Clause-scipy`).
//!
//! The trust-region method maintains a radius Δ within which steps are
//! trusted. Each outer iteration solves the subproblem
//! `min m(p) = f + gᵀp + ½pᵀHp` subject to `‖p‖₂ ≤ Δ`, evaluates the
//! trial point, and updates Δ based on the ratio of actual to predicted
//! reduction. Three subproblem solvers are provided:
//!
//! - [`TrustRegionState`] (trust-ncg) uses Steihaug's conjugate gradient
//!   method (Nocedal & Wright, algorithm 7.2). Only Hessian-vector products
//!   are needed; indefinite Hessians are handled naturally: the CG solver
//!   terminates at the trust boundary on non-positive curvature.
//! - [`DoglegState`] (dogleg) follows the dogleg path from the Cauchy point
//!   toward the Newton point (Nocedal & Wright, page 73). Requires the dense
//!   Hessian at every iterate; the Newton point is computed by Cholesky
//!   factorization through `colmat`, so the Hessian must be positive definite.
//! - [`TrustExactState`] (trust-exact) iteratively adjusts a damping factor λ
//!   so that `H + λI` is positive definite and the solution approximately
//!   satisfies `‖p‖ = Δ` (Conn, Gould & Toint, 2000, pp. 169-200). Handles
//!   indefinite Hessians and the hard case via smallest-singular-value
//!   estimation. Requires the dense Hessian at every trial point.
//!
//! # SciPy mapping
//!
//! | `scipy.optimize` | `tsci_optimize::trust_region` | Agreement |
//! |---|---|---|
//! | `_minimize_trust_region` + `CGSteihaugSubproblem` (`method="trust-ncg"`, `hessp=` callable) | [`TrustRegionState`], [`minimize`], [`TrustRegionConfig::scipy_default`] | Final `x`, `fun` within `1e-8 * max(1, \|a\|, \|b\|)`; `nit`, `nfev`, `njev`, `nhev`, status equal on the recorded runs (`tests/data/trust_region_ncg/`) |
//! | `_minimize_trust_region` + `CGSteihaugSubproblem` (`method="trust-ncg"`, `hess=` callable) | the same state; the caller forms `H(x) · p` from its dense Hessian in `tell_hessp` | The `x` trajectory, `nit`, `nfev`, `njev` match SciPy's `hess=` run; `nhev` counts HessVec requests (the `hessp` convention), where SciPy's `hess=` path counts distinct dense Hessian evaluations |
//! | `_minimize_trust_region` + `DoglegSubproblem` (`method="dogleg"`, `hess=` callable) | [`DoglegState`], [`minimize_dogleg`], [`TrustRegionConfig::scipy_default`] | Final `x`, `fun`, `nit`, `nfev`, `njev`, `nhev` and status match SciPy 1.16.3 within a few ulps on 6 runs (4 converging, 2 non-convex starts reporting `LinalgError`); `tests/data/dogleg/` |
//! | `_minimize_trust_region` + `IterativeSubproblem` (`method="trust-exact"`, `hess=` callable) | [`TrustExactState`], [`minimize_trust_exact`], [`TrustRegionConfig::scipy_default`] | Final `x`, `fun`, `nit`, `nfev`, `njev`, `nhev` and status match SciPy 1.16.3 within a few ulps on 5 runs including indefinite-Hessian start and the hard case; `tests/data/trust_exact/` |
//!
//! # Deliberate differences from SciPy
//!
//! - Invalid configuration parameters (`gtol < 0`, non-positive trust radii,
//!   `initial_trust_radius >= max_trust_radius`, `eta` outside `[0, 0.25)`,
//!   `maxiter = 0`, non-finite values) are refused ([`ConfigError`]); SciPy
//!   raises `ValueError` for some and accepts others silently.
//! - A non-finite `f`, gradient, or Hessian-vector product ends the run with
//!   [`Termination::NonFiniteValue`]; SciPy may propagate NaN.
//! - `nhev` counts Hessian-vector product requests, matching SciPy's `hessp=`
//!   path. SciPy's `hess=` path counts distinct dense Hessian evaluations
//!   instead; the iterate sequence is the same.
//! - [`DoglegState`] and [`TrustExactState`] are host-only because their state
//!   is dense: their vector type must expose its entries
//!   (`AsRef<[f64]> + AsMut<[f64]>`), the bound [`crate::bfgs::BfgsState`] has.
//!   [`TrustRegionState`] takes any [`crate::Vector`].
//! - trust-exact: when SciPy's subproblem solver has factorized `H + λI` at an
//!   updated λ inside the boundary, it goes on with the factor of the previous
//!   λ (the new one is stored in an unused variable). [`TrustExactState`] uses
//!   the new factor. This changes the step on a few near-hard-case subproblems;
//!   both steps meet the same stopping test.
//! - trust-exact: SciPy's subproblem loop never ends when rounding keeps λ from
//!   changing (for example `H = [-1]`, `g = [1e-20]`, radius 1).
//!   [`TrustExactState`] moves λ on, takes the step at the collapsed bounds, or
//!   ends with [`Termination::LinalgError`] after a fixed number of updates.
//! - trust-exact: a damping factor that is not finite, as when `‖g‖/Δ`
//!   overflows for a tiny trust radius, ends the run with
//!   [`Termination::LinalgError`].
//! - trust-exact: a finite Hessian with `‖H‖∞` above 2⁹⁶⁰ is solved as `H / 2¹²⁸`
//!   with `g / 2¹²⁸`, which has the same minimizer. SciPy solves `H` as it is:
//!   where an absolute row sum overflows it treats every gradient as zero and
//!   takes no step, and somewhat below that, intermediates of its subproblem
//!   solver can overflow too. The model value `f + gᵀp + ½pᵀHp` is still formed
//!   in `f64`: where `pᵀHp` or the sum overflows, the run ends with
//!   [`Termination::NonFiniteValue`].
//! - trust-exact: a run that stops at `x0` before the first iteration requests
//!   no Hessian (`nhev = 0`); SciPy has already evaluated one (`nhev = 1`).
//!
//! # Example
//!
//! ```
//! use tsci_optimize::trust_region::{minimize, TrustRegionConfig, Termination};
//!
//! // Rosenbrock's function with analytic gradient and Hessian-vector product.
//! let rosen = |_: &mut (), x: &Vec<f64>, g: &mut Vec<f64>| {
//!     let (a, b) = (x[0], x[1]);
//!     g[0] = -2.0 * (1.0 - a) - 400.0 * a * (b - a * a);
//!     g[1] = 200.0 * (b - a * a);
//!     (1.0 - a).powi(2) + 100.0 * (b - a * a).powi(2)
//! };
//! let rosen_hessp = |_: &mut (), x: &Vec<f64>, p: &Vec<f64>, hp: &mut Vec<f64>| {
//!     let (a, b) = (x[0], x[1]);
//!     let h00 = 2.0 - 400.0 * b + 1200.0 * a * a;
//!     let h01 = -400.0 * a;
//!     let h11 = 200.0;
//!     hp[0] = h00 * p[0] + h01 * p[1];
//!     hp[1] = h01 * p[0] + h11 * p[1];
//! };
//! let rep = minimize(rosen, rosen_hessp, vec![-1.2, 1.0],
//!     &TrustRegionConfig::scipy_default(2), &mut ());
//! assert_eq!(rep.termination, Termination::GradTol);
//! assert!((rep.x[0] - 1.0).abs() < 1e-3 && (rep.x[1] - 1.0).abs() < 1e-3);
//! ```
//!
//! # References
//!
//! - J. Nocedal and S. J. Wright, *Numerical Optimization*, 2nd ed.,
//!   Springer, 2006, §4.1 (trust-region methods), §7.1 (Steihaug's CG,
//!   algorithm 7.2) and page 73 (dogleg).
//! - A. R. Conn, N. I. Gould, and P. L. Toint, *Trust Region Methods*,
//!   SIAM, 2000, pp. 169-200 (nearly exact trust-region subproblem).
//! - J. J. Moré and D. C. Sorensen, "Computing a trust region step",
//!   SIAM J. Sci. Stat. Comput., vol. 4(3), pp. 553-572, 1983.

mod config;
mod dense;
mod dogleg;
mod driver;
mod outer;
mod state;
mod trust_exact;

pub use config::{ConfigError, TrustRegionConfig};
pub use dogleg::{minimize_dogleg, DoglegReport, DoglegState, DoglegStep};
pub use driver::{minimize, Report};
pub use state::{Step, Termination, TrustRegionState};
pub use trust_exact::{minimize_trust_exact, TrustExactReport, TrustExactState, TrustExactStep};
