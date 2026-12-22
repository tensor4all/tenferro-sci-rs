//! Trust-region optimization with the Steihaug CG subproblem solver
//! (SciPy's `minimize(method="trust-ncg")`) and the dogleg subproblem solver
//! (SciPy's `minimize(method="dogleg")`).
//!
//! Semantics derived from reading SciPy `scipy/optimize/_trustregion.py`
//! (`_minimize_trust_region`, `BaseQuadraticSubproblem`),
//! `scipy/optimize/_trustregion_ncg.py` (`CGSteihaugSubproblem`) and
//! `scipy/optimize/_trustregion_dogleg.py` (`DoglegSubproblem`), v1.16.3
//! (commit b9105ccc2237f57acb1060202cd77f6dd264fb34); the Rust is not a
//! translation. SciPy is BSD-3-Clause (`LICENSE-BSD-3-Clause-scipy`).
//!
//! The trust-region method maintains a radius Δ within which steps are
//! trusted. Each outer iteration solves the subproblem
//! `min m(p) = f + gᵀp + ½pᵀHp` subject to `‖p‖₂ ≤ Δ`, evaluates the
//! trial point, and updates Δ based on the ratio of actual to predicted
//! reduction. Two subproblem solvers are provided:
//!
//! - [`TrustRegionState`] (trust-ncg) uses Steihaug's conjugate gradient
//!   method (Nocedal & Wright, algorithm 7.2). Only Hessian-vector products
//!   are needed; indefinite Hessians are handled naturally: the CG solver
//!   terminates at the trust boundary on non-positive curvature.
//! - [`DoglegState`] (dogleg) follows the dogleg path from the Cauchy point
//!   toward the Newton point (Nocedal & Wright, page 73). Requires the dense
//!   Hessian at every iterate; the Newton point is computed by Cholesky
//!   factorization through `colmat`, so the Hessian must be positive definite.
//!
//! # SciPy mapping
//!
//! | `scipy.optimize` | `tsci_optimize::trust_region` | Agreement |
//! |---|---|---|
//! | `_minimize_trust_region` + `CGSteihaugSubproblem` (`method="trust-ncg"`, `hessp=` callable) | [`TrustRegionState`], [`minimize`], [`TrustRegionConfig::scipy_default`] | Final `x`, `fun` within `1e-8 * max(1, \|a\|, \|b\|)`; `nit`, `nfev`, `njev`, `nhev`, status equal on the recorded runs (`tests/data/trust_region_ncg/`) |
//! | `_minimize_trust_region` + `CGSteihaugSubproblem` (`method="trust-ncg"`, `hess=` callable) | the same state; the caller forms `H(x) · p` from its dense Hessian in `tell_hessp` | The `x` trajectory, `nit`, `nfev`, `njev` match SciPy's `hess=` run; `nhev` counts HessVec requests (the `hessp` convention), where SciPy's `hess=` path counts distinct dense Hessian evaluations |
//! | `_minimize_trust_region` + `DoglegSubproblem` (`method="dogleg"`, `hess=` callable) | [`DoglegState`], [`minimize_dogleg`], [`TrustRegionConfig::scipy_default`] | Final `x`, `fun`, `nit`, `nfev`, `njev`, `nhev` and status match SciPy 1.16.3 within a few ulps on 6 runs (4 converging, 2 non-convex starts reporting `LinalgError`); `tests/data/dogleg/` |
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
//! - [`DoglegState`] works on `Vec<f64>` directly (like [`crate::least_squares`]),
//!   not on the generic [`crate::Vector`] trait: the dense Cholesky
//!   factorization needs raw slice access that the BLAS-1 `Vector` trait
//!   deliberately does not expose.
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

mod config;
mod dense;
mod dogleg;
mod driver;
mod outer;
mod state;

pub use config::{ConfigError, TrustRegionConfig};
pub use dogleg::{minimize_dogleg, DoglegReport, DoglegState, DoglegStep};
pub use driver::{minimize, Report};
pub use state::{Step, Termination, TrustRegionState};
