//! Unconstrained Newton-CG in ask/tell form: the port of SciPy's `minimize(method="Newton-CG")`.
//!
//! Semantics derived from reading SciPy `scipy/optimize/_optimize.py` (`_minimize_newtoncg`,
//! `_line_search_wolfe12`), v1.16.3 (commit b9105ccc2237f57acb1060202cd77f6dd264fb34); the Rust
//! is not a translation. SciPy is BSD-3-Clause (`LICENSE-BSD-3-Clause-scipy`).
//!
//! Newton-CG (truncated Newton) solves the Newton system `H p = -g` by an inner
//! conjugate-gradient loop that needs only Hessian-vector products, then takes a strong-Wolfe
//! line search step. The caller supplies the Hessian-vector product through the ask/tell
//! protocol: [`Step::HessVec`] is a request kind of its own, so the
//! caller can answer it by automatic differentiation, by finite differences of the gradient,
//! in closed form, or by multiplying a cached dense Hessian.
//!
//! # SciPy mapping
//!
//! | `scipy.optimize` | `tsci_optimize::newton_cg` | Agreement |
//! |---|---|---|
//! | `_minimize_newtoncg` (options `xtol`, `c1`, `c2`, `maxiter`; `hessp` callable) | [`NewtonCgState`], [`minimize`], [`NewtonCgConfig::scipy_default`] | Final `x`, `fun`, `jac` within `1e-8 * max(1, \|a\|, \|b\|)` per component; `nit`, `nfev`, `njev`, `nhev`, status equal on the recorded runs (`tests/data/newton_cg/`) |
//! | `_minimize_newtoncg` with `hess` callable (dense Hessian) | the same state; the caller forms `H(x) · p` from its dense Hessian in `tell_hessp` | The `x` trajectory, `nit`, `nfev`, `njev` match SciPy's `hess=` run; `nhev` counts CG inner iterations (the `hessp` convention), where SciPy's `hess=` path counts one dense Hessian evaluation per outer iteration |
//! | `_line_search_wolfe12` → `line_search_wolfe1` | [`crate::linesearch::MoreThuente`] | as the line search |
//! | `_line_search_wolfe12` → `line_search_wolfe2` (fallback) | [`crate::linesearch::zoom::Zoom`] | as the line search |
//! | `fmin_ncg` | [`fmin_ncg`] | SciPy's defaults: `xtol=1e-5`, `c1=1e-4`, `c2=0.9`, `maxiter=200*n` |
//!
//! # Deliberate differences from SciPy
//!
//! - `maxiter = 0` is refused ([`ConfigError::ZeroMaxIter`]); SciPy accepts it and runs one
//!   iteration.
//! - A negative `xtol`, a NaN or infinite `xtol`/`c1`/`c2`, and Wolfe parameters outside
//!   `0 < c1 < c2 < 1` are refused ([`ConfigError`]); SciPy accepts them silently.
//! - A non-finite `f`, gradient, or Hessian-vector product ends the run with
//!   [`Termination::NonFiniteValue`] at the last finite iterate; SciPy keeps iterating on
//!   NaN until `maxiter`.
//! - `nhev` counts Hessian-vector product requests (one per CG inner iteration), matching
//!   SciPy's `hessp=` path. SciPy's `hess=` path counts one dense Hessian evaluation per
//!   outer iteration instead; the iterate sequence is the same.
//!
//! # Example
//!
//! ```
//! use tsci_optimize::newton_cg::{minimize, NewtonCgConfig, Termination};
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
//!     &NewtonCgConfig::scipy_default(2), &mut ());
//! assert_eq!(rep.termination, Termination::Success);
//! assert!((rep.x[0] - 1.0).abs() < 1e-3 && (rep.x[1] - 1.0).abs() < 1e-3);
//! ```
//!
//! # References
//!
//! - J. Nocedal and S. J. Wright, *Numerical Optimization*, 2nd ed., Springer, 2006,
//!   §7.1 (Newton-CG / truncated Newton methods).

mod config;
mod driver;
mod state;

pub use config::{ConfigError, NewtonCgConfig};
pub use driver::{fmin_ncg, minimize, Report};
pub use state::{NewtonCgState, Step, Termination};
