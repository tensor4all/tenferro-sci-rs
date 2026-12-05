//! The convenience driver: a thin loop over ask and tell.
//!
//! Written for tensor4all/tenferro-sci-rs#40 after the L-BFGS driver ([`crate::lbfgs::minimize`]).

use super::config::BfgsConfig;
use super::state::{BfgsState, Step, Termination};
use crate::Vector;

/// The result of [`minimize`].
///
/// # Examples
///
/// ```
/// use tsci_optimize::bfgs::{minimize, BfgsConfig};
///
/// let cfg = BfgsConfig::scipy_default(1);
/// let rep = minimize(|_, x: &Vec<f64>, g: &mut Vec<f64>| { g[0] = x[0]; 0.5 * x[0] * x[0] }, vec![0.0], &cfg, &mut ());
/// assert_eq!((rep.iterations, rep.evaluations, rep.gradient_requests), (0, 1, 1));
/// ```
#[derive(Clone, Debug)]
pub struct Report<V> {
    /// The last accepted iterate.
    pub x: V,
    /// `f` at `x`.
    pub f: f64,
    /// The gradient at `x`. The exception: if the very first evaluation was rejected as non-finite, no gradient was stored and this
    /// is a clone of `x0` (the buffer the state was created with), not a gradient.
    pub grad: V,
    /// Why the run ended.
    pub termination: Termination,
    /// Accepted iterations (SciPy's `nit`).
    pub iterations: usize,
    /// Objective evaluations (SciPy's `nfev`).
    pub evaluations: usize,
    /// SciPy's `njev`: the gradient evaluations SciPy counts for the same run, which differ from [`evaluations`](Self::evaluations)
    /// where `wolfe2` asks for a value without its gradient, or where the cache of the last evaluated point applies; details at
    /// [`BfgsState::gradient_requests`]. The caller computes a gradient on every evaluation anyway, so this is a parity counter, not a
    /// cost.
    pub gradient_requests: usize,
}

/// Minimizes with BFGS: evaluates `f(ctx, x, &mut grad) -> value` wherever the state asks.
///
/// # Examples
///
/// ```
/// use tsci_optimize::bfgs::{minimize, BfgsConfig, Termination};
///
/// // f(x) = |x - c|^2 / 2
/// let c = [1.0, -2.0];
/// let f = |_: &mut (), x: &Vec<f64>, g: &mut Vec<f64>| {
///     let mut v = 0.0;
///     for i in 0..2 {
///         g[i] = x[i] - c[i];
///         v += 0.5 * g[i] * g[i];
///     }
///     v
/// };
/// let rep = minimize(f, vec![0.0, 0.0], &BfgsConfig::scipy_default(2), &mut ());
/// assert_eq!(rep.termination, Termination::GradTol);
/// assert!((rep.x[0] - 1.0).abs() < 1e-5 && (rep.x[1] + 2.0).abs() < 1e-5);
/// ```
pub fn minimize<V, F>(mut f: F, x0: V, cfg: &BfgsConfig, ctx: &mut V::Ctx) -> Report<V>
where
    V: Vector + AsRef<[f64]> + AsMut<[f64]>,
    F: FnMut(&mut V::Ctx, &V, &mut V) -> f64,
{
    let mut state = BfgsState::new(cfg, ctx, x0.clone());
    let mut grad = x0;
    let termination = loop {
        match state.ask() {
            Step::Evaluate { x } => {
                let value = f(ctx, x, &mut grad);
                state.tell(cfg, ctx, value, &grad);
            }
            Step::Converged(t) => break t,
        }
    };
    Report {
        x: state.x().clone(),
        f: state.f(),
        grad: state.grad().clone(),
        termination,
        iterations: state.iterations(),
        evaluations: state.evaluations(),
        gradient_requests: state.gradient_requests(),
    }
}
