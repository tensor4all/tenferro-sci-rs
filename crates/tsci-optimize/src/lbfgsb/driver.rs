//! Closure driver for bounded L-BFGS-B.

use super::config::LbfgsbConfig;
use super::state::{LbfgsbState, Step, Termination};
use crate::vector::Vector;

/// The result of a bounded L-BFGS-B run.
///
/// # Examples
///
/// ```
/// use tsci_optimize::lbfgsb::{Bounds, LbfgsbConfig, Termination};
///
/// let cfg = LbfgsbConfig::scipy_default(Bounds::new(vec![(Some(0.0), Some(1.0))])?);
/// let report = tsci_optimize::minimize(
///     |_: &mut (), x: &Vec<f64>, g: &mut Vec<f64>| {
///         g[0] = x[0] - 0.25;
///         0.5 * g[0] * g[0]
///     },
///     vec![2.0],
///     &cfg,
///     &mut (),
/// )?;
/// assert_eq!(report.termination, Termination::GradTol);
/// # Ok::<(), tsci_optimize::lbfgsb::BoundsError>(())
/// ```
#[derive(Clone, Debug)]
pub struct Report<V> {
    /// Final feasible point.
    pub x: V,
    /// Objective value at `x`.
    pub f: f64,
    /// Gradient at `x`.
    pub grad: V,
    /// Why the iteration stopped.
    pub termination: Termination,
    /// Accepted iterations.
    pub iterations: usize,
    /// Objective and gradient evaluations.
    pub evaluations: usize,
    /// Curvature pairs skipped by the positive-curvature guard.
    pub skipped_pairs: usize,
}

/// Minimizes `f` from `x0`, projecting the starting point into the box before its first evaluation.
///
/// The vector type must expose a host `f64` slice for bounds and compact Hessian operations. Matrix
/// products and small dense solves use `colmat`; vector operations use [`Vector`].
///
/// # Errors
///
/// Returns [`BoundsError`](super::BoundsError) when the bound count differs from `x0`'s dimension.
///
/// # Examples
///
/// ```
/// use tsci_optimize::lbfgsb::{Bounds, LbfgsbConfig, Termination};
///
/// let cfg = LbfgsbConfig::scipy_default(
///     Bounds::new(vec![(Some(0.0), Some(1.0))])?,
/// );
/// let report = tsci_optimize::lbfgsb::minimize(
///     |_: &mut (), x: &Vec<f64>, g: &mut Vec<f64>| {
///         g[0] = x[0] - 0.25;
///         0.5 * g[0] * g[0]
///     },
///     vec![2.0],
///     &cfg,
///     &mut (),
/// )?;
/// assert_eq!(report.termination, Termination::GradTol);
/// assert!((report.x[0] - 0.25).abs() < 1e-8);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn minimize<V, F>(
    mut f: F,
    x0: V,
    cfg: &LbfgsbConfig,
    ctx: &mut V::Ctx,
) -> Result<Report<V>, super::BoundsError>
where
    V: Vector + AsRef<[f64]> + AsMut<[f64]>,
    F: FnMut(&mut V::Ctx, &V, &mut V) -> f64,
{
    let mut gradient = x0.clone();
    let mut state = LbfgsbState::new(cfg, ctx, x0)?;
    let termination = loop {
        let value = match state.ask() {
            Step::Evaluate { x } => f(ctx, x, &mut gradient),
            Step::Converged(reason) => break reason,
        };
        state.tell(cfg, ctx, value, &gradient)?;
    };
    Ok(Report {
        x: state.x().clone(),
        f: state.f(),
        grad: state.grad().clone(),
        termination,
        iterations: state.iterations(),
        evaluations: state.evaluations(),
        skipped_pairs: state.skipped_pairs(),
    })
}
