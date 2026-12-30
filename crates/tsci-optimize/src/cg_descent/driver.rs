//! Closure driver for Hager–Zhang CG_DESCENT.

use super::{CgDescentConfig, CgDescentReport, CgDescentState, CgDescentStep};
use crate::Vector;

/// Minimizes an objective using a combined objective and analytic-gradient callback.
///
/// The callback is evaluated once at the starting point and once at each distinct line-search
/// trial. The report retains the last accepted iterate if a search or direction update fails.
///
/// # Examples
///
/// ```
/// use tsci_optimize::cg_descent::{CgDescentConfig, CgDescentTermination};
/// let f = |_: &mut (), x: &Vec<f64>, g: &mut Vec<f64>| {
///     g[0] = x[0] - 3.0;
///     0.5 * (x[0] - 3.0).powi(2)
/// };
/// let report = tsci_optimize::cg_descent::minimize(f, vec![0.0], &CgDescentConfig::default(), &mut ());
/// assert_eq!(report.termination, CgDescentTermination::GradientTolerance);
/// assert!((report.x[0] - 3.0).abs() <= 1e-8);
/// ```
pub fn minimize<V, F>(
    mut f: F,
    x0: V,
    cfg: &CgDescentConfig,
    ctx: &mut V::Ctx,
) -> CgDescentReport<V>
where
    V: Vector,
    F: FnMut(&mut V::Ctx, &V, &mut V) -> f64,
{
    let mut state = CgDescentState::new(cfg, ctx, x0.clone());
    let mut point = x0.clone();
    let mut grad = x0;
    loop {
        match state.ask() {
            CgDescentStep::Evaluate { x } => {
                point.clone_from(x);
                let value = f(ctx, &point, &mut grad);
                state.tell(cfg, ctx, value, &grad);
            }
            CgDescentStep::Converged(_) => return state.report(),
        }
    }
}
