//! Closure drivers for the ask/tell Nelder–Mead state.

use super::config::NelderMeadConfig;
use super::state::{NelderMeadState, Report, StartError, Step};
use crate::Vector;

/// Minimizes a scalar objective with Nelder–Mead.
///
/// The closure is called only at points returned by the ask/tell state. The
/// returned report contains SciPy-compatible `status`, `success`, `nit` and
/// `nfev` values, exposed as `status`, `success`, `iterations` and
/// `evaluations`.
///
/// # Errors
///
/// Returns [`StartError`] when `x0`, the bounds, or a configured initial
/// simplex is invalid.
///
/// # Examples
///
/// ```
/// use tsci_optimize::nelder_mead::{minimize, NelderMeadConfig, Termination};
///
/// let report = minimize(
///     |_, x: &Vec<f64>| (x[0] - 3.0) * (x[0] - 3.0),
///     vec![0.0],
///     &NelderMeadConfig::default(),
///     &mut (),
/// )?;
/// assert_eq!(report.termination, Termination::Converged);
/// assert!((report.x[0] - 3.0).abs() < 1e-4);
/// # Ok::<(), tsci_optimize::nelder_mead::StartError>(())
/// ```
pub fn minimize<V, F>(
    mut objective: F,
    x0: V,
    config: &NelderMeadConfig,
    ctx: &mut V::Ctx,
) -> Result<Report<V>, StartError>
where
    V: Vector + AsRef<[f64]> + AsMut<[f64]>,
    F: FnMut(&mut V::Ctx, &V) -> f64,
{
    let mut state = NelderMeadState::new(config, ctx, x0)?;
    let termination = loop {
        match state.ask() {
            Step::Evaluate { x } => {
                let value = objective(ctx, x);
                state.tell(config, ctx, value);
            }
            Step::Converged(termination) => break termination,
        }
    };
    Ok(state.into_report(termination))
}

/// SciPy-compatible `fmin` spelling of [`minimize`].
///
/// The configuration uses `xatol`/`fatol` names; these correspond to SciPy
/// `fmin`'s `xtol`/`ftol`. It returns the same report type as `minimize`, so the
/// final simplex is also available even though SciPy's legacy `fmin` tuple does
/// not expose it.
///
/// # Errors
///
/// Returns [`StartError`] when `x0`, the bounds, or a configured initial
/// simplex is invalid, or [`StartError::UnsupportedFminOptions`] when the
/// configuration enables bounds or adaptive coefficients (which SciPy's
/// `fmin` wrapper does not expose).
///
/// # Examples
///
/// ```
/// use tsci_optimize::nelder_mead::{fmin, NelderMeadConfig};
///
/// let report = fmin(
///     |_, x: &Vec<f64>| x[0] * x[0],
///     vec![1.0],
///     &NelderMeadConfig::default(),
///     &mut (),
/// )?;
/// assert!(report.fun < 1e-8);
/// # Ok::<(), tsci_optimize::nelder_mead::StartError>(())
/// ```
pub fn fmin<V, F>(
    objective: F,
    x0: V,
    config: &NelderMeadConfig,
    ctx: &mut V::Ctx,
) -> Result<Report<V>, StartError>
where
    V: Vector + AsRef<[f64]> + AsMut<[f64]>,
    F: FnMut(&mut V::Ctx, &V) -> f64,
{
    if config.options().adaptive || config.options().bounds.is_some() {
        return Err(StartError::UnsupportedFminOptions);
    }
    minimize(objective, x0, config, ctx)
}
