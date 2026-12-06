//! Closure-based drivers for the scalar-minimization state machines.

use super::bracket::{BracketConfig, BracketReport, BracketState, BracketStep, BracketTellError};
use super::config::{ConfigError, MinimizeScalarConfig, ScalarMethod};
use super::state::{MinimizeScalarState, ScalarReport, ScalarStep, ScalarTellError};

/// Errors raised by a scalar-minimization closure driver.
///
/// # Examples
///
/// ```
/// use tsci_optimize::minimize_scalar::{ConfigError, DriverError};
///
/// assert!(matches!(DriverError::Config(ConfigError::WrongInput), DriverError::Config(_)));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum DriverError {
    /// Invalid points, bounds, tolerances, or method selection.
    #[error(transparent)]
    Config(#[from] ConfigError),
    /// The bracket state was advanced without a pending objective request.
    #[error(transparent)]
    BracketTell(#[from] BracketTellError),
    /// The minimization state was advanced without a pending objective request.
    #[error(transparent)]
    ScalarTell(#[from] ScalarTellError),
}

/// Runs SciPy-style downhill bracket discovery with an objective closure.
///
/// The returned report contains the three bracket points, their function
/// values, the expansion count, and the number of objective calls.
///
/// # Errors
///
/// Returns [`DriverError::Config`] when the points or bracket options are invalid.
/// A failed bracket search is returned as a report with a non-success status.
///
/// # Examples
///
/// ```
/// use tsci_optimize::minimize_scalar::{bracket, BracketConfig, BracketTermination};
///
/// let report = bracket(|x| (x - 2.0).powi(2), &BracketConfig::new(0.0, 1.0)?)?;
/// assert_eq!(report.termination, BracketTermination::Bracketed);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn bracket<F>(mut objective: F, config: &BracketConfig) -> Result<BracketReport, DriverError>
where
    F: FnMut(f64) -> f64,
{
    let mut state = BracketState::new(config)?;
    loop {
        match state.ask() {
            BracketStep::Evaluate { x } => {
                state.tell(objective(x))?;
            }
            BracketStep::Done(report) => return Ok(report),
        }
    }
}

/// Runs the configured scalar minimizer with an objective closure.
///
/// This driver uses the method selected in `config`. Brent and golden accept
/// either a two-point downhill search or three supplied bracket points;
/// bounded minimization accepts finite bounds.
///
/// # Errors
///
/// Returns [`DriverError::Config`] for invalid input or options. A valid configuration
/// whose points fail to bracket a minimum completes with
/// [`super::ScalarTermination::InvalidBracket`].
///
/// # Examples
///
/// ```
/// use tsci_optimize::minimize_scalar::{minimize_scalar, MinimizeScalarConfig, ScalarInput, ScalarMethod};
///
/// let config = MinimizeScalarConfig::new(ScalarMethod::Brent, ScalarInput::Bracket(-1.0, 1.0));
/// let report = minimize_scalar(|x| (x - 0.25).powi(2), &config)?;
/// assert!((report.x - 0.25).abs() < 1e-7);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn minimize_scalar<F>(
    objective: F,
    config: &MinimizeScalarConfig,
) -> Result<ScalarReport, DriverError>
where
    F: FnMut(f64) -> f64,
{
    run(objective, config)
}

/// Runs Brent minimization, requiring a Brent configuration.
///
/// This named driver is convenient when the method is selected statically.
/// It returns the same report as [`minimize_scalar`].
///
/// # Errors
///
/// Returns [`DriverError::Config`] with [`ConfigError::WrongInput`] if `config` selects another method,
/// and propagates other configuration errors.
///
/// # Examples
///
/// ```
/// use tsci_optimize::minimize_scalar::{brent, MinimizeScalarConfig, ScalarInput, ScalarMethod};
///
/// let config = MinimizeScalarConfig::new(ScalarMethod::Brent, ScalarInput::Bracket3(-2.0, 0.0, 3.0));
/// let report = brent(|x| (x - 1.0).powi(2), &config)?;
/// assert!((report.x - 1.0).abs() < 1e-7);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn brent<F>(objective: F, config: &MinimizeScalarConfig) -> Result<ScalarReport, DriverError>
where
    F: FnMut(f64) -> f64,
{
    run_selected(objective, config, ScalarMethod::Brent)
}

/// Runs golden-section minimization, requiring a golden configuration.
///
/// # Errors
///
/// Returns [`DriverError::Config`] with [`ConfigError::WrongInput`] if `config` selects another method,
/// and propagates other configuration errors.
///
/// # Examples
///
/// ```
/// use tsci_optimize::minimize_scalar::{golden, MinimizeScalarConfig, ScalarInput, ScalarMethod};
///
/// let config = MinimizeScalarConfig::new(ScalarMethod::Golden, ScalarInput::Bracket3(-2.0, 0.0, 3.0));
/// let report = golden(|x| (x - 1.0).powi(2), &config)?;
/// assert!((report.x - 1.0).abs() < 1e-7);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn golden<F>(objective: F, config: &MinimizeScalarConfig) -> Result<ScalarReport, DriverError>
where
    F: FnMut(f64) -> f64,
{
    run_selected(objective, config, ScalarMethod::Golden)
}

/// Runs bounded Brent minimization, requiring finite bounds.
///
/// # Errors
///
/// Returns [`DriverError::Config`] with [`ConfigError::WrongInput`] if `config` selects another method,
/// and propagates other configuration errors.
///
/// # Examples
///
/// ```
/// use tsci_optimize::minimize_scalar::{bounded, MinimizeScalarConfig, ScalarInput, ScalarMethod};
///
/// let config = MinimizeScalarConfig::new(ScalarMethod::Bounded, ScalarInput::Bounds(0.0, 3.0));
/// let report = bounded(|x| (x - 1.0).powi(2), &config)?;
/// assert!((report.x - 1.0).abs() < 1e-5);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn bounded<F>(objective: F, config: &MinimizeScalarConfig) -> Result<ScalarReport, DriverError>
where
    F: FnMut(f64) -> f64,
{
    run_selected(objective, config, ScalarMethod::Bounded)
}

/// Runs bounded minimization using the same rich report as [`bounded`].
///
/// SciPy's `fminbound` defaults to returning only the minimizing point. This
/// Rust helper retains the objective value, status, iteration count, and
/// function-call count in [`ScalarReport`].
///
/// # Errors
///
/// Returns [`DriverError::Config`] with [`ConfigError::WrongInput`] if `config` selects another method,
/// and propagates other configuration errors.
///
/// # Examples
///
/// ```
/// use tsci_optimize::minimize_scalar::{fminbound, MinimizeScalarConfig, ScalarInput, ScalarMethod};
///
/// let config = MinimizeScalarConfig::new(ScalarMethod::Bounded, ScalarInput::Bounds(0.0, 3.0));
/// let report = fminbound(|x| (x - 1.0).powi(2), &config)?;
/// assert!((report.x - 1.0).abs() < 1e-5);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn fminbound<F>(
    objective: F,
    config: &MinimizeScalarConfig,
) -> Result<ScalarReport, DriverError>
where
    F: FnMut(f64) -> f64,
{
    bounded(objective, config)
}

fn run_selected<F>(
    objective: F,
    config: &MinimizeScalarConfig,
    method: ScalarMethod,
) -> Result<ScalarReport, DriverError>
where
    F: FnMut(f64) -> f64,
{
    if config.method() != method {
        return Err(ConfigError::WrongInput.into());
    }
    run(objective, config)
}

fn run<F>(mut objective: F, config: &MinimizeScalarConfig) -> Result<ScalarReport, DriverError>
where
    F: FnMut(f64) -> f64,
{
    let mut state = MinimizeScalarState::new(config)?;
    loop {
        match state.ask() {
            ScalarStep::Evaluate(request) => {
                state.tell(objective(request.x))?;
            }
            ScalarStep::Done(report) => return Ok(report),
        }
    }
}
