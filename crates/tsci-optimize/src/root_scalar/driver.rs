//! Closure drivers for scalar root solvers.
//!
//! The driver follows SciPy v1.16.3 (commit
//! `b9105ccc2237f57acb1060202cd77f6dd264fb34`), chiefly
//! `scipy/optimize/_zeros_py.py` and `scipy/optimize/_root_scalar.py`. Each
//! driver evaluates only the callback requested by [`RootScalarState`].

use super::config::{ConfigError, RootMethod, RootScalarConfig};
use super::state::{
    EvaluationKind, EvaluationValue, RootReport, RootScalarState, RootStep, TellError,
};

/// Errors returned by a scalar root closure driver.
///
/// # Examples
///
/// ```
/// use tsci_optimize::root_scalar::{RootInput, RootMethod, RootScalarConfig, RootScalarError, bisect};
///
/// let cfg = RootScalarConfig::new(RootMethod::Brentq, RootInput::Bracket(0.0, 1.0));
/// assert!(matches!(bisect(|x| x - 0.5, &cfg), Err(RootScalarError::MethodMismatch { .. })));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum RootScalarError {
    /// Invalid method input or tolerance.
    #[error(transparent)]
    Configuration(#[from] ConfigError),
    /// The named closure driver does not match the configured method.
    #[error("driver method {expected:?} does not match configured method {actual:?}")]
    MethodMismatch {
        /// Method required by the named driver.
        expected: RootMethod,
        /// Method in the configuration.
        actual: RootMethod,
    },
    /// Newton's method was requested without a derivative callback.
    #[error("Newton's method requires a first-derivative callback")]
    MissingDerivative,
    /// Halley's method was requested without a second-derivative callback.
    #[error("Halley's method requires a second-derivative callback")]
    MissingSecondDerivative,
    /// An ask/tell transition could not accept an answer.
    #[error(transparent)]
    Tell(#[from] TellError),
}

/// Solves a bracketed problem with bisection.
///
/// # Errors
///
/// Returns [`RootScalarError::Configuration`] for invalid options or input,
/// and [`RootScalarError::MethodMismatch`] unless `config` selects `Bisect`.
/// A no-sign-change or non-finite function value is reported in the returned
/// [`RootReport::termination`].
///
/// # Examples
///
/// ```
/// use tsci_optimize::root_scalar::{bisect, RootInput, RootMethod, RootScalarConfig};
///
/// let config = RootScalarConfig::new(RootMethod::Bisect, RootInput::Bracket(0.0, 2.0));
/// let result = bisect(|x| x * x - 1.0, &config)?;
/// assert!((result.root - 1.0).abs() < 1e-10);
/// # Ok::<(), tsci_optimize::root_scalar::RootScalarError>(())
/// ```
pub fn bisect<F>(func: F, config: &RootScalarConfig) -> Result<RootReport, RootScalarError>
where
    F: FnMut(f64) -> f64,
{
    run_expected(func, config, RootMethod::Bisect, None, None)
}

/// Solves a bracketed problem with Brent's method using inverse quadratic interpolation.
///
/// # Errors
///
/// Returns [`RootScalarError::Configuration`] for invalid options or input,
/// and [`RootScalarError::MethodMismatch`] unless `config` selects `Brentq`.
/// No-sign-change and non-finite evaluations are reported in the returned
/// termination status.
///
/// # Examples
///
/// ```
/// use tsci_optimize::root_scalar::{brentq, RootInput, RootMethod, RootScalarConfig};
///
/// let config = RootScalarConfig::new(RootMethod::Brentq, RootInput::Bracket(0.0, 2.0));
/// let result = brentq(|x| x * x - 1.0, &config)?;
/// assert!((result.root - 1.0).abs() < 1e-10);
/// # Ok::<(), tsci_optimize::root_scalar::RootScalarError>(())
/// ```
pub fn brentq<F>(func: F, config: &RootScalarConfig) -> Result<RootReport, RootScalarError>
where
    F: FnMut(f64) -> f64,
{
    run_expected(func, config, RootMethod::Brentq, None, None)
}

/// Solves a bracketed problem with Brent's hyperbolic extrapolation method.
///
/// # Errors
///
/// Returns [`RootScalarError::Configuration`] for invalid options or input,
/// and [`RootScalarError::MethodMismatch`] unless `config` selects `Brenth`.
/// No-sign-change and non-finite evaluations are reported in the returned
/// termination status.
///
/// # Examples
///
/// ```
/// use tsci_optimize::root_scalar::{brenth, RootInput, RootMethod, RootScalarConfig};
///
/// let config = RootScalarConfig::new(RootMethod::Brenth, RootInput::Bracket(0.0, 2.0));
/// let result = brenth(|x| x * x - 1.0, &config)?;
/// assert!((result.root - 1.0).abs() < 1e-10);
/// # Ok::<(), tsci_optimize::root_scalar::RootScalarError>(())
/// ```
pub fn brenth<F>(func: F, config: &RootScalarConfig) -> Result<RootReport, RootScalarError>
where
    F: FnMut(f64) -> f64,
{
    run_expected(func, config, RootMethod::Brenth, None, None)
}

/// Solves a bracketed problem with Ridder's method.
///
/// # Errors
///
/// Returns [`RootScalarError::Configuration`] for invalid options or input,
/// and [`RootScalarError::MethodMismatch`] unless `config` selects `Ridder`.
/// No-sign-change and non-finite evaluations are reported in the returned
/// termination status.
///
/// # Examples
///
/// ```
/// use tsci_optimize::root_scalar::{ridder, RootInput, RootMethod, RootScalarConfig};
///
/// let config = RootScalarConfig::new(RootMethod::Ridder, RootInput::Bracket(0.0, 2.0));
/// let result = ridder(|x| x * x - 1.0, &config)?;
/// assert!((result.root - 1.0).abs() < 1e-10);
/// # Ok::<(), tsci_optimize::root_scalar::RootScalarError>(())
/// ```
pub fn ridder<F>(func: F, config: &RootScalarConfig) -> Result<RootReport, RootScalarError>
where
    F: FnMut(f64) -> f64,
{
    run_expected(func, config, RootMethod::Ridder, None, None)
}

/// Solves a bracketed problem with Alefeld–Potra–Shi Algorithm 748.
///
/// # Errors
///
/// Returns [`RootScalarError::Configuration`] for invalid options or input,
/// and [`RootScalarError::MethodMismatch`] unless `config` selects `Toms748`.
/// No-sign-change and non-finite evaluations are reported in the returned
/// termination status.
///
/// # Examples
///
/// ```
/// use tsci_optimize::root_scalar::{toms748, RootInput, RootMethod, RootScalarConfig};
///
/// let config = RootScalarConfig::new(RootMethod::Toms748, RootInput::Bracket(0.0, 2.0));
/// let result = toms748(|x| x * x - 1.0, &config)?;
/// assert!((result.root - 1.0).abs() < 1e-10);
/// # Ok::<(), tsci_optimize::root_scalar::RootScalarError>(())
/// ```
pub fn toms748<F>(func: F, config: &RootScalarConfig) -> Result<RootReport, RootScalarError>
where
    F: FnMut(f64) -> f64,
{
    run_expected(func, config, RootMethod::Toms748, None, None)
}

/// Runs scalar Newton, secant, or Halley iteration through a closure.
///
/// When `fprime` is absent, this standalone driver follows SciPy's
/// `optimize.newton` and uses the secant method. A supplied `fprime2` selects
/// Halley's update only when `fprime` is also present. The configured initial
/// points and tolerances are used; the state method is selected from the
/// callbacks.
///
/// # Errors
///
/// Returns [`RootScalarError::Configuration`] for invalid options or input.
/// Derivative-free runs require `Newton`, `Secant`, or `Halley` configuration
/// and use its optional second starting point. Convergence, zero derivative,
/// non-finite value, and iteration-limit outcomes are returned in the report.
///
/// # Examples
///
/// ```
/// use tsci_optimize::root_scalar::{newton, RootInput, RootMethod, RootScalarConfig};
///
/// let config = RootScalarConfig::new(RootMethod::Newton, RootInput::Initial { x0: 1.5, x1: None });
/// let mut derivative = |x: f64| 2.0 * x;
/// let result = newton(|x| x * x - 2.0, &config, Some(&mut derivative), None)?;
/// assert!((result.root - 2.0_f64.sqrt()).abs() < 1e-8);
/// # Ok::<(), tsci_optimize::root_scalar::RootScalarError>(())
/// ```
pub fn newton<F>(
    func: F,
    config: &RootScalarConfig,
    fprime: Option<&mut dyn FnMut(f64) -> f64>,
    fprime2: Option<&mut dyn FnMut(f64) -> f64>,
) -> Result<RootReport, RootScalarError>
where
    F: FnMut(f64) -> f64,
{
    let requested = config.method();
    if !matches!(
        requested,
        RootMethod::Newton | RootMethod::Secant | RootMethod::Halley
    ) {
        return Err(RootScalarError::MethodMismatch {
            expected: RootMethod::Newton,
            actual: requested,
        });
    }
    let method = if fprime.is_none() {
        RootMethod::Secant
    } else if fprime2.is_some() {
        RootMethod::Halley
    } else {
        RootMethod::Newton
    };
    let effective = config.with_method(method);
    run(func, &effective, fprime, fprime2, false)
}

/// Runs secant iteration through a closure.
///
/// # Errors
///
/// Returns [`RootScalarError::Configuration`] for invalid options or input,
/// and [`RootScalarError::MethodMismatch`] unless `config` selects `Secant`.
/// A zero denominator, non-finite evaluation, or iteration limit is recorded
/// in the returned report.
///
/// # Examples
///
/// ```
/// use tsci_optimize::root_scalar::{secant, RootInput, RootMethod, RootScalarConfig};
///
/// let config = RootScalarConfig::new(
///     RootMethod::Secant,
///     RootInput::Initial { x0: 1.0, x1: Some(2.0) },
/// );
/// let result = secant(|x| x * x - 2.0, &config)?;
/// assert!((result.root - 2.0_f64.sqrt()).abs() < 1e-8);
/// # Ok::<(), tsci_optimize::root_scalar::RootScalarError>(())
/// ```
pub fn secant<F>(func: F, config: &RootScalarConfig) -> Result<RootReport, RootScalarError>
where
    F: FnMut(f64) -> f64,
{
    run_expected(func, config, RootMethod::Secant, None, None)
}

/// Runs Halley's method through a closure.
///
/// # Errors
///
/// Returns [`RootScalarError::Configuration`] for invalid options or input,
/// and [`RootScalarError::MethodMismatch`] unless `config` selects `Halley`.
/// Function and derivative failures, and the iteration limit, are recorded in
/// the returned report.
///
/// # Examples
///
/// ```
/// use tsci_optimize::root_scalar::{halley, RootInput, RootMethod, RootScalarConfig};
///
/// let config = RootScalarConfig::new(RootMethod::Halley, RootInput::Initial { x0: 1.5, x1: None });
/// let mut derivative = |x: f64| 2.0 * x;
/// let mut second = |_| 2.0;
/// let result = halley(|x| x * x - 2.0, &config, &mut derivative, &mut second)?;
/// assert!((result.root - 2.0_f64.sqrt()).abs() < 1e-8);
/// # Ok::<(), tsci_optimize::root_scalar::RootScalarError>(())
/// ```
pub fn halley<F>(
    func: F,
    config: &RootScalarConfig,
    fprime: &mut dyn FnMut(f64) -> f64,
    fprime2: &mut dyn FnMut(f64) -> f64,
) -> Result<RootReport, RootScalarError>
where
    F: FnMut(f64) -> f64,
{
    if config.method() != RootMethod::Halley {
        return Err(RootScalarError::MethodMismatch {
            expected: RootMethod::Halley,
            actual: config.method(),
        });
    }
    run(func, config, Some(fprime), Some(fprime2), false)
}

/// Dispatches a scalar solve according to [`RootScalarConfig::method`].
///
/// For `Newton`, a missing derivative is approximated by a signed two-point
/// forward difference; for `Halley`, both derivative callbacks are required.
/// The ask/tell state remains the source of the requested iteration points.
/// The finite-difference callback evaluates the objective at the current point
/// again and at its perturbed point. `RootReport::function_calls` counts the
/// solver's function/derivative requests (as SciPy's `RootResults` does), not
/// those internal objective calls made by the derivative approximation.
///
/// # Errors
///
/// Returns [`RootScalarError::Configuration`] for invalid options or input,
/// and the appropriate missing-derivative error for incomplete Halley
/// callbacks. Algorithmic failures are represented in [`RootReport`].
///
/// # Examples
///
/// ```
/// use tsci_optimize::root_scalar::{root_scalar, RootInput, RootMethod, RootScalarConfig};
///
/// let config = RootScalarConfig::new(RootMethod::Brentq, RootInput::Bracket(0.0, 2.0));
/// let result = root_scalar(|x| x * x - 1.0, &config, None, None)?;
/// assert!((result.root - 1.0).abs() < 1e-10);
/// # Ok::<(), tsci_optimize::root_scalar::RootScalarError>(())
/// ```
pub fn root_scalar<F>(
    func: F,
    config: &RootScalarConfig,
    fprime: Option<&mut dyn FnMut(f64) -> f64>,
    fprime2: Option<&mut dyn FnMut(f64) -> f64>,
) -> Result<RootReport, RootScalarError>
where
    F: FnMut(f64) -> f64,
{
    match config.method() {
        RootMethod::Bisect
        | RootMethod::Brentq
        | RootMethod::Brenth
        | RootMethod::Ridder
        | RootMethod::Toms748 => run(func, config, None, None, false),
        RootMethod::Secant => run(func, config, None, None, false),
        RootMethod::Newton => {
            let approximate = fprime.is_none();
            run(func, config, fprime, None, approximate)
        }
        RootMethod::Halley => {
            if fprime.is_none() {
                return Err(RootScalarError::MissingDerivative);
            }
            if fprime2.is_none() {
                return Err(RootScalarError::MissingSecondDerivative);
            }
            run(func, config, fprime, fprime2, false)
        }
    }
}

fn run_expected<F>(
    func: F,
    config: &RootScalarConfig,
    expected: RootMethod,
    fprime: Option<&mut dyn FnMut(f64) -> f64>,
    fprime2: Option<&mut dyn FnMut(f64) -> f64>,
) -> Result<RootReport, RootScalarError>
where
    F: FnMut(f64) -> f64,
{
    if config.method() != expected {
        return Err(RootScalarError::MethodMismatch {
            expected,
            actual: config.method(),
        });
    }
    run(func, config, fprime, fprime2, false)
}

fn run<F>(
    mut func: F,
    config: &RootScalarConfig,
    mut fprime: Option<&mut dyn FnMut(f64) -> f64>,
    mut fprime2: Option<&mut dyn FnMut(f64) -> f64>,
    approximate_derivative: bool,
) -> Result<RootReport, RootScalarError>
where
    F: FnMut(f64) -> f64,
{
    let mut state = RootScalarState::new(config)?;
    loop {
        match state.ask() {
            RootStep::Evaluate(request) => {
                let value = match request.kind {
                    EvaluationKind::Function => func(request.x),
                    EvaluationKind::Derivative => match fprime.as_deref_mut() {
                        Some(derivative) => derivative(request.x),
                        None if approximate_derivative => {
                            // SciPy _numdiff uses a signed step, choosing + for
                            // x >= 0, and divides by the rounded displacement.
                            let direction = if request.x >= 0.0 { 1.0 } else { -1.0 };
                            let step = direction * f64::EPSILON.sqrt() * request.x.abs().max(1.0);
                            let trial_x = request.x + step;
                            let actual_step = trial_x - request.x;
                            let base = func(request.x);
                            (func(trial_x) - base) / actual_step
                        }
                        None => return Err(RootScalarError::MissingDerivative),
                    },
                    EvaluationKind::SecondDerivative => fprime2
                        .as_deref_mut()
                        .ok_or(RootScalarError::MissingSecondDerivative)?(
                        request.x
                    ),
                };
                state.tell(config, EvaluationValue::Scalar(value))?;
            }
            RootStep::Done(report) => return Ok(report),
        }
    }
}
