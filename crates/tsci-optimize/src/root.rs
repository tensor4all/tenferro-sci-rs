//! Nonlinear equation solvers based on MINPACK's Powell hybrid method and LM method.
//!
//! [`fsolve`] and [`root`] with [`Method::Hybrid`] use MINPACK `hybrd` for
//! finite-difference Jacobians and `hybrj` for analytic Jacobians. The root
//! callback must return exactly `x0.len()` residuals. The analytic Jacobian
//! callback returns an `n × n` matrix in **column-major** order, matching
//! colmat's dense buffers. `root` with [`Method::LevenbergMarquardt`] delegates
//! to the shared [`crate::least_squares::leastsq`] driver, which also accepts
//! overdetermined systems.
//!
//! # SciPy mapping
//!
//! | `scipy.optimize` | `tsci_optimize::root` | Agreement |
//! |---|---|---|
//! | `fsolve` | [`fsolve`], [`fsolve_with_jacobian`] | Runs the same hybrid driver as `root(method="hybr")`, which is compared with SciPy on Rosenbrock cases; the committed `fsolve` cases are pressure-network runs, checked against MINPACK's stop rules and required to end at one of the exact roots; with `max_nfev: None`, `nfev` includes both wrapper startup calls and kernel evaluations |
//! | `root(method="hybr")` | [`root`], [`root_with_jacobian`] with [`Method::Hybrid`] | With `max_nfev: None`, `nfev` includes both wrapper startup calls and kernel evaluations; hybrid termination codes and analytic `njev` are compared with SciPy on committed Rosenbrock and max-evaluation cases; pressure-network runs are checked against MINPACK's stop rules and must end at one of the exact roots |
//! | `root(method="lm")` | [`root`], [`root_with_jacobian`] with [`Method::LevenbergMarquardt`] | Reuses the #83 MINPACK LM kernels; with `max_nfev: None`, `nfev` includes this crate's wrapper and leastsq validation calls; analytic `njev` is reported, and overdetermined residuals are supported |
//!
//! [`Report::nfev`] and [`Report::function_evaluations`] both count the actual
//! residual callbacks made by this crate. With the default `max_nfev: None`,
//! this includes both hybrid wrapper checks and the kernel's initial evaluation.
//! With an explicit cap, redundant wrapper startup callbacks are skipped and
//! the solver performs its own initial callback inside the limit. SciPy's `pressure_network`
//! analytic callback has a zero pressure block; it is kept
//! as published in `test_minpack.py` to check the hybrid method's rank-deficient
//! recovery and Broyden updates.
//!
//! Several hybrid stop tests can hold after the same trial step. As in MINPACK,
//! convergence (code 1) is tested first; otherwise the highest code wins
//! (5 over 4 over 3 over 2). A run that reaches `max_nfev` can therefore report
//! a slow-progress status. The callback limit holds either way.
//!
//! The Levenberg–Marquardt method follows MINPACK's order too: codes 1 to 3
//! first, then 8 over 7 over 6 over 5. A run that reaches `max_nfev` can
//! therefore report that a tolerance is too small. Codes 6 to 8 need `ftol`,
//! `xtol` or `gtol` below machine epsilon.
//!
//! When the Jacobian at `x0` is singular, rounding in its QR factors decides
//! the first step. The path, the root reached and `nfev` can then differ from
//! SciPy's, and change with a one-ulp change of `x0` in either library. When
//! the residual at a root does not round to exactly zero, the method can also
//! report [`Status::SlowIterationProgress`] there; check `fun` as well as
//! `success`.
//!
//! MINPACK's notice is in `LICENSE-NOTICE-minpack`, alongside SciPy's
//! `LICENSE-BSD-3-Clause-scipy` text.
//!
//! # Example
//!
//! ```
//! use tsci_optimize::root::{fsolve, Options};
//!
//! let residual = |x: &[f64]| vec![x[0] * x[0] - 4.0];
//! let solution = fsolve(residual, &[1.0], &Options::default())?;
//! assert!((solution.x[0] - 2.0).abs() < 1e-6);
//! # Ok::<(), tsci_optimize::root::Error>(())
//! ```

use crate::least_squares::{self, LeastSquaresStatus};
use crate::minpack::{self, HybridInfo, HybridOptions};

/// Selects the MINPACK algorithm used by [`root`].
///
/// # Examples
///
/// ```
/// use tsci_optimize::root::{root, Method, Options};
///
/// let method = Method::LevenbergMarquardt;
/// let result = root(
///     |x: &[f64]| vec![x[0] - 2.0, 2.0 * (x[0] - 2.0)],
///     &[0.0],
///     method,
///     &Options::default(),
/// )?;
/// assert_eq!(result.method, method);
/// assert!(result.success);
/// # Ok::<(), tsci_optimize::root::Error>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    /// Powell's dogleg hybrid method (`hybrd` or `hybrj`), for square systems.
    Hybrid,
    /// Levenberg–Marquardt (`leastsq`), for square or overdetermined systems.
    LevenbergMarquardt,
}

/// Options for [`fsolve`] and [`root`].
///
/// Defaults follow SciPy 1.16.3: `xtol=1.49012e-8`, `factor=100`, MINPACK
/// machine precision for finite differences, and a method-dependent evaluation
/// limit. `ftol` and `gtol` are used by [`Method::LevenbergMarquardt`].
///
/// # Examples
///
/// ```
/// use tsci_optimize::root::{fsolve, Options};
///
/// let options = Options { max_nfev: Some(20), ..Options::default() };
/// let result = fsolve(|x: &[f64]| vec![x[0] - 3.0], &[0.0], &options)?;
/// assert!(result.success);
/// assert!((result.x[0] - 3.0).abs() < 1e-6);
/// assert!(result.nfev <= 20);
/// # Ok::<(), tsci_optimize::root::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct Options {
    /// Relative iterate tolerance for hybrid; relative cost tolerance for LM.
    pub xtol: f64,
    /// Relative reduction tolerance for `root(method="lm")`.
    pub ftol: f64,
    /// Orthogonality tolerance for `root(method="lm")`.
    pub gtol: f64,
    /// Maximum residual-callback count when set, covering any wrapper startup, finite-difference
    /// probes, and solver evaluations. Redundant wrapper startup callbacks are skipped when the
    /// limit is explicit. `None` uses SciPy's method/Jacobian-dependent default and startup sequence.
    pub max_nfev: Option<usize>,
    /// Estimated relative residual error used to size finite-difference steps.
    pub epsfcn: f64,
    /// Initial trust-region factor.
    pub factor: f64,
    /// Positive MINPACK variable scales. `None` selects Jacobian-based scaling.
    pub diag: Option<Vec<f64>>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            xtol: 1.49012e-8,
            ftol: 1.49012e-8,
            gtol: 0.0,
            max_nfev: None,
            epsfcn: 0.0,
            factor: 100.0,
            diag: None,
        }
    }
}

/// MINPACK termination condition and SciPy status code.
///
/// # Examples
///
/// ```
/// use tsci_optimize::root::{fsolve, Options, Status};
///
/// let result = fsolve(|x: &[f64]| vec![x[0] - 2.0], &[0.0], &Options::default())?;
/// assert_eq!(result.status, Status::Converged);
/// # Ok::<(), tsci_optimize::root::Error>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// The hybrid iterates converged (`hybr` code 1).
    Converged,
    /// The maximum number of residual evaluations was reached (`hybr` code 2).
    /// Codes 3 to 5 take precedence when they hold at the same evaluation.
    MaxEvaluations,
    /// `xtol` is too small for further progress (`hybr` code 3).
    XtolTooSmall,
    /// Five Jacobian refreshes failed the progress test (`hybr` code 4).
    SlowJacobianProgress,
    /// Ten iterations failed the progress test (`hybr` code 5).
    SlowIterationProgress,
    /// LM actual and predicted reductions met `ftol` (`leastsq` code 1).
    Ftol,
    /// LM scaled step met `xtol` (`leastsq` code 2).
    Xtol,
    /// LM met both `ftol` and `xtol` (`leastsq` code 3).
    FtolAndXtol,
    /// LM residual is sufficiently orthogonal to the Jacobian (`leastsq` code 4).
    Gtol,
    /// LM function-evaluation limit was reached (`leastsq` code 5).
    LmMaxEvaluations,
    /// LM requested `ftol` is below floating-point resolution (`leastsq` code 6).
    FtolTooSmall,
    /// LM requested `xtol` is below floating-point resolution (`leastsq` code 7).
    LmXtolTooSmall,
    /// LM requested `gtol` is below floating-point resolution (`leastsq` code 8).
    GtolTooSmall,
}

impl Status {
    /// Returns the SciPy status code for the selected method.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::root::{fsolve, Options};
    ///
    /// let result = fsolve(|x: &[f64]| vec![x[0] - 2.0], &[0.0], &Options::default())?;
    /// assert_eq!(result.status.code(), 1);
    /// # Ok::<(), tsci_optimize::root::Error>(())
    /// ```
    pub fn code(self) -> i32 {
        match self {
            Self::Converged => 1,
            Self::MaxEvaluations => 2,
            Self::XtolTooSmall => 3,
            Self::SlowJacobianProgress => 4,
            Self::SlowIterationProgress => 5,
            Self::Ftol => 1,
            Self::Xtol => 2,
            Self::FtolAndXtol => 3,
            Self::Gtol => 4,
            Self::LmMaxEvaluations => 5,
            Self::FtolTooSmall => 6,
            Self::LmXtolTooSmall => 7,
            Self::GtolTooSmall => 8,
        }
    }

    /// Whether SciPy considers the selected method's termination successful.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::root::{fsolve, Options};
    ///
    /// let result = fsolve(|x: &[f64]| vec![x[0] - 2.0], &[0.0], &Options::default())?;
    /// assert!(result.status.is_success());
    /// # Ok::<(), tsci_optimize::root::Error>(())
    /// ```
    pub fn is_success(self) -> bool {
        matches!(
            self,
            Self::Converged | Self::Ftol | Self::Xtol | Self::FtolAndXtol | Self::Gtol
        )
    }
}

/// Result of an `fsolve` or `root` run.
///
/// # Examples
///
/// ```
/// use tsci_optimize::root::{fsolve, Method, Options};
///
/// let result = fsolve(|x: &[f64]| vec![x[0] - 2.0], &[0.0], &Options::default())?;
/// assert_eq!(result.method, Method::Hybrid);
/// assert!(result.fun[0].abs() < 1e-6);
/// assert!(result.nfev > 0);
/// # Ok::<(), tsci_optimize::root::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct Report {
    /// Selected algorithm.
    pub method: Method,
    /// Final solution estimate.
    pub x: Vec<f64>,
    /// Residual vector at `x`.
    pub fun: Vec<f64>,
    /// Named MINPACK exit condition.
    pub status: Status,
    /// SciPy-compatible success flag (`fsolve` accepts only code 1; `root(lm)` accepts 1–4).
    pub success: bool,
    /// Actual residual callback count, including wrapper checks when they run and kernel startup.
    pub nfev: usize,
    /// Analytic Jacobian evaluation count, when the selected method provides one.
    pub njev: Option<usize>,
    /// Actual residual callback calls made by this crate, including wrapper checks when they run
    /// and kernel startup.
    pub function_evaluations: usize,
}

/// Invalid callback output, an invalid solver option, or a non-finite result.
///
/// # Examples
///
/// ```
/// use tsci_optimize::root::{fsolve, Error, Options};
///
/// let error = fsolve(|_| vec![], &[1.0], &Options::default()).unwrap_err();
/// assert!(matches!(error, Error::Solver(_)));
/// ```
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// A shared callback, input validation, or non-finite result error.
    #[error(transparent)]
    Solver(#[from] least_squares::Error),
}

/// Solves a square nonlinear system with MINPACK `hybrd` finite differences.
///
/// The function must return `x0.len()` finite residuals. `nfev` counts actual
/// residual callback calls, including the two wrapper startup calls and the
/// kernel's initial evaluation when `max_nfev` is `None`. With an explicit
/// `max_nfev`, redundant wrapper startup calls are skipped and no more than the
/// requested number of callbacks are made.
///
/// # Errors
///
/// Returns [`Error::Solver`] when `x0`, an option, or the residual callback
/// output is invalid, or when the solver produces a non-finite result.
///
/// # Examples
///
/// ```
/// use tsci_optimize::root::{fsolve, Options};
///
/// let result = fsolve(|x: &[f64]| vec![x[0] * x[0] - 4.0], &[1.0], &Options::default())?;
/// assert!((result.x[0] - 2.0).abs() < 1e-6);
/// assert!(result.fun[0].abs() < 1e-6);
/// # Ok::<(), tsci_optimize::root::Error>(())
/// ```
pub fn fsolve<F>(fun: F, x0: &[f64], options: &Options) -> Result<Report, Error>
where
    F: FnMut(&[f64]) -> Vec<f64>,
{
    run::<F, fn(&[f64]) -> Vec<f64>>(fun, None, x0, Method::Hybrid, options, false)
}

/// Solves a square nonlinear system with MINPACK `hybrj` and an analytic Jacobian.
///
/// `jac` returns an `n × n` matrix in column-major order.
///
/// # Errors
///
/// Returns [`Error::Solver`] when `x0`, an option, the residual callback, or
/// the Jacobian callback is invalid, or when the solver produces a non-finite
/// result.
///
/// # Examples
///
/// ```
/// use tsci_optimize::root::{fsolve_with_jacobian, Options};
///
/// let result = fsolve_with_jacobian(
///     |x: &[f64]| vec![x[0] * x[0] - 4.0],
///     |x: &[f64]| vec![2.0 * x[0]],
///     &[1.0],
///     &Options::default(),
/// )?;
/// assert!((result.x[0] - 2.0).abs() < 1e-6);
/// assert!(result.njev.unwrap_or(0) > 0);
/// # Ok::<(), tsci_optimize::root::Error>(())
/// ```
pub fn fsolve_with_jacobian<F, J>(
    fun: F,
    jac: J,
    x0: &[f64],
    options: &Options,
) -> Result<Report, Error>
where
    F: FnMut(&[f64]) -> Vec<f64>,
    J: FnMut(&[f64]) -> Vec<f64>,
{
    run(fun, Some(jac), x0, Method::Hybrid, options, false)
}

/// Solves nonlinear equations with SciPy's `root` methods `hybr` or `lm`.
///
/// `nfev` counts all actual residual callbacks, including wrapper startup
/// checks and the kernel's initial evaluation when `max_nfev` is `None`. An
/// explicit limit skips redundant wrapper startup calls, so actual callback
/// calls stay within the limit. Use
/// [`Method::Hybrid`] for square systems or [`Method::LevenbergMarquardt`] for
/// square and overdetermined systems.
///
/// # Errors
///
/// Returns [`Error::Solver`] when `x0`, an option, or the residual callback
/// output is invalid, or when the solver produces a non-finite result.
///
/// # Examples
///
/// ```
/// use tsci_optimize::root::{root, Method, Options};
///
/// let result = root(
///     |x: &[f64]| vec![x[0] - 2.0, 2.0 * (x[0] - 2.0)],
///     &[0.0],
///     Method::LevenbergMarquardt,
///     &Options::default(),
/// )?;
/// assert!(result.success);
/// assert!((result.x[0] - 2.0).abs() < 1e-6);
/// # Ok::<(), tsci_optimize::root::Error>(())
/// ```
pub fn root<F>(fun: F, x0: &[f64], method: Method, options: &Options) -> Result<Report, Error>
where
    F: FnMut(&[f64]) -> Vec<f64>,
{
    run::<F, fn(&[f64]) -> Vec<f64>>(fun, None, x0, method, options, true)
}

/// Analytic-Jacobian variant of [`root`].
///
/// `jac` returns an `m × n` matrix in column-major order, where `m` is the
/// residual dimension and `n` is `x0.len()`.
///
/// # Errors
///
/// Returns [`Error::Solver`] when `x0`, an option, the residual callback, or
/// the Jacobian callback is invalid, or when the solver produces a non-finite
/// result.
///
/// # Examples
///
/// ```
/// use tsci_optimize::root::{root_with_jacobian, Method, Options};
///
/// let result = root_with_jacobian(
///     |x: &[f64]| vec![x[0] - 2.0, 2.0 * (x[0] - 2.0)],
///     |_x: &[f64]| vec![1.0, 2.0],
///     &[0.0],
///     Method::LevenbergMarquardt,
///     &Options::default(),
/// )?;
/// assert!(result.success);
/// assert!((result.x[0] - 2.0).abs() < 1e-6);
/// # Ok::<(), tsci_optimize::root::Error>(())
/// ```
pub fn root_with_jacobian<F, J>(
    fun: F,
    jac: J,
    x0: &[f64],
    method: Method,
    options: &Options,
) -> Result<Report, Error>
where
    F: FnMut(&[f64]) -> Vec<f64>,
    J: FnMut(&[f64]) -> Vec<f64>,
{
    run(fun, Some(jac), x0, method, options, true)
}

fn run<F, J>(
    mut fun: F,
    jac: Option<J>,
    x0: &[f64],
    method: Method,
    options: &Options,
    root_wrapper_counts_validation: bool,
) -> Result<Report, Error>
where
    F: FnMut(&[f64]) -> Vec<f64>,
    J: FnMut(&[f64]) -> Vec<f64>,
{
    let n = x0.len();
    if options.max_nfev == Some(0) {
        return Err(least_squares::Error::InvalidOption("max_nfev").into());
    }
    if n == 0 {
        return Err(least_squares::Error::EmptyX0.into());
    }
    if let Some(index) = x0.iter().position(|v| !v.is_finite()) {
        return Err(least_squares::Error::NonFiniteInput { index }.into());
    }
    let validation_calls = if options.max_nfev.is_some() {
        // The solver validates its initial callback result. Avoid duplicate
        // wrapper startup calls under an explicit hard callback limit.
        0
    } else {
        let validation_residual = fun(x0);
        validate_callback_residual(&validation_residual, n, method)?;
        1usize
    };

    match method {
        Method::Hybrid => {
            let wrapper_calls = if options.max_nfev.is_some() {
                0
            } else {
                // SciPy's MINPACK C wrapper evaluates the callback once before
                // entering HYBRD/HYBRJ, after the Python wrapper's shape check.
                // Keep this startup sequence when no explicit budget is set.
                let preflight_residual = fun(x0);
                validate_callback_residual(&preflight_residual, n, method)?;
                validation_calls + 1
            };
            let diag = options.diag.as_deref();
            let kernel = match jac {
                Some(mut jac_fn) => minpack::hybrid(
                    &mut fun,
                    Some(&mut jac_fn),
                    x0,
                    &HybridOptions {
                        xtol: options.xtol,
                        max_nfev: options.max_nfev,
                        epsfcn: options.epsfcn,
                        factor: options.factor,
                        diag,
                    },
                )?,
                None => minpack::hybrid::<F>(
                    &mut fun,
                    None,
                    x0,
                    &HybridOptions {
                        xtol: options.xtol,
                        max_nfev: options.max_nfev,
                        epsfcn: options.epsfcn,
                        factor: options.factor,
                        diag,
                    },
                )?,
            };
            let status = map_hybrid_status(kernel.info);
            Ok(Report {
                method,
                x: kernel.x,
                fun: kernel.fun,
                status,
                success: status == Status::Converged,
                nfev: kernel.nfev + wrapper_calls,
                njev: (kernel.njev > 0).then_some(kernel.njev),
                function_evaluations: kernel.function_evaluations + wrapper_calls,
            })
        }
        Method::LevenbergMarquardt => {
            let wrapper_calls = if options.max_nfev.is_some() {
                0
            } else if root_wrapper_counts_validation {
                // `root(method="lm")` goes through SciPy's root wrapper and
                // leastsq's shape check before MINPACK's own initial call.
                let shape_residual = fun(x0);
                validate_callback_residual(&shape_residual, n, method)?;
                validation_calls + 1
            } else {
                validation_calls
            };
            let lm_options = least_squares::Options {
                ftol: options.ftol,
                xtol: options.xtol,
                gtol: options.gtol,
                max_nfev: options.max_nfev,
                epsfcn: options.epsfcn,
                factor: options.factor,
                ..least_squares::Options::default()
            };
            let analytic_jacobian = jac.is_some();
            let report = least_squares::leastsq_with_minpack_diag(
                fun,
                jac,
                x0,
                &lm_options,
                options.diag.as_deref(),
            )?;
            let status = map_lm_status(report.status);
            Ok(Report {
                method,
                x: report.x,
                fun: report.fun,
                status,
                success: status.is_success(),
                nfev: report.nfev + wrapper_calls,
                njev: (analytic_jacobian && report.jacobian_evaluations > 0)
                    .then_some(report.jacobian_evaluations),
                function_evaluations: report.function_evaluations + wrapper_calls,
            })
        }
    }
}

fn validate_callback_residual(values: &[f64], n: usize, method: Method) -> Result<(), Error> {
    if method == Method::Hybrid && values.len() != n {
        return Err(least_squares::Error::ResidualDimension {
            expected: n,
            actual: values.len(),
        }
        .into());
    }
    if method == Method::LevenbergMarquardt && values.len() < n {
        return Err(least_squares::Error::TooFewResiduals {
            residuals: values.len(),
            variables: n,
        }
        .into());
    }
    if let Some(index) = values.iter().position(|v| !v.is_finite()) {
        return Err(least_squares::Error::NonFiniteResidual { index }.into());
    }
    Ok(())
}

fn map_hybrid_status(info: HybridInfo) -> Status {
    match info {
        HybridInfo::Converged => Status::Converged,
        HybridInfo::MaxEvaluations => Status::MaxEvaluations,
        HybridInfo::XtolTooSmall => Status::XtolTooSmall,
        HybridInfo::SlowJacobianProgress => Status::SlowJacobianProgress,
        HybridInfo::SlowIterationProgress => Status::SlowIterationProgress,
    }
}

fn map_lm_status(status: LeastSquaresStatus) -> Status {
    match status {
        LeastSquaresStatus::Ftol => Status::Ftol,
        LeastSquaresStatus::Xtol => Status::Xtol,
        LeastSquaresStatus::FtolAndXtol => Status::FtolAndXtol,
        LeastSquaresStatus::Gtol => Status::Gtol,
        LeastSquaresStatus::MaxNfev => Status::LmMaxEvaluations,
        LeastSquaresStatus::FtolTooSmall => Status::FtolTooSmall,
        LeastSquaresStatus::XtolTooSmall => Status::LmXtolTooSmall,
        LeastSquaresStatus::GtolTooSmall => Status::GtolTooSmall,
    }
}
