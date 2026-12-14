//! Nonlinear least squares with the MINPACK Levenberg–Marquardt algorithm.
//!
//! The implementation follows SciPy 1.16.3's `least_squares(method="lm")` and
//! `leastsq` wrappers and the `lmdif`/`lmder` routines in
//! `scipy/optimize/__minpack.c` (commit
//! `b9105ccc2237f57acb1060202cd77f6dd264fb34`). Dense QR factorizations and
//! least-squares solves use `colmat`. The public Jacobian callback returns an
//! `m × n` matrix in **column-major** order, matching colmat's dense buffers.
//! `least_squares` recomputes `optimality` at the returned point. Legacy
//! `leastsq` preserves SciPy's callback counts and reports optimality using its
//! last Jacobian and the residual from before a terminating accepted step, so
//! that value can describe the preceding iterate rather than returned `x`.
//!
//! # SciPy mapping
//!
//! | `scipy.optimize` | `tsci_optimize::least_squares` | Agreement |
//! |---|---|---|
//! | `least_squares(method="lm")` | [`least_squares`], [`least_squares_with_jacobian`] | SciPy 1.16.3 solutions, costs, statuses, and default wrapper `nfev` match on committed Rosenbrock, linear, and noisy quadratic cases, except that the noisy finite-difference quadratic stops with status 4 (ftol and xtol) where SciPy reports 1 (gtol) with colmat 0.36.0; its final finite-difference optimality has the measured rounding difference below |
//! | `leastsq` | [`leastsq`], [`leastsq_with_jacobian`] | Same MINPACK solver and residual/Jacobian conventions; `nfev` includes finite-difference residual probes as in SciPy's legacy wrapper; the noisy finite-difference quadratic reports xtol (info 2) with colmat 0.36.0 and ftol+xtol (info 3) with 0.34.0 where SciPy reports ftol (ier 1) |
//!
//! MINPACK's original packed `qrfac`/`qrsolv` work arrays are replaced by
//! `colmat::Mat::col_piv_qr` and its least-squares solve. This changes rounding
//! and may change iteration counts or exit codes near termination boundaries;
//! the reference-data README in `tests/data/minpack` records the traces for the
//! rows that moved between colmat 0.34.0 and 0.36.0.
//! The noisy quadratic callback evaluates `a * (x * x)`, matching the
//! square-first arithmetic in SciPy's fixture generator. With the same callback
//! arithmetic, the default modern `least_squares` counts match SciPy, and so
//! does its status with colmat 0.34.0; with 0.36.0 it stops one Jacobian
//! earlier on ftol and xtol (status 4, see the table above). Its final
//! finite-difference `optimality` can differ by less than `1e-7`.
//! Legacy finite-difference `leastsq` still stops on xtol alone (info 2) or on
//! ftol and xtol (info 3) where SciPy reaches ftol only (ier 1). The
//! analytic-Jacobian root LM fixture converges to rounding noise, and the sign
//! of its last actual reduction decides between xtol only (SciPy's status 2,
//! also colmat 0.34.0) and ftol and xtol (3, colmat 0.36.0). The returned
//! quadratic parameters are checked with the analytic stationarity residual.
//! These remaining boundaries reflect
//! the different QR/damped-solve paths: this crate uses colmat instead of
//! MINPACK's packed `qrfac`/`qrsolv` work arrays. The core optimizer follows
//! MINPACK's scaled trust-region LM method and `lmpar` bracket/Newton control.
//! MINPACK's required notice is in `LICENSE-NOTICE-minpack`, alongside SciPy's
//! `LICENSE-BSD-3-Clause-scipy` text.
//!
//! # Example
//!
//! ```
//! use tsci_optimize::least_squares::{least_squares, Options};
//!
//! let residuals = |x: &[f64]| vec![x[0] + x[1] - 3.0, x[0] - x[1] - 1.0];
//! let report = least_squares(residuals, &[0.0, 0.0], &Options::default())?;
//! assert!((report.x[0] - 2.0).abs() < 1e-6);
//! assert!((report.x[1] - 1.0).abs() < 1e-6);
//! # Ok::<(), tsci_optimize::least_squares::Error>(())
//! ```

use crate::minpack::{self, Api};

/// Solver options shared by [`least_squares`], [`leastsq`] and their analytic-Jacobian variants.
///
/// [`Default`] matches SciPy 1.16.3's `least_squares(method="lm")` tolerances and scaling. Use
/// [`Options::leastsq_default`] for the legacy `leastsq` defaults.
///
/// # Examples
///
/// ```
/// use tsci_optimize::least_squares::Options;
///
/// let options = Options { gtol: 1e-10, max_nfev: Some(200), ..Options::default() };
/// assert_eq!(options.max_nfev, Some(200));
/// ```
#[derive(Clone, Debug)]
pub struct Options {
    /// Relative cost-reduction tolerance. Must exceed machine epsilon for `least_squares`.
    pub ftol: f64,
    /// Relative step tolerance. Must exceed machine epsilon for `least_squares`.
    pub xtol: f64,
    /// Jacobian-residual orthogonality tolerance. Must exceed machine epsilon for `least_squares`.
    pub gtol: f64,
    /// Maximum residual-callback evaluations; `None` selects the API's SciPy-compatible default.
    /// An explicit limit counts every callback, including finite-difference probes and wrapper
    /// startup calls made by `root`/`fsolve`.
    pub max_nfev: Option<usize>,
    /// Estimated relative error in residuals used to size forward-difference steps.
    pub epsfcn: f64,
    /// Initial trust-region factor, multiplied by `||diag * x0||` (or used directly at zero).
    pub factor: f64,
    /// Characteristic variable scales. When present, each `diag[j]` is `1 / x_scale[j]`.
    /// `None` scales columns from the Jacobian as MINPACK does.
    pub x_scale: Option<Vec<f64>>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            ftol: 1e-8,
            xtol: 1e-8,
            gtol: 1e-8,
            max_nfev: None,
            epsfcn: f64::EPSILON,
            factor: 100.0,
            x_scale: None,
        }
    }
}

impl Options {
    /// Returns SciPy `leastsq` defaults, with a data-size-dependent `max_nfev`.
    ///
    /// The default `gtol` is zero, `ftol` and `xtol` are `1.49012e-8`, and the default
    /// evaluation limit is `200 * (n + 1)` for finite differences or `100 * (n + 1)` for an
    /// analytic Jacobian.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::least_squares::Options;
    ///
    /// let options = Options::leastsq_default();
    /// assert_eq!(options.ftol, 1.49012e-8);
    /// assert_eq!(options.gtol, 0.0);
    /// ```
    pub fn leastsq_default() -> Self {
        Self {
            ftol: 1.49012e-8,
            xtol: 1.49012e-8,
            gtol: 0.0,
            ..Self::default()
        }
    }
}

/// Named termination condition from MINPACK's LM driver.
///
/// `code()` follows SciPy `least_squares(method="lm")`; `minpack_info()` follows SciPy's
/// `leastsq` `ier` / MINPACK `info` code.
///
/// # Examples
///
/// ```
/// use tsci_optimize::least_squares::LeastSquaresStatus;
///
/// assert_eq!(LeastSquaresStatus::Gtol.code(), 1);
/// assert_eq!(LeastSquaresStatus::Gtol.minpack_info(), 4);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeastSquaresStatus {
    /// The gradient is sufficiently orthogonal to the residual vector.
    Gtol,
    /// The actual and predicted relative cost reductions are sufficiently small.
    Ftol,
    /// The scaled step is sufficiently small.
    Xtol,
    /// Both the `ftol` and `xtol` conditions are satisfied.
    FtolAndXtol,
    /// The function-evaluation limit was reached.
    MaxNfev,
    /// The requested `ftol` is too small to improve the objective in floating-point arithmetic.
    FtolTooSmall,
    /// The requested `xtol` is too small to improve the iterate in floating-point arithmetic.
    XtolTooSmall,
    /// The requested `gtol` is too small to improve the orthogonality test in floating-point arithmetic.
    GtolTooSmall,
}

impl LeastSquaresStatus {
    /// Returns SciPy `least_squares(method="lm")` status (`0` for max evaluations, `1`–`4` for success).
    /// Precision-limited MINPACK exits have no SciPy `least_squares` status and return `-1` here;
    /// inspect [`Self::minpack_info`] when using [`leastsq`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::least_squares::{least_squares, Options};
    ///
    /// let report = least_squares(|x: &[f64]| vec![x[0]], &[0.0], &Options::default())?;
    /// assert_eq!(report.status.code(), 1);
    /// # Ok::<(), tsci_optimize::least_squares::Error>(())
    /// ```
    pub fn code(self) -> i32 {
        match self {
            Self::MaxNfev => 0,
            Self::Gtol => 1,
            Self::Ftol => 2,
            Self::Xtol => 3,
            Self::FtolAndXtol => 4,
            Self::FtolTooSmall | Self::XtolTooSmall | Self::GtolTooSmall => -1,
        }
    }

    /// Returns the MINPACK `info` code used by SciPy `leastsq`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::least_squares::{least_squares, Options};
    ///
    /// let report = least_squares(|x: &[f64]| vec![x[0]], &[0.0], &Options::default())?;
    /// assert_eq!(report.status.minpack_info(), 4);
    /// # Ok::<(), tsci_optimize::least_squares::Error>(())
    /// ```
    pub fn minpack_info(self) -> i32 {
        match self {
            Self::Ftol => 1,
            Self::Xtol => 2,
            Self::FtolAndXtol => 3,
            Self::Gtol => 4,
            Self::MaxNfev => 5,
            Self::FtolTooSmall => 6,
            Self::XtolTooSmall => 7,
            Self::GtolTooSmall => 8,
        }
    }

    /// Whether this condition is a successful termination.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::least_squares::{least_squares, Options};
    ///
    /// let report = least_squares(|x: &[f64]| vec![x[0]], &[0.0], &Options::default())?;
    /// assert!(report.status.is_success());
    /// # Ok::<(), tsci_optimize::least_squares::Error>(())
    /// ```
    pub fn is_success(self) -> bool {
        matches!(
            self,
            Self::Gtol | Self::Ftol | Self::Xtol | Self::FtolAndXtol
        )
    }
}

/// Result of an LM least-squares run.
///
/// # Examples
///
/// ```
/// use tsci_optimize::least_squares::{least_squares, Options};
///
/// let result = least_squares(|x: &[f64]| vec![x[0] - 2.0], &[0.0], &Options::default())?;
/// assert!((result.cost - 0.0).abs() < 1e-20);
/// # Ok::<(), tsci_optimize::least_squares::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct Report {
    /// Final parameter vector.
    pub x: Vec<f64>,
    /// Residual vector at `x`.
    pub fun: Vec<f64>,
    /// Cost `0.5 * sum(fun[i] * fun[i])`.
    pub cost: f64,
    /// Infinity norm of `Jᵀ f`. `least_squares` recomputes it at returned `x`;
    /// `leastsq` uses the last Jacobian/residual pair to preserve its callback counts.
    /// If an explicit `max_nfev` prevents completion of the Jacobian at the returned point,
    /// this is `NaN` because optimality is unavailable within the callback budget.
    pub optimality: f64,
    /// Named MINPACK exit condition.
    pub status: LeastSquaresStatus,
    /// Function-evaluation count using this API's SciPy convention.
    /// `least_squares` excludes finite-difference probes; `leastsq` includes them.
    pub nfev: usize,
    /// Analytic-Jacobian evaluation count for `least_squares`; `None` for finite differences and `leastsq`.
    pub njev: Option<usize>,
    /// Actual number of calls to the residual callback, including finite-difference probes.
    pub function_evaluations: usize,
    /// Jacobian construction passes performed by the LM iterations; excludes the final wrapper
    /// recomputation used to report `least_squares` optimality.
    pub jacobian_evaluations: usize,
}

/// Invalid input, a non-finite callback value, or a non-finite solver result.
///
/// # Examples
///
/// ```
/// use tsci_optimize::least_squares::{least_squares, Error, Options};
///
/// let error = least_squares(|_: &[f64]| vec![1.0], &[], &Options::default()).unwrap_err();
/// assert_eq!(error, Error::EmptyX0);
/// ```
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// The initial parameter vector is empty.
    #[error("x0 must contain at least one parameter")]
    EmptyX0,
    /// The residual vector has fewer entries than the parameter vector.
    #[error("least squares requires m >= n; got {residuals} residuals and {variables} variables")]
    TooFewResiduals { residuals: usize, variables: usize },
    /// A later residual call returned a different length than the first call.
    #[error("residual callback returned {actual} values, expected {expected}")]
    ResidualDimension { expected: usize, actual: usize },
    /// An analytic Jacobian callback returned the wrong number of entries.
    #[error("column-major Jacobian has {actual} entries, expected {expected}")]
    JacobianDimension { expected: usize, actual: usize },
    /// An initial parameter was not finite.
    #[error("x0[{index}] is not finite")]
    NonFiniteInput { index: usize },
    /// A residual callback returned a non-finite entry.
    #[error("residual callback returned a non-finite value at index {index}")]
    NonFiniteResidual { index: usize },
    /// The cost or optimality result is outside the finite `f64` range.
    #[error("solver produced a non-finite cost or optimality result")]
    NonFiniteResult,
    /// An analytic Jacobian callback returned a non-finite entry.
    #[error("Jacobian callback returned a non-finite value at flat column-major index {index}")]
    NonFiniteJacobian { index: usize },
    /// A tolerance, scale or evaluation limit is outside the supported range.
    #[error("invalid least-squares option: {0}")]
    InvalidOption(&'static str),
}

/// Minimizes `0.5 * ||fun(x)||²` using MINPACK's finite-difference LM path.
///
/// `fun` returns a residual vector. The residual count is inferred from its first call and must
/// be at least `x0.len()`. The default evaluation limit is `100 * n`, matching SciPy 1.16.3's
/// `least_squares(method="lm")`.
///
/// # Errors
///
/// Returns [`Error::EmptyX0`], [`Error::TooFewResiduals`], [`Error::ResidualDimension`],
/// [`Error::NonFiniteInput`], [`Error::NonFiniteResidual`], [`Error::NonFiniteResult`], or
/// [`Error::InvalidOption`] when input, a callback result, or the reported cost is not finite.
///
/// # Examples
///
/// ```
/// use tsci_optimize::least_squares::{least_squares, Options};
///
/// let result = least_squares(|x: &[f64]| vec![x[0] - 4.0, 2.0 * (x[0] - 4.0)], &[0.0], &Options::default())?;
/// assert!((result.x[0] - 4.0).abs() < 1e-6);
/// # Ok::<(), tsci_optimize::least_squares::Error>(())
/// ```
pub fn least_squares<F>(fun: F, x0: &[f64], options: &Options) -> Result<Report, Error>
where
    F: FnMut(&[f64]) -> Vec<f64>,
{
    run::<F, fn(&[f64]) -> Vec<f64>>(fun, None, x0, options, Api::LeastSquares)
}

/// Minimizes `0.5 * ||fun(x)||²` using the analytic-Jacobian LM path.
///
/// `jac` returns an `m × n` matrix in column-major order: all `m` entries of column zero come
/// first, followed by column one, and so on. The Jacobian must match the residual dimension
/// inferred from the first `fun` call.
///
/// # Errors
///
/// Returns [`Error::EmptyX0`], [`Error::TooFewResiduals`], [`Error::ResidualDimension`],
/// [`Error::JacobianDimension`], [`Error::NonFiniteInput`], [`Error::NonFiniteResidual`],
/// [`Error::NonFiniteJacobian`], [`Error::NonFiniteResult`], or [`Error::InvalidOption`] for
/// invalid input, callback output, or an unrepresentable result.
///
/// # Examples
///
/// ```
/// use tsci_optimize::least_squares::{least_squares_with_jacobian, Options};
///
/// let fun = |x: &[f64]| vec![x[0] + x[1] - 3.0, x[0] - x[1] - 1.0];
/// // The matrix [[1, 1], [1, -1]] in column-major order.
/// let jac = |_x: &[f64]| vec![1.0, 1.0, 1.0, -1.0];
/// let result = least_squares_with_jacobian(fun, jac, &[0.0, 0.0], &Options::default())?;
/// assert!((result.x[0] - 2.0).abs() < 1e-6);
/// assert!((result.x[1] - 1.0).abs() < 1e-6);
/// # Ok::<(), tsci_optimize::least_squares::Error>(())
/// ```
pub fn least_squares_with_jacobian<F, J>(
    fun: F,
    jac: J,
    x0: &[f64],
    options: &Options,
) -> Result<Report, Error>
where
    F: FnMut(&[f64]) -> Vec<f64>,
    J: FnMut(&[f64]) -> Vec<f64>,
{
    run(fun, Some(jac), x0, options, Api::LeastSquares)
}

/// Legacy SciPy `leastsq`-style name for finite-difference Levenberg–Marquardt.
///
/// This convenience API returns a [`Report`] instead of SciPy's tuple. Its default options are
/// available through [`Options::leastsq_default`]. Unlike `least_squares`, `nfev` includes the
/// residual calls used for finite differences, matching SciPy's legacy wrapper.
///
/// # Errors
///
/// Returns the same validation and callback errors as [`least_squares`].
///
/// # Examples
///
/// ```
/// use tsci_optimize::least_squares::{leastsq, Options};
///
/// let report = leastsq(|x: &[f64]| vec![x[0] - 2.0], &[0.0], &Options::leastsq_default())?;
/// assert!((report.x[0] - 2.0).abs() < 1e-6);
/// # Ok::<(), tsci_optimize::least_squares::Error>(())
/// ```
pub fn leastsq<F>(fun: F, x0: &[f64], options: &Options) -> Result<Report, Error>
where
    F: FnMut(&[f64]) -> Vec<f64>,
{
    run::<F, fn(&[f64]) -> Vec<f64>>(fun, None, x0, options, Api::Leastsq)
}

/// Legacy SciPy `leastsq`-style name for analytic-Jacobian Levenberg–Marquardt.
///
/// The Jacobian is an `m × n` matrix in column-major order.
///
/// # Errors
///
/// Returns the same validation and callback errors as [`least_squares_with_jacobian`].
///
/// # Examples
///
/// ```
/// use tsci_optimize::least_squares::{leastsq_with_jacobian, Options};
///
/// let report = leastsq_with_jacobian(
///     |x: &[f64]| vec![x[0] - 2.0],
///     |_x: &[f64]| vec![1.0],
///     &[0.0],
///     &Options::leastsq_default(),
/// )?;
/// assert!((report.x[0] - 2.0).abs() < 1e-6);
/// # Ok::<(), tsci_optimize::least_squares::Error>(())
/// ```
pub fn leastsq_with_jacobian<F, J>(
    fun: F,
    jac: J,
    x0: &[f64],
    options: &Options,
) -> Result<Report, Error>
where
    F: FnMut(&[f64]) -> Vec<f64>,
    J: FnMut(&[f64]) -> Vec<f64>,
{
    run(fun, Some(jac), x0, options, Api::Leastsq)
}

/// Internal entry point for [`crate::curve_fit`], reusing the LM solver and
/// returning the final Jacobian evaluated at `report.x` when available.
pub(crate) fn least_squares_with_final_jacobian<F, J>(
    mut fun: F,
    mut jac: Option<J>,
    x0: &[f64],
    options: &Options,
) -> Result<(Report, Option<Vec<f64>>), Error>
where
    F: FnMut(&[f64]) -> Vec<f64>,
    J: FnMut(&[f64]) -> Vec<f64>,
{
    match jac.as_mut() {
        Some(jac) => {
            minpack::lm_with_final_jacobian(&mut fun, Some(jac), x0, options, Api::LeastSquares)
        }
        None => {
            minpack::lm_with_final_jacobian::<F>(&mut fun, None, x0, options, Api::LeastSquares)
        }
    }
}

/// Internal entry point for SciPy's root LM wrapper, where `diag` contains
/// MINPACK's direct variable scales rather than `least_squares`'s `x_scale`.
pub(crate) fn leastsq_with_minpack_diag<F, J>(
    mut fun: F,
    mut jac: Option<J>,
    x0: &[f64],
    options: &Options,
    diag: Option<&[f64]>,
) -> Result<Report, Error>
where
    F: FnMut(&[f64]) -> Vec<f64>,
    J: FnMut(&[f64]) -> Vec<f64>,
{
    match jac.as_mut() {
        Some(jac) => minpack::lm_with_diag(&mut fun, Some(jac), x0, options, Api::Leastsq, diag),
        None => minpack::lm_with_diag::<F>(&mut fun, None, x0, options, Api::Leastsq, diag),
    }
}

fn run<F, J>(
    mut fun: F,
    mut jac: Option<J>,
    x0: &[f64],
    options: &Options,
    api: Api,
) -> Result<Report, Error>
where
    F: FnMut(&[f64]) -> Vec<f64>,
    J: FnMut(&[f64]) -> Vec<f64>,
{
    match jac.as_mut() {
        Some(jac) => minpack::lm(&mut fun, Some(jac), x0, options, api),
        None => minpack::lm::<F>(&mut fun, None, x0, options, api),
    }
}
