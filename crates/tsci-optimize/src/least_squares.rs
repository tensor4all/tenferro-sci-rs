//! Nonlinear least squares with MINPACK Levenberg–Marquardt, the Trust Region
//! Reflective algorithm, and the rectangular trust-region dogleg algorithm.
//!
//! Provenance: the Levenberg–Marquardt path follows SciPy v1.16.3 (commit
//! `b9105ccc2237f57acb1060202cd77f6dd264fb34`), `scipy/optimize/__minpack.c`
//! (`lmdif`/`lmder`) and its Python wrappers; the bounded trust-region paths
//! follow `scipy/optimize/_lsq/{least_squares.py,trf.py,dogbox.py,common.py}`
//! at the same commit. Dense decompositions, solves and products use `colmat`.
//! The public Jacobian callback returns an `m × n` matrix in **column-major**
//! order, matching colmat's dense buffers.
//!
//! [`Options::default`] keeps the crate's historical `method="lm"` default
//! ([`Method::LevenbergMarquardt`]) so existing callers and the MINPACK
//! callback cap keep their behavior; SciPy 1.16.3's `least_squares` defaults
//! to `method="trf"`, so pass `method: Some(Method::TrustRegionReflective)` or
//! `Some(Method::Dogbox)` explicitly. `trf` and `dogbox` accept bounds and the
//! built-in robust losses, and follow SciPy's `nfev`/`njev` conventions: the
//! explicit residual count excludes finite-difference probes and `njev` is
//! always reported. `least_squares(method="lm")` recomputes `optimality` at
//! the returned point. Legacy `leastsq` preserves SciPy's callback counts and
//! reports optimality using its last Jacobian and the residual from before a
//! terminating accepted step.
//!
//! # SciPy mapping
//!
//! | `scipy.optimize` | `tsci_optimize::least_squares` | Agreement |
//! |---|---|---|
//! | `least_squares(method="lm")` | [`least_squares`], [`least_squares_with_jacobian`] with [`Method::LevenbergMarquardt`] | SciPy 1.16.3 solutions, costs, statuses, and default wrapper `nfev` match on committed Rosenbrock, linear, and noisy quadratic cases, except that the noisy finite-difference quadratic stops with status 4 (ftol and xtol) where SciPy reports 1 (gtol) with colmat 0.36.0; its final finite-difference optimality has the measured rounding difference below |
//! | `least_squares(method="trf")` (`_lsq/trf.py`, `_lsq/common.py`) | [`least_squares`], [`least_squares_with_jacobian`] with [`Method::TrustRegionReflective`] | Recorded SciPy 1.16.3 `trf` runs with and without bounds, every built-in loss, default/array/`"jac"` `x_scale`, and analytic and 2-point Jacobians match `status`, `nfev`, and `njev` exactly, and `x`, `cost`, `fun`, `optimality` within the tolerances in `tests/data/least_squares_trf/README.md` |
//! | `least_squares(method="dogbox")` (`_lsq/dogbox.py`, `_lsq/common.py`) | [`least_squares`], [`least_squares_with_jacobian`] with [`Method::Dogbox`] | The same recorded cases for `dogbox`, including the `rcond=-1` dense least-squares cut-off; `dogbox.rs` clips and snaps a bound hit to `lb`/`ub` before evaluating the trial residual rather than after acceptance (~1 ulp divergence from SciPy) |
//! | `loss="linear" \| "soft_l1" \| "huber" \| "cauchy" \| "arctan"`, `f_scale` | [`Loss`], [`Options::loss`], [`Options::f_scale`] | SciPy's loss formulas and residual/Jacobian scaling are checked against recorded SciPy runs and closed-form cost/gradient values; a callable loss is out of scope |
//! | `bounds` | [`Bounds`], [`Options::bounds`] | Validated coordinatewise bounds reusing [`crate::finite_diff::Bounds`]; non-NaN endpoints (infinities allowed), strict lower < upper, and an initial point inside the bounds are required for `trf`/`dogbox`; `lm` rejects finite bounds |
//! | `x_scale` (array or `"jac"`) | [`XScale`], [`Options::x_scale`] | `Default`, `Jacobian` (`"jac"`), and `Fixed(Vec<f64>)`; SciPy's per-method default is kept (`lm`: Jacobian/MINPACK scaling, `trf`/`dogbox`: 1.0) |
//! | `leastsq` | [`leastsq`], [`leastsq_with_jacobian`] | Same MINPACK solver and residual/Jacobian conventions; `nfev` includes finite-difference residual probes as in SciPy's legacy wrapper; the noisy finite-difference quadratic reports xtol (info 2) with colmat 0.36.0 and ftol+xtol (info 3) with 0.34.0 where SciPy reports ftol (ier 1) |
//!
//! MINPACK's original packed `qrfac`/`qrsolv` work arrays are replaced by
//! `colmat::Mat::col_piv_qr` and its least-squares solve. This changes rounding
//! and may change iteration counts or exit codes near termination boundaries;
//! the reference-data README in `tests/data/minpack` records the traces for the
//! rows that moved between colmat 0.34.0 and 0.36.0. The damped step orders
//! the rows of `[R; sqrt(par) D P]` by decreasing size before the pivoted QR, so
//! that it stays accurate when the damping and `R` differ by many orders. This
//! changes the last bits of damped steps: the noisy finite-difference quadratic
//! can now stop on ftol alone (status 2) in `least_squares`, and take 29 calls
//! instead of 25 in `leastsq`, depending on the host. The noisy quadratic
//! callback evaluates `a * (x * x)`, matching the square-first arithmetic in
//! SciPy's fixture generator. With the same callback arithmetic, the default
//! modern `least_squares` counts match SciPy, and so does its status with
//! colmat 0.34.0; with 0.36.0 it stops one Jacobian earlier on ftol and xtol
//! (status 4, see the table above). Its final finite-difference `optimality`
//! can differ by less than `1e-7`. Legacy finite-difference `leastsq` still
//! stops on xtol alone (info 2) or on ftol and xtol (info 3) where SciPy
//! reaches ftol only (ier 1). The analytic-Jacobian root LM fixture converges
//! to rounding noise, and the sign of its last actual reduction decides
//! between xtol only (SciPy's status 2, also colmat 0.34.0) and ftol and xtol
//! (3, colmat 0.36.0). The returned quadratic parameters are checked with the
//! analytic stationarity residual. MINPACK's required notice is in
//! `LICENSE-NOTICE-minpack`, alongside SciPy's
//! `LICENSE-BSD-3-Clause-scipy` text.
//!
//! Migration from the pre-`trf` API: [`Options::x_scale`] is now an [`XScale`]
//! (`None` becomes `XScale::Default`, `Some(v)` becomes `XScale::Fixed(v)`),
//! and [`Options::method`] selects the algorithm (`None` keeps the historical
//! `lm` default for [`least_squares`]/[`leastsq`], and
//! [`crate::curve_fit`] resolves it from the bounds).
//!
//! For `lm`, a variable's scale starts as the norm of its column in the first
//! Jacobian (1 if that column is zero) and afterwards only grows with the column
//! norms. Every trial step before the first accepted one can shrink the initial
//! trust radius. When several stop tests hold after the same step, `ftol` and
//! `xtol` come first, then MINPACK codes 8 over 7 over 6 over the evaluation
//! limit; codes 6 to 8 need a tolerance below machine epsilon, which
//! [`leastsq`] and [`crate::root::root`] accept and [`least_squares`] rejects. These match SciPy 1.16.3 on the cases in
//! `tests/data/minpack/lm_stop_scaling.csv`, points within `1e-6 max(1, |v|)`.
//!
//! For `trf` and `dogbox`, the dense SVD (`trf`) and dense least-squares
//! (`dogbox`, NumPy `rcond=-1`, i.e. machine epsilon relative to the largest
//! singular value) go through `colmat`; `tr_solver="lsmr"`, `jac_sparsity`, and
//! callable losses are out of scope. `trf` and `dogbox` keep SciPy's status
//! priority: the outer-loop `gtol` check runs after an accepted step and before
//! the step status or evaluation cap is honored. Their explicit `max_nfev`
//! limits the SciPy `nfev` count (solver residual calls), while
//! `function_evaluations` counts every callback including finite-difference
//! probes; the legacy `lm` path keeps its existing hard callback cap.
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

mod common;
mod dogbox;
mod trf;

pub use crate::finite_diff::Bounds;
use crate::finite_diff::{self, DiffOptions, DifferenceMethod, FiniteDifferenceError};
use crate::minpack::{self, Api};

/// Nonlinear least-squares algorithm.
///
/// [`Options::method`] is `None` by default, which selects
/// [`Method::LevenbergMarquardt`] for [`least_squares`] and [`leastsq`] (the
/// crate's historical default) and resolves to `lm` without bounds and `trf`
/// with finite bounds inside [`crate::curve_fit`], matching SciPy 1.16.3's
/// `curve_fit(method=None)`.
///
/// # Examples
///
/// ```
/// use tsci_optimize::least_squares::{least_squares, Method, Options};
///
/// let options = Options {
///     method: Some(Method::TrustRegionReflective),
///     ..Options::default()
/// };
/// let report = least_squares(|x: &[f64]| vec![x[0] - 2.0], &[0.0], &options)?;
/// assert!((report.x[0] - 2.0).abs() < 1e-6);
/// # Ok::<(), tsci_optimize::least_squares::Error>(())
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Method {
    /// Trust Region Reflective (`trf`), supporting bounds and robust losses.
    TrustRegionReflective,
    /// Rectangular trust-region dogleg (`dogbox`), supporting bounds and
    /// robust losses.
    Dogbox,
    /// MINPACK Levenberg–Marquardt (`lm`), the default for this crate's
    /// [`least_squares`] and [`leastsq`] entry points.
    #[default]
    LevenbergMarquardt,
}

/// Built-in robust loss function for `trf` and `dogbox`.
///
/// The loss is applied as `rho((f_i / f_scale)^2)`; `f_scale` is
/// [`Options::f_scale`]. A callable loss is out of scope.
///
/// # Examples
///
/// ```
/// use tsci_optimize::least_squares::{least_squares, Loss, Method, Options};
///
/// let options = Options {
///     method: Some(Method::TrustRegionReflective),
///     loss: Loss::SoftL1,
///     f_scale: 0.1,
///     ..Options::default()
/// };
/// let report = least_squares(|x: &[f64]| vec![x[0] - 2.0], &[0.0], &options)?;
/// assert!((report.x[0] - 2.0).abs() < 1e-6);
/// # Ok::<(), tsci_optimize::least_squares::Error>(())
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Loss {
    /// Standard least squares, `rho(z) = z`.
    #[default]
    Linear,
    /// Smooth approximation of the L1 loss, `rho(z) = 2 * ((1 + z)^0.5 - 1)`.
    SoftL1,
    /// Huber loss, `rho(z) = z` for `z <= 1`, else `2 * z^0.5 - 1`.
    Huber,
    /// Cauchy loss, `rho(z) = ln(1 + z)`.
    Cauchy,
    /// Arctangent loss, `rho(z) = arctan(z)`.
    Arctan,
}

/// Characteristic variable scale for [`Options::x_scale`].
///
/// # Examples
///
/// ```
/// use tsci_optimize::least_squares::{least_squares, Method, Options, XScale};
///
/// let options = Options {
///     method: Some(Method::TrustRegionReflective),
///     x_scale: XScale::Jacobian,
///     ..Options::default()
/// };
/// let report = least_squares(|x: &[f64]| vec![x[0] - 1.0], &[0.0], &options)?;
/// assert!((report.x[0] - 1.0).abs() < 1e-6);
/// # Ok::<(), tsci_optimize::least_squares::Error>(())
/// ```
#[derive(Clone, Debug, Default, PartialEq)]
pub enum XScale {
    /// The method's SciPy default: Jacobian/MINPACK scaling for `lm`, and
    /// `1.0` for `trf` and `dogbox`.
    #[default]
    Default,
    /// `x_scale="jac"`: column norms of the Jacobian, updated on accepted
    /// steps.
    Jacobian,
    /// Explicit positive finite characteristic scales.
    Fixed(Vec<f64>),
}

/// Solver options shared by [`least_squares`], [`leastsq`] and their analytic-Jacobian variants.
///
/// [`Default`] matches SciPy 1.16.3's `least_squares` tolerances. It keeps
/// [`Method::LevenbergMarquardt`] as the crate's default; set
/// [`Options::method`] to `Some(Method::TrustRegionReflective)` or
/// `Some(Method::Dogbox)` for bounds and robust losses. Use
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
    /// Relative cost-reduction tolerance. For `lm` it must be at least machine
    /// epsilon; for `trf`/`dogbox`, `0.0` disables it (SciPy's `None`) and at
    /// least one of `ftol`, `xtol`, `gtol` must be at least machine epsilon.
    pub ftol: f64,
    /// Relative step tolerance. Same method rules as [`Options::ftol`].
    pub xtol: f64,
    /// Gradient-orthogonality tolerance. Same method rules as [`Options::ftol`].
    pub gtol: f64,
    /// Maximum residual-callback count; `None` selects `100 * n` (SciPy's
    /// default). For `lm` an explicit limit caps every actual callback,
    /// including finite-difference probes and wrapper startup calls made by
    /// `root`/`fsolve`. For `trf`/`dogbox` it caps the SciPy `nfev` count
    /// (solver residual calls), while finite-difference probes are still
    /// counted in [`Report::function_evaluations`].
    pub max_nfev: Option<usize>,
    /// Estimated relative error in residuals used to size forward-difference
    /// steps for `lm`.
    pub epsfcn: f64,
    /// Initial trust-region factor for `lm`, multiplied by `||diag * x0||`
    /// (or used directly at zero).
    pub factor: f64,
    /// Characteristic variable scales.
    pub x_scale: XScale,
    /// Algorithm selection; `None` selects [`Method::LevenbergMarquardt`] for
    /// [`least_squares`]/[`leastsq`] and is resolved by
    /// [`crate::curve_fit`] from its bounds.
    pub method: Option<Method>,
    /// Coordinatewise box bounds. `None` means unbounded. `trf` and `dogbox`
    /// require strict lower < upper and `x0` inside the bounds; `lm` accepts
    /// only unbounded endpoints.
    pub bounds: Option<Bounds>,
    /// Built-in robust loss for `trf` and `dogbox`; `lm` accepts only
    /// [`Loss::Linear`].
    pub loss: Loss,
    /// Soft margin for the robust loss. Ignored for [`Loss::Linear`]; must be
    /// positive and finite otherwise.
    pub f_scale: f64,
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
            x_scale: XScale::Default,
            method: None,
            bounds: None,
            loss: Loss::Linear,
            f_scale: 1.0,
        }
    }
}

impl Options {
    /// Returns SciPy `leastsq` defaults, with a data-size-dependent `max_nfev`.
    ///
    /// The default `gtol` is zero, `ftol` and `xtol` are `1.49012e-8`, and the default
    /// evaluation limit is `200 * (n + 1)` for finite differences or `100 * (n + 1)` for an
    /// analytic Jacobian. The method is pinned to [`Method::LevenbergMarquardt`].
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
            method: Some(Method::LevenbergMarquardt),
            ..Self::default()
        }
    }
}

/// Named termination condition of the least-squares solvers.
///
/// `code()` follows SciPy `least_squares` (all methods); `minpack_info()` follows SciPy's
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
    /// Returns SciPy `least_squares` status (`0` for max evaluations, `1`–`4` for success).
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

/// Result of a least-squares run.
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
    /// Objective value: `0.5 * sum(fun[i] * fun[i])` for linear loss, or
    /// `0.5 * f_scale^2 * sum(rho((fun[i] / f_scale)^2))` for a robust loss.
    pub cost: f64,
    /// First-order optimality measure as SciPy reports it: the infinity norm of
    /// the (loss-weighted) gradient `Jᵀ f` for unbounded `lm`/`trf`/`dogbox`,
    /// the Coleman–Li scaled gradient for bounded `trf`, and the free-variable
    /// gradient for `dogbox`.
    /// `least_squares(method="lm")` recomputes it at returned `x`; `leastsq` uses
    /// the last Jacobian/residual pair to preserve its callback counts. If an
    /// explicit `max_nfev` prevents completion of the Jacobian at the returned
    /// point, this is `NaN` because optimality is unavailable within the callback budget.
    pub optimality: f64,
    /// Named termination condition.
    pub status: LeastSquaresStatus,
    /// Function-evaluation count using this API's SciPy convention.
    /// `least_squares` excludes finite-difference probes for all methods;
    /// `leastsq` includes them. For `trf`/`dogbox`, skipped non-finite trial
    /// points count here even though the callback is not invoked (they appear
    /// in neither `function_evaluations` nor a callback call).
    pub nfev: usize,
    /// Jacobian evaluation count. `trf` and `dogbox` report `Some` for both
    /// analytic and finite-difference Jacobians, matching SciPy; `least_squares(method="lm")`
    /// reports `Some` only for an analytic Jacobian; `leastsq` reports `None`.
    pub njev: Option<usize>,
    /// Actual number of calls to the residual callback, including finite-difference probes.
    pub function_evaluations: usize,
    /// Jacobian construction passes performed by the solver; for `lm` this
    /// excludes the final wrapper recomputation used to report `least_squares`
    /// optimality, and for `trf`/`dogbox` it equals `njev`.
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
    /// The bounds vector length does not match the parameter vector length.
    #[error("bounds have length {actual}, but x0 has length {expected}")]
    BoundsDimension {
        /// Number of parameters.
        expected: usize,
        /// Number of bound entries.
        actual: usize,
    },
    /// A lower bound is not strictly less than its upper bound.
    #[error("lower bound is not strictly less than upper bound at coordinate {index}")]
    BoundsNotStrict {
        /// Coordinate with invalid bounds.
        index: usize,
    },
    /// The initial point lies outside the supplied bounds.
    #[error("initial point is outside the bounds at coordinate {index}")]
    InitialOutOfBounds {
        /// Coordinate outside the bounds.
        index: usize,
    },
    /// The finite-difference Jacobian computation failed.
    #[error(transparent)]
    FiniteDifference(#[from] FiniteDifferenceError),
    /// A dense SVD or least-squares decomposition did not converge.
    #[error("dense decomposition did not converge")]
    SvdDidNotConverge,
    /// A trust-region subproblem encountered a degenerate numerical state.
    #[error("trust-region subproblem failed")]
    NumericalFailure,
    /// A tolerance, scale or evaluation limit is outside the supported range.
    #[error("invalid least-squares option: {0}")]
    InvalidOption(&'static str),
}

/// Minimizes `0.5 * f_scale^2 * sum(rho((fun_i / f_scale)^2))` (linear loss
/// reduces to `0.5 * sum(fun_i^2)`) using finite-difference Jacobians.
///
/// `fun` returns a residual vector. The residual count is inferred from its first call.
/// [`Options::method`] selects the algorithm: `None` and
/// [`Method::LevenbergMarquardt`] use MINPACK's LM (which requires at least `x0.len()`
/// residuals), while [`Method::TrustRegionReflective`] and [`Method::Dogbox`] accept
/// bounds, robust losses and underdetermined systems. The default evaluation limit is
/// `100 * n` for all methods.
///
/// # Errors
///
/// Returns [`Error::EmptyX0`], [`Error::TooFewResiduals`], [`Error::ResidualDimension`],
/// [`Error::NonFiniteInput`], [`Error::NonFiniteResidual`], [`Error::NonFiniteResult`],
/// [`Error::BoundsDimension`], [`Error::BoundsNotStrict`], [`Error::InitialOutOfBounds`],
/// [`Error::FiniteDifference`], [`Error::SvdDidNotConverge`], [`Error::NumericalFailure`],
/// or [`Error::InvalidOption`] for invalid input, a callback result, or an unrepresentable
/// result.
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
    run_least_squares::<F, fn(&[f64]) -> Vec<f64>>(fun, None, x0, options).map(|(report, _)| report)
}

/// Minimizes `0.5 * f_scale^2 * sum(rho((fun_i / f_scale)^2))` (linear loss
/// reduces to `0.5 * sum(fun_i^2)`) using an analytic Jacobian.
///
/// `jac` returns an `m × n` matrix in column-major order: all `m` entries of column zero come
/// first, followed by column one, and so on. The Jacobian must match the residual dimension
/// inferred from the first `fun` call. [`Options::method`] selects the algorithm as for
/// [`least_squares`].
///
/// # Errors
///
/// Returns [`Error::EmptyX0`], [`Error::TooFewResiduals`], [`Error::ResidualDimension`],
/// [`Error::JacobianDimension`], [`Error::NonFiniteInput`], [`Error::NonFiniteResidual`],
/// [`Error::NonFiniteJacobian`], [`Error::NonFiniteResult`], [`Error::BoundsDimension`],
/// [`Error::BoundsNotStrict`], [`Error::InitialOutOfBounds`], [`Error::SvdDidNotConverge`],
/// [`Error::NumericalFailure`], or [`Error::InvalidOption`] for invalid input, callback
/// output, or an unrepresentable result.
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
    run_least_squares(fun, Some(jac), x0, options).map(|(report, _)| report)
}

/// Legacy SciPy `leastsq`-style name for finite-difference Levenberg–Marquardt.
///
/// This convenience API returns a [`Report`] instead of SciPy's tuple. Its default options are
/// available through [`Options::leastsq_default`]. The method is always
/// [`Method::LevenbergMarquardt`]; other methods, finite bounds, and nonlinear losses are
/// rejected. Unlike `least_squares`, `nfev` includes the residual calls used for finite
/// differences, matching SciPy's legacy wrapper.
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
    run_legacy::<F, fn(&[f64]) -> Vec<f64>>(fun, None, x0, options)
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
    run_legacy(fun, Some(jac), x0, options)
}

/// Internal entry point for [`crate::curve_fit`], dispatching on the selected
/// method and returning the final Jacobian at `report.x` when available.
pub(crate) fn least_squares_with_final_jacobian<F, J>(
    fun: F,
    jac: Option<J>,
    x0: &[f64],
    options: &Options,
) -> Result<(Report, Option<Vec<f64>>), Error>
where
    F: FnMut(&[f64]) -> Vec<f64>,
    J: FnMut(&[f64]) -> Vec<f64>,
{
    run_least_squares(fun, jac, x0, options)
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

fn run_least_squares<F, J>(
    mut fun: F,
    mut jac: Option<J>,
    x0: &[f64],
    options: &Options,
) -> Result<(Report, Option<Vec<f64>>), Error>
where
    F: FnMut(&[f64]) -> Vec<f64>,
    J: FnMut(&[f64]) -> Vec<f64>,
{
    let method = options.method.unwrap_or(Method::LevenbergMarquardt);
    match method {
        Method::LevenbergMarquardt => {
            validate_lm_options(x0, options)?;
            match jac.as_mut() {
                Some(jac) => minpack::lm_with_final_jacobian(
                    &mut fun,
                    Some(jac),
                    x0,
                    options,
                    Api::LeastSquares,
                ),
                None => minpack::lm_with_final_jacobian::<F>(
                    &mut fun,
                    None,
                    x0,
                    options,
                    Api::LeastSquares,
                ),
            }
        }
        Method::TrustRegionReflective | Method::Dogbox => {
            validate_trust_region_options(x0, options)?;
            let n = x0.len();
            let (lb, ub) = match &options.bounds {
                Some(bounds) => (bounds.lower().to_vec(), bounds.upper().to_vec()),
                None => (vec![f64::NEG_INFINITY; n], vec![f64::INFINITY; n]),
            };
            let x_start = if method == Method::TrustRegionReflective {
                common::make_strictly_feasible(x0, &lb, &ub, 1e-10)
            } else {
                x0.to_vec()
            };
            let max_nfev = options.max_nfev.unwrap_or_else(|| 100 * n);
            let mut evaluator = Evaluator::new(fun, jac, options.bounds.as_ref());
            let solver_options = SolverOptions {
                ftol: options.ftol,
                xtol: options.xtol,
                gtol: options.gtol,
                max_nfev,
                loss: options.loss,
                f_scale: options.f_scale,
                x_scale: &options.x_scale,
            };
            let (report, final_jac) = match method {
                Method::TrustRegionReflective => {
                    trf::trf(&mut evaluator, &x_start, &lb, &ub, &solver_options)?
                }
                Method::Dogbox => {
                    dogbox::dogbox(&mut evaluator, &x_start, &lb, &ub, &solver_options)?
                }
                Method::LevenbergMarquardt => return Err(Error::NumericalFailure),
            };
            Ok((report, Some(final_jac)))
        }
    }
}

fn run_legacy<F, J>(
    mut fun: F,
    mut jac: Option<J>,
    x0: &[f64],
    options: &Options,
) -> Result<Report, Error>
where
    F: FnMut(&[f64]) -> Vec<f64>,
    J: FnMut(&[f64]) -> Vec<f64>,
{
    if options
        .method
        .is_some_and(|method| method != Method::LevenbergMarquardt)
    {
        return Err(Error::InvalidOption("leastsq supports only method 'lm'"));
    }
    validate_lm_options(x0, options)?;
    match jac.as_mut() {
        Some(jac) => minpack::lm(&mut fun, Some(jac), x0, options, Api::Leastsq),
        None => minpack::lm::<F>(&mut fun, None, x0, options, Api::Leastsq),
    }
}

fn validate_lm_options(x0: &[f64], options: &Options) -> Result<(), Error> {
    if let Some(bounds) = &options.bounds {
        if bounds.lower().len() != x0.len() || bounds.upper().len() != x0.len() {
            return Err(Error::BoundsDimension {
                expected: x0.len(),
                actual: bounds.lower().len(),
            });
        }
        if bounds
            .lower()
            .iter()
            .zip(bounds.upper())
            .any(|(&lo, &hi)| lo != f64::NEG_INFINITY || hi != f64::INFINITY)
        {
            return Err(Error::InvalidOption("method 'lm' does not support bounds"));
        }
    }
    if options.loss != Loss::Linear {
        return Err(Error::InvalidOption(
            "method 'lm' supports only linear loss",
        ));
    }
    Ok(())
}

fn validate_trust_region_options(x0: &[f64], options: &Options) -> Result<(), Error> {
    if x0.is_empty() {
        return Err(Error::EmptyX0);
    }
    if let Some(index) = x0.iter().position(|value| !value.is_finite()) {
        return Err(Error::NonFiniteInput { index });
    }
    if let Some(bounds) = &options.bounds {
        let n = x0.len();
        if bounds.lower().len() != n || bounds.upper().len() != n {
            return Err(Error::BoundsDimension {
                expected: n,
                actual: bounds.lower().len(),
            });
        }
        for (index, (&lo, &hi)) in bounds.lower().iter().zip(bounds.upper()).enumerate() {
            if lo.is_nan() || hi.is_nan() || lo >= hi {
                return Err(Error::BoundsNotStrict { index });
            }
        }
        for (index, &value) in x0.iter().enumerate() {
            if value < bounds.lower()[index] || value > bounds.upper()[index] {
                return Err(Error::InitialOutOfBounds { index });
            }
        }
    }
    if options.loss != Loss::Linear && (!options.f_scale.is_finite() || options.f_scale <= 0.0) {
        return Err(Error::InvalidOption("f_scale must be positive and finite"));
    }
    for (name, value) in [
        ("ftol", options.ftol),
        ("xtol", options.xtol),
        ("gtol", options.gtol),
    ] {
        if !value.is_finite() || value < 0.0 {
            return Err(Error::InvalidOption(name));
        }
    }
    if options.ftol < f64::EPSILON && options.xtol < f64::EPSILON && options.gtol < f64::EPSILON {
        return Err(Error::InvalidOption(
            "at least one tolerance must exceed machine epsilon",
        ));
    }
    if options.max_nfev == Some(0) {
        return Err(Error::InvalidOption("max_nfev"));
    }
    if !options.epsfcn.is_finite() || options.epsfcn < 0.0 {
        return Err(Error::InvalidOption("epsfcn"));
    }
    if !options.factor.is_finite() || options.factor <= 0.0 {
        return Err(Error::InvalidOption("factor"));
    }
    if let XScale::Fixed(scale) = &options.x_scale {
        if scale.len() != x0.len() {
            return Err(Error::InvalidOption("x_scale length"));
        }
        if scale
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
        {
            return Err(Error::InvalidOption(
                "x_scale entries must be positive and finite",
            ));
        }
    }
    Ok(())
}

fn validate_jacobian(values: Vec<f64>, m: usize, n: usize) -> Result<Vec<f64>, Error> {
    let expected = m * n;
    if values.len() != expected {
        return Err(Error::JacobianDimension {
            expected,
            actual: values.len(),
        });
    }
    if let Some(index) = values.iter().position(|value| !value.is_finite()) {
        return Err(Error::NonFiniteJacobian { index });
    }
    Ok(values)
}

fn map_finite_difference_error(error: FiniteDifferenceError) -> Error {
    match error {
        FiniteDifferenceError::OutputDimensionMismatch { expected, actual } => {
            Error::ResidualDimension { expected, actual }
        }
        FiniteDifferenceError::NonFinitePoint { index } => Error::NonFiniteInput { index },
        other => Error::FiniteDifference(other),
    }
}

pub(super) struct SolverOptions<'a> {
    pub ftol: f64,
    pub xtol: f64,
    pub gtol: f64,
    pub max_nfev: usize,
    pub loss: Loss,
    pub f_scale: f64,
    pub x_scale: &'a XScale,
}

struct Evaluator<'a, F, J> {
    fun: F,
    jac: Option<J>,
    bounds: Option<&'a Bounds>,
    m: usize,
    n: usize,
    function_evaluations: usize,
    njev: usize,
}

impl<'a, F, J> Evaluator<'a, F, J>
where
    F: FnMut(&[f64]) -> Vec<f64>,
    J: FnMut(&[f64]) -> Vec<f64>,
{
    fn new(fun: F, jac: Option<J>, bounds: Option<&'a Bounds>) -> Self {
        Self {
            fun,
            jac,
            bounds,
            m: 0,
            n: 0,
            function_evaluations: 0,
            njev: 0,
        }
    }

    fn initial_residual(&mut self, x: &[f64]) -> Result<Vec<f64>, Error> {
        if let Some(index) = x.iter().position(|value| !value.is_finite()) {
            return Err(Error::NonFiniteInput { index });
        }
        self.n = x.len();
        self.function_evaluations += 1;
        let residual = (self.fun)(x);
        if residual.is_empty() {
            return Err(Error::TooFewResiduals {
                residuals: 0,
                variables: self.n,
            });
        }
        if let Some(index) = residual.iter().position(|value| !value.is_finite()) {
            return Err(Error::NonFiniteResidual { index });
        }
        self.m = residual.len();
        Ok(residual)
    }

    fn trial_residual(&mut self, x: &[f64]) -> Result<Vec<f64>, Error> {
        self.function_evaluations += 1;
        let residual = (self.fun)(x);
        if residual.len() != self.m {
            return Err(Error::ResidualDimension {
                expected: self.m,
                actual: residual.len(),
            });
        }
        Ok(residual)
    }

    fn jacobian(&mut self, x: &[f64], f0: &[f64]) -> Result<Vec<f64>, Error> {
        self.njev += 1;
        if let Some(jacobian) = self.jac.as_mut() {
            let values = jacobian(x);
            return validate_jacobian(values, self.m, self.n);
        }
        let m = self.m;
        let n = self.n;
        let bounds = self.bounds;
        let fun = &mut self.fun;
        let evaluations = &mut self.function_evaluations;
        let mut options = DiffOptions::new(DifferenceMethod::TwoPoint);
        if let Some(bounds) = bounds {
            options = options.with_bounds(bounds);
        }
        let mut counted = |point: &[f64]| {
            *evaluations += 1;
            fun(point)
        };
        let jacobian = finite_diff::approx_derivative_with_f0(x, &mut counted, &options, f0)
            .map_err(map_finite_difference_error)?;
        validate_jacobian(jacobian.as_column_major_slice().to_vec(), m, n)
    }
}
