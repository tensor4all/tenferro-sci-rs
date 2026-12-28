//! TNC (truncated Newton, bound constrained) minimization in ask/tell form.
//!
//! Translated from SciPy v1.16.3 (commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`),
//! `scipy/optimize/tnc/tnc.c` (Jean-Sébastien Roy's C implementation of Stephen G. Nash's TNBC;
//! MIT notice in `LICENSE-MIT-tnc`) and the Python wrapper `scipy/optimize/_tnc.py`
//! (`_minimize_tnc`, `fmin_tnc`, `RCSTRINGS`). SciPy is BSD-3-Clause; its license text is
//! shipped as `LICENSE-BSD-3-Clause-scipy`.
//!
//! The ask/tell state translates the C control flow: the initial evaluation, the
//! Hessian-vector probe inside the preconditioned conjugate-gradient direction, and the
//! Gill–Murray line search each suspend at one function evaluation. Dense arithmetic is
//! scalar vector operations; there is no linear system to solve, so no colmat call is needed.
//! The return codes are the [`ReturnCode`] enum with SciPy's `_tnc.py` meanings.
//!
//! # SciPy mapping
//!
//! | `scipy.optimize` | `tsci_optimize::tnc` | Agreement |
//! |---|---|---|
//! | `minimize(method="TNC", bounds=...)`, `fmin_tnc` (`_minimize_tnc`, `tnc.c`) | [`TncState`], [`minimize`], [`minimize_numerical`], [`fmin_tnc`] | Requested points, final `x`/`fun`, `nfev`, `nit` and the return code match SciPy 1.16.3 within the tolerances stated in `tests/data/tnc/README.md` |
//!
//! `callback`, `disp`, `messages` and the stderr progress output are not provided, matching the
//! other closure drivers in this crate. The drivers reproduce SciPy's `ScalarFunction` memoization
//! and its final re-evaluation so `evaluations` equals SciPy's `nfev`.
//!
//! # Example
//!
//! ```
//! use tsci_optimize::tnc::{minimize, ReturnCode, TncConfig, TncOptions};
//!
//! let mut options = TncOptions::default();
//! options.bounds = Some(vec![(Some(0.0), Some(2.0)), (Some(-1.0), Some(1.0))]);
//! let config = TncConfig::new(options)?;
//! let report = minimize(
//!     |_, x: &Vec<f64>, g: &mut Vec<f64>| {
//!         g[0] = 2.0 * (x[0] - 3.0);
//!         g[1] = 2.0 * (x[1] + 2.0);
//!         (x[0] - 3.0).powi(2) + (x[1] + 2.0).powi(2)
//!     },
//!     vec![0.0, 0.0],
//!     &config,
//!     &mut (),
//! )?;
//! assert_eq!(report.return_code, ReturnCode::LocalMinimum);
//! assert!((report.x[0] - 2.0).abs() < 1e-10 && (report.x[1] + 1.0).abs() < 1e-10);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use crate::finite_diff::{
    approx_derivative, Bounds as FiniteDiffBounds, DiffOptions, DifferenceMethod, StepSize,
};
use crate::Vector;

const DBL_EPSILON: f64 = f64::EPSILON;

/// Why a [`TncConfig`] was refused.
///
/// # Examples
///
/// ```
/// use tsci_optimize::tnc::{ConfigError, TncConfig, TncOptions};
///
/// let mut options = TncOptions::default();
/// options.eta = f64::NAN;
/// assert_eq!(TncConfig::new(options), Err(ConfigError::NonFiniteOption));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ConfigError {
    /// A scalar option is NaN or infinite.
    #[error("TNC options must be finite")]
    NonFiniteOption,
}

/// Options for [`TncConfig`].
///
/// The fields and defaults follow SciPy 1.16.3's `_minimize_tnc`; negative sentinel values are
/// resolved exactly as `tnc.c` resolves them.
///
/// # Examples
///
/// ```
/// use tsci_optimize::tnc::{TncConfig, TncOptions};
///
/// let mut options = TncOptions::default();
/// options.max_fun = Some(200);
/// let config = TncConfig::new(options)?;
/// assert_eq!(config.options().max_fun, Some(200));
/// # Ok::<(), tsci_optimize::tnc::ConfigError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct TncOptions {
    /// Per-coordinate `(lower, upper)` bounds; `None` means unbounded.
    pub bounds: Option<Vec<(Option<f64>, Option<f64>)>>,
    /// Absolute finite-difference step for the numerical-gradient drivers.
    pub eps: f64,
    /// Optional per-coordinate scale factors.
    pub scale: Option<Vec<f64>>,
    /// Optional per-coordinate offsets.
    pub offset: Option<Vec<f64>>,
    /// Maximum conjugate-gradient Hessian-vector evaluations per iteration; negative uses
    /// `max(1, min(50, n / 2))`.
    pub max_cgit: i32,
    /// Maximum function evaluations; `None` uses `max(100, 10 * n)`.
    pub max_fun: Option<usize>,
    /// Line-search severity; values below 0 or at least 1 use `0.25`.
    pub eta: f64,
    /// Maximum line-search step; values below `10 * sqrt(eps)` use `10.0`.
    pub stepmx: f64,
    /// Relative precision of finite differences; values at or below `eps` use `sqrt(eps)`.
    pub accuracy: f64,
    /// Minimum function value estimate (`minfev` in SciPy).
    pub fmin: f64,
    /// Function-change stopping tolerance; negative uses `accuracy`.
    pub ftol: f64,
    /// Scaled step stopping tolerance; negative uses `sqrt(eps)`.
    pub xtol: f64,
    /// Projected-gradient stopping tolerance (`gtol` in SciPy); negative uses
    /// `1e-2 * sqrt(accuracy)`.
    pub pgtol: f64,
    /// Log10 function-rescale trigger; negative uses `1.3`.
    pub rescale: f64,
}

impl Default for TncOptions {
    fn default() -> Self {
        Self {
            bounds: None,
            eps: 1e-8,
            scale: None,
            offset: None,
            max_cgit: -1,
            max_fun: None,
            eta: -1.0,
            stepmx: 0.0,
            accuracy: 0.0,
            fmin: 0.0,
            ftol: -1.0,
            xtol: -1.0,
            pgtol: -1.0,
            rescale: -1.0,
        }
    }
}

/// Immutable, validated TNC options.
///
/// # Examples
///
/// ```
/// use tsci_optimize::tnc::{TncConfig, TncOptions};
///
/// let config = TncConfig::new(TncOptions::default())?;
/// assert_eq!(config.options().eps, 1e-8);
/// # Ok::<(), tsci_optimize::tnc::ConfigError>(())
/// ```
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TncConfig {
    options: TncOptions,
}

impl TncConfig {
    /// Validates and stores TNC options.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::NonFiniteOption`] when a scalar option is NaN or infinite.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::tnc::{TncConfig, TncOptions};
    ///
    /// let config = TncConfig::new(TncOptions::default())?;
    /// assert_eq!(config.options().max_cgit, -1);
    /// # Ok::<(), tsci_optimize::tnc::ConfigError>(())
    /// ```
    pub fn new(options: TncOptions) -> Result<Self, ConfigError> {
        let scalars = [
            options.eps,
            options.eta,
            options.stepmx,
            options.accuracy,
            options.fmin,
            options.ftol,
            options.xtol,
            options.pgtol,
            options.rescale,
        ];
        if scalars.iter().any(|value| !value.is_finite()) {
            return Err(ConfigError::NonFiniteOption);
        }
        Ok(Self { options })
    }

    /// The validated options.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::tnc::{TncConfig, TncOptions};
    /// let config = TncConfig::new(TncOptions::default())?;
    /// assert_eq!(config.options().max_fun, None);
    /// # Ok::<(), tsci_optimize::tnc::ConfigError>(())
    /// ```
    pub fn options(&self) -> &TncOptions {
        &self.options
    }
}

/// TNC return code, with SciPy's `_tnc.py` numeric meanings and messages.
///
/// # Examples
///
/// ```
/// use tsci_optimize::tnc::ReturnCode;
///
/// assert_eq!(ReturnCode::LocalMinimum.code(), 0);
/// assert_eq!(ReturnCode::LocalMinimum.message(), "Local minimum reached (|pg| ~= 0)");
/// assert!(ReturnCode::LocalMinimum.success());
/// assert!(!ReturnCode::MaxFun.success());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i8)]
pub enum ReturnCode {
    /// Lower bound exceeds upper bound (`-1`).
    Infeasible = -1,
    /// Local minimum reached, `|pg| ~= 0` (`0`).
    LocalMinimum = 0,
    /// Converged, `|f_n - f_(n-1)| ~= 0` (`1`).
    FConverged = 1,
    /// Converged, `|x_n - x_(n-1)| ~= 0` (`2`).
    XConverged = 2,
    /// Maximum number of function evaluations reached (`3`).
    MaxFun = 3,
    /// Linear search failed (`4`).
    LineSearchFailed = 4,
    /// All lower bounds equal the upper bounds (`5`).
    Constant = 5,
    /// Unable to progress (`6`).
    NoProgress = 6,
    /// User requested end of minimization (`7`).
    UserAbort = 7,
}

impl ReturnCode {
    /// SciPy's numeric return code.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::tnc::ReturnCode;
    /// assert_eq!(ReturnCode::FConverged.code(), 1);
    /// ```
    pub const fn code(self) -> i8 {
        self as i8
    }

    /// SciPy's `_tnc.py` `RCSTRINGS` text.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::tnc::ReturnCode;
    /// assert_eq!(ReturnCode::MaxFun.message(), "Max. number of function evaluations reached");
    /// ```
    pub const fn message(self) -> &'static str {
        match self {
            Self::Infeasible => "Infeasible (lower bound > upper bound)",
            Self::LocalMinimum => "Local minimum reached (|pg| ~= 0)",
            Self::FConverged => "Converged (|f_n-f_(n-1)| ~= 0)",
            Self::XConverged => "Converged (|x_n-x_(n-1)| ~= 0)",
            Self::MaxFun => "Max. number of function evaluations reached",
            Self::LineSearchFailed => "Linear search failed",
            Self::Constant => "All lower bounds are equal to the upper bounds",
            Self::NoProgress => "Unable to progress",
            Self::UserAbort => "User requested end of minimization",
        }
    }

    /// Whether SciPy reports `success` (`-1 < rc < 3`).
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::tnc::ReturnCode;
    /// assert!(ReturnCode::XConverged.success());
    /// ```
    pub const fn success(self) -> bool {
        matches!(
            self,
            Self::LocalMinimum | Self::FConverged | Self::XConverged
        )
    }
}

/// The caller's next action in an ask/tell run.
///
/// # Examples
///
/// ```
/// use tsci_optimize::tnc::{Step, TncConfig, TncOptions, TncState};
///
/// let config = TncConfig::new(TncOptions::default())?;
/// let state = TncState::new(&config, &mut (), vec![1.0])?;
/// assert!(matches!(state.ask(), Step::Evaluate { .. }));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Step<'a, V> {
    /// Evaluate the objective and gradient at this point, then pass them to [`TncState::tell`].
    Evaluate {
        /// The point to evaluate, borrowed from the state.
        x: &'a V,
    },
    /// The algorithm has ended with this return code.
    Converged(ReturnCode),
}

/// Why a TNC setup input was rejected.
///
/// # Examples
///
/// ```
/// use tsci_optimize::tnc::{StartError, TncConfig, TncOptions, TncState};
///
/// let mut options = TncOptions::default();
/// options.bounds = Some(vec![(Some(0.0), Some(1.0))]);
/// let config = TncConfig::new(options)?;
/// assert!(matches!(
///     TncState::new(&config, &mut (), vec![1.0, 2.0]),
///     Err(StartError::BoundsDimension { expected: 2, actual: 1 })
/// ));
/// # Ok::<(), tsci_optimize::tnc::ConfigError>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum StartError {
    /// The bounds vector has a different length from `x0`.
    #[error("bounds has {actual} entries, but x0 has {expected} coordinates")]
    BoundsDimension {
        /// Number of coordinates.
        expected: usize,
        /// Number of bound pairs.
        actual: usize,
    },
    /// A bound endpoint is NaN.
    #[error("bound endpoint is NaN at coordinate {index}")]
    InvalidBounds {
        /// Coordinate with an invalid bound.
        index: usize,
    },
    /// The scale vector has a different length from `x0`.
    #[error("scale has {actual} entries, but x0 has {expected} coordinates")]
    ScaleDimension {
        /// Number of coordinates.
        expected: usize,
        /// Number of scale entries.
        actual: usize,
    },
    /// The offset vector has a different length from `x0`.
    #[error("offset has {actual} entries, but x0 has {expected} coordinates")]
    OffsetDimension {
        /// Number of coordinates.
        expected: usize,
        /// Number of offset entries.
        actual: usize,
    },
    /// An evaluation failed: a gradient dimension mismatch or a numerical-gradient failure.
    #[error("evaluation failed")]
    Evaluation,
}

/// Error from answering a TNC evaluation request.
///
/// # Examples
///
/// ```
/// use tsci_optimize::tnc::TellError;
///
/// assert_eq!(
///     TellError::GradientDimensionMismatch { point: 2, gradient: 1 },
///     TellError::GradientDimensionMismatch { point: 2, gradient: 1 },
/// );
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum TellError {
    /// The supplied gradient length differs from the point dimension.
    #[error("gradient has length {gradient}, but the point has length {point}")]
    GradientDimensionMismatch {
        /// Number of point coordinates.
        point: usize,
        /// Number of gradient entries.
        gradient: usize,
    },
}

// ---------------------------------------------------------------------------
// BLAS-1 reference loops matching tnc.c exactly.
// ---------------------------------------------------------------------------

fn ddot(n: usize, dx: &[f64], dy: &[f64]) -> f64 {
    let mut dtemp = 0.0;
    // contraction-kernel-ok: BLAS-1 reference dot matching tnc.c ddot1 for the translation
    for i in 0..n {
        dtemp += dy[i] * dx[i];
    }
    dtemp
}

fn dxpy(n: usize, dx: &[f64], dy: &mut [f64]) {
    // contraction-kernel-ok: BLAS-1 reference axpy matching tnc.c dxpy1 for the translation
    for i in 0..n {
        dy[i] += dx[i];
    }
}

fn daxpy(n: usize, da: f64, dx: &[f64], dy: &mut [f64]) {
    // contraction-kernel-ok: BLAS-1 reference axpy matching tnc.c daxpy1 for the translation
    for i in 0..n {
        dy[i] += da * dx[i];
    }
}

fn dcopy(n: usize, dx: &[f64], dy: &mut [f64]) {
    dy[..n].copy_from_slice(&dx[..n]);
}

fn dneg(n: usize, v: &mut [f64]) {
    for value in v.iter_mut().take(n) {
        *value = -*value;
    }
}

fn dnrm2(n: usize, dx: &[f64]) -> f64 {
    let mut dssq = 1.0;
    let mut dscale = 0.0;
    // contraction-kernel-ok: BLAS-1 reference norm matching tnc.c dnrm21 for the translation
    for &value in dx.iter().take(n) {
        if value != 0.0 {
            let dabsxi = value.abs();
            if dscale < dabsxi {
                let ratio = dscale / dabsxi;
                dssq = 1.0 + dssq * ratio * ratio;
                dscale = dabsxi;
            } else {
                let ratio = dabsxi / dscale;
                dssq += ratio * ratio;
            }
        }
    }
    dscale * dssq.sqrt()
}

fn project(n: usize, x: &mut [f64], pivot: &[i32]) {
    for i in 0..n {
        if pivot[i] != 0 {
            x[i] = 0.0;
        }
    }
}

fn project_constants(n: usize, x: &mut [f64], xscale: &[f64]) {
    for i in 0..n {
        if xscale[i] == 0.0 {
            x[i] = 0.0;
        }
    }
}

fn coercex(n: usize, x: &mut [f64], low: &[f64], up: &[f64]) {
    for i in 0..n {
        if x[i] < low[i] {
            x[i] = low[i];
        } else if x[i] > up[i] {
            x[i] = up[i];
        }
    }
}

fn unscalex(n: usize, x: &mut [f64], xscale: &[f64], xoffset: &[f64]) {
    for i in 0..n {
        x[i] = x[i] * xscale[i] + xoffset[i];
    }
}

fn scalex(n: usize, x: &mut [f64], xscale: &[f64], xoffset: &[f64]) {
    for i in 0..n {
        if xscale[i] > 0.0 {
            x[i] = (x[i] - xoffset[i]) / xscale[i];
        }
    }
}

fn scaleg(n: usize, g: &mut [f64], xscale: &[f64], fscale: f64) {
    for i in 0..n {
        g[i] *= xscale[i] * fscale;
    }
}

fn set_constraints(
    n: usize,
    x: &[f64],
    pivot: &mut [i32],
    xscale: &[f64],
    xoffset: &[f64],
    low: &[f64],
    up: &[f64],
) {
    for i in 0..n {
        if xscale[i] == 0.0 {
            pivot[i] = 2;
        } else if low[i] != f64::NEG_INFINITY
            && (x[i] * xscale[i] + xoffset[i] - low[i] <= DBL_EPSILON * 10.0 * (low[i].abs() + 1.0))
        {
            pivot[i] = -1;
        } else if up[i] != f64::INFINITY
            && (x[i] * xscale[i] + xoffset[i] - up[i] >= DBL_EPSILON * 10.0 * (up[i].abs() + 1.0))
        {
            pivot[i] = 1;
        } else {
            pivot[i] = 0;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn step_max(
    mut step: f64,
    n: usize,
    x: &[f64],
    dir: &[f64],
    pivot: &[i32],
    low: &[f64],
    up: &[f64],
    xscale: &[f64],
    xoffset: &[f64],
) -> f64 {
    for i in 0..n {
        if pivot[i] == 0 && dir[i] != 0.0 {
            if dir[i] < 0.0 {
                let t = (low[i] - xoffset[i]) / xscale[i] - x[i];
                if t > step * dir[i] {
                    step = t / dir[i];
                }
            } else {
                let t = (up[i] - xoffset[i]) / xscale[i] - x[i];
                if t < step * dir[i] {
                    step = t / dir[i];
                }
            }
        }
    }
    step
}

#[allow(clippy::too_many_arguments)]
fn add_constraint(
    n: usize,
    x: &mut [f64],
    p: &[f64],
    pivot: &mut [i32],
    low: &[f64],
    up: &[f64],
    xscale: &[f64],
    xoffset: &[f64],
) -> bool {
    let mut newcon = false;
    for i in 0..n {
        if pivot[i] == 0 && p[i] != 0.0 {
            if p[i] < 0.0 && low[i] != f64::NEG_INFINITY {
                let tol = DBL_EPSILON * 10.0 * (low[i].abs() + 1.0);
                if x[i] * xscale[i] + xoffset[i] - low[i] <= tol {
                    pivot[i] = -1;
                    x[i] = (low[i] - xoffset[i]) / xscale[i];
                    newcon = true;
                }
            } else if up[i] != f64::INFINITY {
                let tol = DBL_EPSILON * 10.0 * (up[i].abs() + 1.0);
                if up[i] - (x[i] * xscale[i] + xoffset[i]) <= tol {
                    pivot[i] = 1;
                    x[i] = (up[i] - xoffset[i]) / xscale[i];
                    newcon = true;
                }
            }
        }
    }
    newcon
}

#[allow(clippy::too_many_arguments)]
fn remove_constraint(
    gtpnew: f64,
    gnorm: f64,
    pgtolfs: f64,
    f: f64,
    f_last_constraint: f64,
    g: &[f64],
    pivot: &mut [i32],
    n: usize,
) -> bool {
    if ((f_last_constraint - f) <= (gtpnew * -0.5)) && (gnorm > pgtolfs) {
        return false;
    }
    let mut imax: i32 = -1;
    let mut cmax = 0.0;
    for i in 0..n {
        if pivot[i] == 2 {
            continue;
        }
        let t = -(pivot[i] as f64) * g[i];
        if t < cmax {
            cmax = t;
            imax = i as i32;
        }
    }
    if imax != -1 {
        pivot[imax as usize] = 0;
        true
    } else {
        false
    }
}

fn initial_step(fnew: f64, fmin: f64, gtp: f64, smax: f64) -> f64 {
    let d = (fnew - fmin).abs();
    let mut alpha = 1.0;
    if d * 2.0 <= -(gtp) && d >= DBL_EPSILON {
        alpha = d * -2.0 / gtp;
    }
    if alpha >= smax {
        alpha = smax;
    }
    alpha
}

fn diagonal_scaling(n: usize, e: &mut [f64], v: &[f64], gv: &[f64], r: &[f64]) {
    let vr = 1.0 / ddot(n, v, r);
    let vgv = 1.0 / ddot(n, v, gv);
    for i in 0..n {
        e[i] += -r[i] * r[i] * vr + gv[i] * gv[i] * vgv;
        if e[i] <= 1e-6 {
            e[i] = 1.0;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn ssbfgs(
    n: usize,
    gamma: f64,
    sj: &[f64],
    hjv: &[f64],
    hjyj: &[f64],
    yjsj: f64,
    yjhyj: f64,
    vsj: f64,
    vhyj: f64,
) -> Vec<f64> {
    let (delta, beta) = if yjsj == 0.0 {
        (0.0, 0.0)
    } else {
        (
            (gamma * yjhyj / yjsj + 1.0) * vsj / yjsj - gamma * vhyj / yjsj,
            -gamma * vsj / yjsj,
        )
    };
    let mut out = vec![0.0; n];
    for i in 0..n {
        out[i] = gamma * hjv[i] + delta * sj[i] + beta * hjyj[i];
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn init_preconditioner(
    diagb: &[f64],
    emat: &mut [f64],
    n: usize,
    lreset: bool,
    mut yksk: f64,
    mut yrsr: f64,
    sk: &[f64],
    yk: &[f64],
    sr: &[f64],
    yr: &[f64],
    upd1: bool,
) {
    if upd1 {
        dcopy(n, diagb, emat);
        return;
    }
    let mut bsk = vec![0.0; n];
    if lreset {
        for i in 0..n {
            bsk[i] = diagb[i] * sk[i];
        }
        let mut sds = ddot(n, sk, &bsk);
        if yksk == 0.0 {
            yksk = 1.0;
        }
        if sds == 0.0 {
            sds = 1.0;
        }
        for i in 0..n {
            let td = diagb[i];
            emat[i] = td - td * td * sk[i] * sk[i] / sds + yk[i] * yk[i] / yksk;
        }
    } else {
        for i in 0..n {
            bsk[i] = diagb[i] * sr[i];
        }
        let mut sds = ddot(n, sr, &bsk);
        let srds = ddot(n, sk, &bsk);
        let yrsk = ddot(n, yr, sk);
        if yrsr == 0.0 {
            yrsr = 1.0;
        }
        if sds == 0.0 {
            sds = 1.0;
        }
        for i in 0..n {
            let td = diagb[i];
            bsk[i] = td * sk[i] - bsk[i] * srds / sds + yr[i] * yrsk / yrsr;
            emat[i] = td - td * td * sr[i] * sr[i] / sds + yr[i] * yr[i] / yrsr;
        }
        sds = ddot(n, sk, &bsk);
        if yksk == 0.0 {
            yksk = 1.0;
        }
        if sds == 0.0 {
            sds = 1.0;
        }
        for i in 0..n {
            emat[i] -= bsk[i] * bsk[i] / sds + yk[i] * yk[i] / yksk;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn msolve(
    n: usize,
    g: &[f64],
    y: &mut [f64],
    sk: &[f64],
    yk: &[f64],
    diagb: &[f64],
    sr: &[f64],
    yr: &[f64],
    upd1: bool,
    yksk: f64,
    yrsr: f64,
    lreset: bool,
) {
    if upd1 {
        for i in 0..n {
            y[i] = g[i] / diagb[i];
        }
        return;
    }
    let gsk = ddot(n, g, sk);
    let mut hg = vec![0.0; n];
    let mut hyr = vec![0.0; n];
    let mut hyk = vec![0.0; n];
    if lreset {
        for i in 0..n {
            let rdiagb = 1.0 / diagb[i];
            hg[i] = g[i] * rdiagb;
            hyk[i] = yk[i] * rdiagb;
        }
        let ykhyk = ddot(n, yk, &hyk);
        let ghyk = ddot(n, g, &hyk);
        let out = ssbfgs(n, 1.0, sk, &hg, &hyk, yksk, ykhyk, gsk, ghyk);
        y.copy_from_slice(&out);
    } else {
        for i in 0..n {
            let rdiagb = 1.0 / diagb[i];
            hg[i] = g[i] * rdiagb;
            hyk[i] = yk[i] * rdiagb;
            hyr[i] = yr[i] * rdiagb;
        }
        let gsr = ddot(n, g, sr);
        let ghyr = ddot(n, g, &hyr);
        let yrhyr = ddot(n, yr, &hyr);
        hg = ssbfgs(n, 1.0, sr, &hg, &hyr, yrsr, yrhyr, gsr, ghyr);
        let yksr = ddot(n, yk, sr);
        let ykhyr = ddot(n, yk, &hyr);
        hyk = ssbfgs(n, 1.0, sr, &hyk, &hyr, yrsr, yrhyr, yksr, ykhyr);
        let ykhyk = ddot(n, &hyk, yk);
        let ghyk = ddot(n, &hyk, g);
        let out = ssbfgs(n, 1.0, sk, &hg, &hyk, yksk, ykhyk, gsk, ghyk);
        y.copy_from_slice(&out);
    }
}

// ---------------------------------------------------------------------------
// Gill–Murray line search (getptc)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GetptcRc {
    Ok,
    Eval,
    Einval,
    Fail,
}

struct Getptc {
    reltol: f64,
    abstol: f64,
    tnytol: f64,
    fpresn: f64,
    xbnd: f64,
    u: f64,
    fu: f64,
    gu: f64,
    xmin: f64,
    fmin: f64,
    gmin: f64,
    xw: f64,
    fw: f64,
    gw: f64,
    a: f64,
    b: f64,
    oldf: f64,
    b1: f64,
    scxbnd: f64,
    e: f64,
    step: f64,
    factor: f64,
    braktd: bool,
    gtest1: f64,
    gtest2: f64,
    tol: f64,
    big: f64,
    rtsmll: f64,
}

#[allow(clippy::too_many_arguments)]
impl Getptc {
    fn init(
        reltol: f64,
        abstol: f64,
        tnytol: f64,
        eta: f64,
        rmu: f64,
        xbnd: f64,
        u: f64,
        fu: f64,
        gu: f64,
        fpresn: f64,
        big: f64,
        rtsmll: f64,
    ) -> (Self, GetptcRc) {
        let mut state = Self {
            reltol,
            abstol,
            tnytol,
            fpresn,
            xbnd,
            u,
            fu,
            gu,
            xmin: 0.0,
            fmin: fu,
            gmin: gu,
            xw: 0.0,
            fw: fu,
            gw: gu,
            a: 0.0,
            b: 0.0,
            oldf: fu,
            b1: 0.0,
            scxbnd: 0.0,
            e: 0.0,
            step: u,
            factor: 5.0,
            braktd: false,
            gtest1: 0.0,
            gtest2: 0.0,
            tol: 0.0,
            big,
            rtsmll,
        };
        if state.u <= 0.0 || xbnd <= tnytol || state.gu > 0.0 {
            return (state, GetptcRc::Einval);
        }
        if xbnd < state.abstol {
            state.abstol = xbnd;
        }
        state.tol = state.abstol;
        state.a = 0.0;
        state.xw = 0.0;
        state.xmin = 0.0;
        state.oldf = state.fu;
        state.fmin = state.fu;
        state.fw = state.fu;
        state.gw = state.gu;
        state.gmin = state.gu;
        state.step = state.u;
        state.factor = 5.0;
        state.braktd = false;
        state.scxbnd = xbnd;
        state.b = state.scxbnd + state.reltol * state.scxbnd.abs() + state.abstol;
        state.e = state.b + state.b;
        state.b1 = state.b;
        state.gtest1 = -rmu * state.gu;
        state.gtest2 = -eta * state.gu;
        if state.step >= state.scxbnd {
            state.step = state.scxbnd;
            state.scxbnd -= (state.reltol * xbnd.abs() + state.abstol) / (1.0 + state.reltol);
        }
        state.u = state.step;
        if state.step.abs() < state.tol && state.step < 0.0 {
            state.u = -state.tol;
        }
        if state.step.abs() < state.tol && state.step >= 0.0 {
            state.u = state.tol;
        }
        (state, GetptcRc::Eval)
    }

    fn iterate(&mut self) -> GetptcRc {
        if self.fu <= self.fmin {
            let chordu = self.oldf - (self.xmin + self.u) * self.gtest1;
            if self.fu > chordu {
                let chordm = self.oldf - self.xmin * self.gtest1;
                self.gu = -self.gmin;
                let mut denom = chordm - self.fmin;
                if denom.abs() < 1e-15 {
                    denom = 1e-15;
                    if chordm - self.fmin < 0.0 {
                        denom = -denom;
                    }
                }
                if self.xmin != 0.0 {
                    self.gu = self.gmin * (chordu - self.fu) / denom;
                }
                self.fu = 0.5 * self.u * (self.gmin + self.gu) + self.fmin;
                if self.fu < self.fmin {
                    self.fu = self.fmin;
                }
            } else {
                self.fw = self.fmin;
                self.fmin = self.fu;
                self.gw = self.gmin;
                self.gmin = self.gu;
                self.xmin += self.u;
                self.a -= self.u;
                self.b -= self.u;
                self.xw = -self.u;
                self.scxbnd -= self.u;
                if self.gu <= 0.0 {
                    self.a = 0.0;
                } else {
                    self.b = 0.0;
                    self.braktd = true;
                }
                self.tol = self.xmin.abs() * self.reltol + self.abstol;
                return self.convergence_check();
            }
        }
        if self.u < 0.0 {
            self.a = self.u;
        } else {
            self.b = self.u;
            self.braktd = true;
        }
        self.xw = self.u;
        self.fw = self.fu;
        self.gw = self.gu;
        self.convergence_check()
    }

    fn convergence_check(&mut self) -> GetptcRc {
        let mut twotol = self.tol + self.tol;
        let xmidpt = 0.5 * (self.a + self.b);
        let convrg = (xmidpt.abs() <= twotol - 0.5 * (self.b - self.a))
            || (self.gmin.abs() <= self.gtest2
                && self.fmin < self.oldf
                && ((self.xmin - self.xbnd).abs() > self.tol || !self.braktd));
        if convrg {
            if self.xmin != 0.0 {
                return GetptcRc::Ok;
            }
            if (self.oldf - self.fw).abs() <= self.fpresn {
                return GetptcRc::Fail;
            }
            self.tol *= 0.1;
            if self.tol < self.tnytol {
                return GetptcRc::Fail;
            }
            self.reltol *= 0.1;
            self.abstol *= 0.1;
            twotol *= 0.1;
        }

        let mut r = 0.0;
        let mut q = 0.0;
        let mut s = 0.0;
        let mut minimum_found = false;
        if self.e.abs() > self.tol {
            r = 3.0 * (self.fmin - self.fw) / self.xw + self.gmin + self.gw;
            let absr = r.abs();
            q = absr;
            if self.gw != 0.0 && self.gmin != 0.0 {
                let abgw = self.gw.abs();
                let abgmin = self.gmin.abs();
                s = abgmin.sqrt() * abgw.sqrt();
                if (self.gw / abgw) * self.gmin > 0.0 {
                    if r >= s || r <= -s {
                        q = (r + s).abs().sqrt() * (r - s).abs().sqrt();
                    } else {
                        r = 0.0;
                        q = 0.0;
                        minimum_found = true;
                    }
                } else {
                    let mut sumsq = 1.0;
                    let mut p = 0.0;
                    let scale = if absr >= s {
                        if absr > self.rtsmll {
                            p = absr * self.rtsmll;
                        }
                        if s >= p {
                            let value = s / absr;
                            sumsq = 1.0 + value * value;
                        }
                        absr
                    } else {
                        if s > self.rtsmll {
                            p = s * self.rtsmll;
                        }
                        if absr >= p {
                            let value = absr / s;
                            sumsq = 1.0 + value * value;
                        }
                        s
                    };
                    sumsq = sumsq.sqrt();
                    q = self.big;
                    if scale < self.big / sumsq {
                        q = scale * sumsq;
                    }
                }
            }
            if !minimum_found {
                if self.xw < 0.0 {
                    q = -q;
                }
                s = self.xw * (self.gmin - r - q);
                q = self.gw - self.gmin + q + q;
                if q > 0.0 {
                    s = -s;
                }
                if q <= 0.0 {
                    q = -q;
                }
                r = self.e;
                if self.b1 != self.step || self.braktd {
                    self.e = self.step;
                }
            }
        }

        let mut a1 = self.a;
        self.b1 = self.b;
        self.step = xmidpt;
        if (!self.braktd) || ((self.a == 0.0 && self.xw < 0.0) || (self.b == 0.0 && self.xw > 0.0))
        {
            if self.braktd {
                let d1 = self.xw;
                let mut d2 = self.a;
                if self.a == 0.0 {
                    d2 = self.b;
                }
                self.u = -d1 / d2;
                self.step = 5.0 * d2 * (0.1 + 1.0 / self.u) / 11.0;
                if self.u < 1.0 {
                    self.step = 0.5 * d2 * self.u.sqrt();
                }
            } else {
                self.step = -self.factor * self.xw;
                if self.step > self.scxbnd {
                    self.step = self.scxbnd;
                }
                if self.step != self.scxbnd {
                    self.factor *= 5.0;
                }
            }
            if self.step <= 0.0 {
                a1 = self.step;
            }
            if self.step > 0.0 {
                self.b1 = self.step;
            }
        }

        if s.abs() <= (0.5 * q * r).abs() || s <= q * a1 || s >= q * self.b1 {
            self.e = self.b - self.a;
        } else {
            self.step = s / q;
            if self.step - self.a < twotol || self.b - self.step < twotol {
                if xmidpt <= 0.0 {
                    self.step = -self.tol;
                } else {
                    self.step = self.tol;
                }
            }
        }

        if self.step >= self.scxbnd {
            self.step = self.scxbnd;
            self.scxbnd -= (self.reltol * self.xbnd.abs() + self.abstol) / (1.0 + self.reltol);
        }
        self.u = self.step;
        if self.step.abs() < self.tol && self.step < 0.0 {
            self.u = -self.tol;
        }
        if self.step.abs() < self.tol && self.step >= 0.0 {
            self.u = self.tol;
        }
        GetptcRc::Eval
    }
}

// ---------------------------------------------------------------------------
// Main TNC core translation
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LsRc {
    Ok,
    MaxFun,
    Fail,
}

enum CoreAction {
    Request(Vec<f64>),
    Done(ReturnCode),
}

enum DirOutcome {
    Request(Vec<f64>),
    Done,
}

struct Direction {
    r: Vec<f64>,
    zk: Vec<f64>,
    v: Vec<f64>,
    emat: Vec<f64>,
    gv: Vec<f64>,
    k: usize,
    max_cgit: usize,
    rhsnrm: f64,
    tol: f64,
    qold: f64,
    rzold: f64,
    rz: f64,
    delta: f64,
}

impl Direction {
    fn start(core: &mut Core) -> (Self, DirOutcome) {
        let n = core.n;
        let max_cgit = core.max_cgit as usize;
        let mut emat = vec![0.0; n];
        init_preconditioner(
            &core.diagb,
            &mut emat,
            n,
            core.lreset,
            core.yksk,
            core.yrsr,
            &core.sk,
            &core.yk,
            &core.sr,
            &core.yr,
            core.upd1,
        );
        let mut r = vec![0.0; n];
        let mut v = vec![0.0; n];
        for i in 0..n {
            r[i] = -core.g[i];
            v[i] = 0.0;
            core.pk[i] = 0.0;
        }
        let mut dir = Self {
            r,
            zk: vec![0.0; n],
            v,
            emat,
            gv: vec![0.0; n],
            k: 0,
            max_cgit,
            rhsnrm: core.gnorm,
            tol: 1e-12,
            qold: 0.0,
            rzold: 0.0,
            rz: 0.0,
            delta: 0.0,
        };
        let outcome = dir.advance(core);
        (dir, outcome)
    }

    fn finish(&mut self, core: &mut Core) {
        let n = core.n;
        dcopy(n, &self.emat, &mut core.diagb);
    }

    fn advance(&mut self, core: &mut Core) -> DirOutcome {
        let n = core.n;
        {
            project(n, &mut self.r, &core.pivot);
            msolve(
                n,
                &self.r,
                &mut self.zk,
                &core.sk,
                &core.yk,
                &core.diagb,
                &core.sr,
                &core.yr,
                core.upd1,
                core.yksk,
                core.yrsr,
                core.lreset,
            );
            project(n, &mut self.zk, &core.pivot);
            self.rz = ddot(n, &self.r, &self.zk);
            if self.rz / self.rhsnrm < self.tol || core.nfeval >= core.max_nfeval.saturating_sub(1)
            {
                if self.k == 0 {
                    dcopy(n, &core.g, &mut core.pk);
                    dneg(n, &mut core.pk);
                    project(n, &mut core.pk, &core.pivot);
                }
                self.finish(core);
                return DirOutcome::Done;
            }
            let beta = if self.k == 0 {
                0.0
            } else {
                self.rz / self.rzold
            };
            for i in 0..n {
                self.v[i] = self.zk[i] + beta * self.v[i];
            }
            project(n, &mut self.v, &core.pivot);
            self.delta = core.accuracy * (core.xnorm + 1.0);
            let mut xv = vec![0.0; n];
            for i in 0..n {
                xv[i] = core.x[i] + self.delta * self.v[i];
            }
            unscalex(n, &mut xv, &core.xscale, &core.xoffset);
            coercex(n, &mut xv, &core.low, &core.up);
            DirOutcome::Request(xv)
        }
    }

    fn resume(&mut self, core: &mut Core, grad_user: &[f64]) -> DirOutcome {
        let n = core.n;
        dcopy(n, grad_user, &mut self.gv);
        scaleg(n, &mut self.gv, &core.xscale, core.fscale);
        let dinv = 1.0 / self.delta;
        for i in 0..n {
            self.gv[i] = (self.gv[i] - core.g[i]) * dinv;
        }
        project_constants(n, &mut self.gv, &core.xscale);
        project(n, &mut self.gv, &core.pivot);
        let vgv = ddot(n, &self.v, &self.gv);
        if vgv / self.rhsnrm < self.tol {
            if self.k == 0 {
                msolve(
                    n,
                    &core.g,
                    &mut core.pk,
                    &core.sk,
                    &core.yk,
                    &core.diagb,
                    &core.sr,
                    &core.yr,
                    core.upd1,
                    core.yksk,
                    core.yrsr,
                    core.lreset,
                );
                dneg(n, &mut core.pk);
                project(n, &mut core.pk, &core.pivot);
            }
            self.finish(core);
            return DirOutcome::Done;
        }
        diagonal_scaling(n, &mut self.emat, &self.v, &self.gv, &self.r);
        let alpha = self.rz / vgv;
        daxpy(n, alpha, &self.v, &mut core.pk);
        daxpy(n, -alpha, &self.gv, &mut self.r);
        let gtp = ddot(n, &core.pk, &core.g);
        let pr = ddot(n, &self.r, &core.pk);
        let qnew = (gtp + pr) * 0.5;
        let qtest = (self.k + 1) as f64 * (1.0 - self.qold / qnew);
        if qtest <= 0.5 {
            self.finish(core);
            return DirOutcome::Done;
        }
        if gtp > 0.0 {
            daxpy(n, -alpha, &self.v, &mut core.pk);
            self.finish(core);
            return DirOutcome::Done;
        }
        self.qold = qnew;
        self.rzold = self.rz;
        self.k += 1;
        if self.k >= self.max_cgit {
            self.finish(core);
            return DirOutcome::Done;
        }
        self.advance(core)
    }
}

struct LineSearch {
    p: Vec<f64>,
    temp: Vec<f64>,
    tempgfull: Vec<f64>,
    newgfull: Vec<f64>,
    getptc: Getptc,
    max_lsit: usize,
    itcnt: usize,
    ualpha: f64,
}

enum LsOutcome {
    Request(Vec<f64>),
    Done(LsRc),
}

impl LineSearch {
    fn start(core: &mut Core, alpha: f64, p: Vec<f64>, xbnd: f64) -> (Self, LsOutcome) {
        let n = core.n;
        let mut temp = vec![0.0; n];
        dcopy(n, &core.gfull, &mut temp);
        scaleg(n, &mut temp, &core.xscale, core.fscale);
        let gu = ddot(n, &temp, &p);
        let mut temp_x = vec![0.0; n];
        dcopy(n, &core.x, &mut temp_x);
        project(n, &mut temp_x, &core.pivot);
        let xnorm = dnrm2(n, &temp_x);
        let rteps = DBL_EPSILON.sqrt();
        let pe = dnrm2(n, &p) + DBL_EPSILON;
        let reltol = rteps * (xnorm + 1.0) / pe;
        let abstol = -DBL_EPSILON * (1.0 + core.f.abs()) / (gu - DBL_EPSILON);
        let tnytol = DBL_EPSILON * (xnorm + 1.0) / pe;
        let rtsmll = DBL_EPSILON;
        let big = 1.0 / (DBL_EPSILON * DBL_EPSILON);
        let fpresn = core.ftol;
        let u = alpha;
        let fu = core.f;
        let rmu = 1e-4;
        let (getptc, itest) = Getptc::init(
            reltol, abstol, tnytol, core.eta, rmu, xbnd, u, fu, gu, fpresn, big, rtsmll,
        );
        let mut line = Self {
            p,
            temp,
            tempgfull: vec![0.0; n],
            newgfull: vec![0.0; n],
            getptc,
            max_lsit: 64,
            itcnt: 0,
            ualpha: 0.0,
        };
        let outcome = match itest {
            GetptcRc::Eval => line.next_request(core),
            other => line.finish(core, other),
        };
        (line, outcome)
    }

    fn next_request(&mut self, core: &mut Core) -> LsOutcome {
        self.itcnt += 1;
        if self.itcnt > self.max_lsit || core.nfeval >= core.max_nfeval {
            let rc = if self.itcnt > self.max_lsit {
                LsRc::Fail
            } else {
                LsRc::MaxFun
            };
            self.finalize(core, rc);
            return LsOutcome::Done(rc);
        }
        let n = core.n;
        self.ualpha = self.getptc.xmin + self.getptc.u;
        for i in 0..n {
            self.temp[i] = core.x[i] + self.ualpha * self.p[i];
        }
        let mut point = self.temp.clone();
        unscalex(n, &mut point, &core.xscale, &core.xoffset);
        coercex(n, &mut point, &core.low, &core.up);
        LsOutcome::Request(point)
    }

    fn resume(&mut self, core: &mut Core, fu_user: f64, grad_user: &[f64]) -> LsOutcome {
        let n = core.n;
        dcopy(n, grad_user, &mut self.tempgfull);
        let fu = fu_user * core.fscale;
        dcopy(n, &self.tempgfull, &mut self.temp);
        scaleg(n, &mut self.temp, &core.xscale, core.fscale);
        let gu = ddot(n, &self.temp, &self.p);
        self.getptc.fu = fu;
        self.getptc.gu = gu;
        let itest = self.getptc.iterate();
        if self.getptc.xmin == self.ualpha {
            dcopy(n, &self.tempgfull, &mut self.newgfull);
        }
        match itest {
            GetptcRc::Eval => self.next_request(core),
            other => self.finish(core, other),
        }
    }

    fn finish(&mut self, core: &mut Core, itest: GetptcRc) -> LsOutcome {
        let rc = if itest == GetptcRc::Ok {
            LsRc::Ok
        } else {
            LsRc::Fail
        };
        self.finalize(core, rc);
        LsOutcome::Done(rc)
    }

    fn finalize(&mut self, core: &mut Core, rc: LsRc) {
        let n = core.n;
        core.alpha = self.getptc.xmin;
        if rc == LsRc::Ok {
            core.f = self.getptc.fmin;
            daxpy(n, self.getptc.xmin, &self.p, &mut core.x);
            dcopy(n, &self.newgfull, &mut core.gfull);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    NeedInitial,
    MainTop,
    WaitDirection,
    AfterDirection,
    WaitLine,
    AfterLine,
    Done,
}

struct Core {
    n: usize,
    low: Vec<f64>,
    up: Vec<f64>,
    xscale: Vec<f64>,
    xoffset: Vec<f64>,
    input_scale: Option<Vec<f64>>,
    input_offset: Option<Vec<f64>>,
    fscale: f64,
    x: Vec<f64>,
    f: f64,
    gfull: Vec<f64>,
    nfeval: usize,
    niter: usize,
    max_cgit: i32,
    max_nfeval: usize,
    eta: f64,
    stepmx: f64,
    accuracy: f64,
    fmin: f64,
    ftol: f64,
    xtol: f64,
    pgtol: f64,
    rescale: f64,
    f_last_reset: f64,
    difnew: f64,
    epsred: f64,
    oldgtp: f64,
    difold: f64,
    oldf: f64,
    xnorm: f64,
    gnorm: f64,
    ustpmax: f64,
    f_last_constraint: f64,
    spe: f64,
    yrsr: f64,
    yksk: f64,
    alpha: f64,
    icycle: i32,
    lreset: bool,
    newcon: bool,
    upd1: bool,
    remcon: bool,
    oldnfeval: usize,
    oldg: Vec<f64>,
    g: Vec<f64>,
    temp: Vec<f64>,
    diagb: Vec<f64>,
    pk: Vec<f64>,
    sk: Vec<f64>,
    yk: Vec<f64>,
    sr: Vec<f64>,
    yr: Vec<f64>,
    pivot: Vec<i32>,
    stage: Stage,
    direction: Option<Direction>,
    line: Option<LineSearch>,
    started_minimize: bool,
    finished_x: Vec<f64>,
}

impl Core {
    fn new(config: &TncConfig, x0: &[f64]) -> Result<Self, StartError> {
        let n = x0.len();
        let options = config.options();
        validate_start(options, n)?;
        let (low, up) = match &options.bounds {
            Some(bounds) => bounds
                .iter()
                .map(|&(lower, upper)| {
                    (
                        lower.unwrap_or(f64::NEG_INFINITY),
                        upper.unwrap_or(f64::INFINITY),
                    )
                })
                .unzip(),
            None => (vec![f64::NEG_INFINITY; n], vec![f64::INFINITY; n]),
        };
        let rteps = DBL_EPSILON.sqrt();
        let stepmx = if options.stepmx < rteps * 10.0 {
            10.0
        } else {
            options.stepmx
        };
        let eta = if options.eta < 0.0 || options.eta >= 1.0 {
            0.25
        } else {
            options.eta
        };
        let rescale = if options.rescale < 0.0 {
            1.3
        } else {
            options.rescale
        };
        let mut max_cgit = options.max_cgit;
        if max_cgit < 0 {
            max_cgit = ((n / 2) as i32).clamp(1, 50);
        }
        if max_cgit > n as i32 {
            max_cgit = n as i32;
        }
        let accuracy = if options.accuracy <= DBL_EPSILON {
            rteps
        } else {
            options.accuracy
        };
        let ftol = if options.ftol < 0.0 {
            accuracy
        } else {
            options.ftol
        };
        let pgtol = if options.pgtol < 0.0 {
            1e-2 * accuracy.sqrt()
        } else {
            options.pgtol
        };
        let xtol = if options.xtol < 0.0 {
            rteps
        } else {
            options.xtol
        };
        let max_nfeval = options.max_fun.unwrap_or_else(|| 100usize.max(10 * n));
        Ok(Self {
            n,
            low,
            up,
            xscale: vec![0.0; n],
            xoffset: vec![0.0; n],
            input_scale: options.scale.clone(),
            input_offset: options.offset.clone(),
            fscale: 1.0,
            x: x0.to_vec(),
            f: 0.0,
            gfull: vec![0.0; n],
            nfeval: 0,
            niter: 0,
            max_cgit,
            max_nfeval,
            eta,
            stepmx,
            accuracy,
            fmin: options.fmin,
            ftol,
            xtol,
            pgtol,
            rescale,
            f_last_reset: 0.0,
            difnew: 0.0,
            epsred: 0.05,
            oldgtp: 0.0,
            difold: 0.0,
            oldf: 0.0,
            xnorm: 0.0,
            gnorm: 0.0,
            ustpmax: 0.0,
            f_last_constraint: 0.0,
            spe: 0.0,
            yrsr: 0.0,
            yksk: 0.0,
            alpha: 0.0,
            icycle: n as i32 - 1,
            lreset: false,
            newcon: true,
            upd1: true,
            remcon: false,
            oldnfeval: 0,
            oldg: vec![0.0; n],
            g: vec![0.0; n],
            temp: vec![0.0; n],
            diagb: vec![0.0; n],
            pk: vec![0.0; n],
            sk: vec![0.0; n],
            yk: vec![0.0; n],
            sr: vec![0.0; n],
            yr: vec![0.0; n],
            pivot: vec![0; n],
            stage: Stage::NeedInitial,
            direction: None,
            line: None,
            started_minimize: false,
            finished_x: Vec::new(),
        })
    }

    fn begin(&mut self) -> CoreAction {
        if self.n == 0 {
            self.stage = Stage::Done;
            self.finished_x = self.x.clone();
            return CoreAction::Done(ReturnCode::Constant);
        }
        for i in 0..self.n {
            if self.low[i] > self.up[i] {
                self.stage = Stage::Done;
                self.finished_x = self.x.clone();
                return CoreAction::Done(ReturnCode::Infeasible);
            }
        }
        coercex(self.n, &mut self.x, &self.low, &self.up);
        if self.max_nfeval < 1 {
            self.stage = Stage::Done;
            self.finished_x = self.x.clone();
            return CoreAction::Done(ReturnCode::MaxFun);
        }
        self.stage = Stage::NeedInitial;
        CoreAction::Request(self.x.clone())
    }

    fn resume(&mut self, f_user: f64, grad_user: &[f64]) -> CoreAction {
        if self.stage == Stage::Done {
            return CoreAction::Done(ReturnCode::LocalMinimum);
        }
        self.nfeval += 1;
        let n = self.n;
        match self.stage {
            Stage::NeedInitial => {
                self.f = f_user;
                dcopy(n, grad_user, &mut self.gfull);
                let mut nc = 0usize;
                for i in 0..n {
                    let scaled_zero = self
                        .input_scale
                        .as_ref()
                        .is_some_and(|scale| scale[i] == 0.0);
                    if self.low[i] == self.up[i] || scaled_zero {
                        nc += 1;
                    }
                }
                if nc == n {
                    self.stage = Stage::Done;
                    self.finished_x = self.x.clone();
                    return CoreAction::Done(ReturnCode::Constant);
                }
                for i in 0..n {
                    if let Some(scale) = &self.input_scale {
                        self.xscale[i] = scale[i].abs();
                        if self.xscale[i] == 0.0 {
                            self.xoffset[i] = self.x[i];
                            self.low[i] = self.x[i];
                            self.up[i] = self.x[i];
                        }
                    } else if self.low[i] != f64::NEG_INFINITY && self.up[i] != f64::INFINITY {
                        self.xscale[i] = self.up[i] - self.low[i];
                        self.xoffset[i] = (self.up[i] + self.low[i]) * 0.5;
                    } else {
                        self.xscale[i] = 1.0 + self.x[i].abs();
                        self.xoffset[i] = self.x[i];
                    }
                    if let Some(offset) = &self.input_offset {
                        self.xoffset[i] = offset[i];
                    }
                }
                self.fscale = 1.0;
                scalex(n, &mut self.x, &self.xscale, &self.xoffset);
                self.f *= self.fscale;
                set_constraints(
                    n,
                    &self.x,
                    &mut self.pivot,
                    &self.xscale,
                    &self.xoffset,
                    &self.low,
                    &self.up,
                );
                dcopy(n, &self.gfull, &mut self.g);
                scaleg(n, &mut self.g, &self.xscale, self.fscale);
                for i in 0..n {
                    if -(self.pivot[i] as f64) * self.g[i] < 0.0 {
                        self.pivot[i] = 0;
                    }
                }
                project(n, &mut self.g, &self.pivot);
                self.gnorm = dnrm2(n, &self.g);
                self.f_last_constraint = self.f;
                self.f_last_reset = self.f;
                self.diagb.fill(1.0);
                self.started_minimize = true;
                self.stage = Stage::MainTop;
                self.advance()
            }
            Stage::WaitDirection => {
                let Some(mut dir) = self.direction.take() else {
                    self.finish(ReturnCode::LocalMinimum);
                    return CoreAction::Done(ReturnCode::LocalMinimum);
                };
                let outcome = dir.resume(self, grad_user);
                match outcome {
                    DirOutcome::Request(point) => {
                        self.direction = Some(dir);
                        CoreAction::Request(point)
                    }
                    DirOutcome::Done => {
                        self.direction = None;
                        self.stage = Stage::AfterDirection;
                        self.advance()
                    }
                }
            }
            Stage::WaitLine => {
                let Some(mut line) = self.line.take() else {
                    self.finish(ReturnCode::LineSearchFailed);
                    return CoreAction::Done(ReturnCode::LineSearchFailed);
                };
                let outcome = line.resume(self, f_user, grad_user);
                match outcome {
                    LsOutcome::Request(point) => {
                        self.line = Some(line);
                        CoreAction::Request(point)
                    }
                    LsOutcome::Done(rc) => {
                        self.line = None;
                        self.after_line(rc)
                    }
                }
            }
            Stage::MainTop | Stage::AfterDirection | Stage::AfterLine | Stage::Done => {
                self.advance()
            }
        }
    }

    fn advance(&mut self) -> CoreAction {
        let n = self.n;
        loop {
            match self.stage {
                Stage::MainTop => {
                    if dnrm2(n, &self.g) <= self.pgtol * self.fscale {
                        dcopy(n, &self.gfull, &mut self.g);
                        project(n, &mut self.g, &self.pivot);
                        return self.finish(ReturnCode::LocalMinimum);
                    }
                    if self.nfeval >= self.max_nfeval {
                        return self.finish(ReturnCode::MaxFun);
                    }
                    let newscale = dnrm2(n, &self.g);
                    if newscale > DBL_EPSILON && newscale.log10().abs() > self.rescale {
                        let ns = 1.0 / newscale;
                        self.f *= ns;
                        self.fscale *= ns;
                        self.gnorm *= ns;
                        self.f_last_constraint *= ns;
                        self.f_last_reset *= ns;
                        self.difnew *= ns;
                        for value in &mut self.g {
                            *value *= ns;
                        }
                        self.diagb.fill(1.0);
                        self.upd1 = true;
                        self.icycle = n as i32 - 1;
                        self.newcon = true;
                    }
                    dcopy(n, &self.x, &mut self.temp);
                    project(n, &mut self.temp, &self.pivot);
                    self.xnorm = dnrm2(n, &self.temp);
                    self.oldnfeval = self.nfeval;
                    if self.max_cgit == 0 {
                        dcopy(n, &self.g, &mut self.pk);
                        dneg(n, &mut self.pk);
                        project(n, &mut self.pk, &self.pivot);
                        self.stage = Stage::AfterDirection;
                        continue;
                    }
                    let (dir, outcome) = Direction::start(self);
                    match outcome {
                        DirOutcome::Request(point) => {
                            self.direction = Some(dir);
                            self.stage = Stage::WaitDirection;
                            return CoreAction::Request(point);
                        }
                        DirOutcome::Done => {
                            self.direction = None;
                            self.stage = Stage::AfterDirection;
                            continue;
                        }
                    }
                }
                Stage::AfterDirection => {
                    if !self.newcon {
                        if !self.lreset {
                            dxpy(n, &self.sr, &mut self.sk);
                            dxpy(n, &self.yr, &mut self.yk);
                            self.icycle += 1;
                        } else {
                            dcopy(n, &self.sk, &mut self.sr);
                            dcopy(n, &self.yk, &mut self.yr);
                            self.f_last_reset = self.f;
                            self.icycle = 1;
                        }
                    }
                    dcopy(n, &self.g, &mut self.oldg);
                    self.oldf = self.f;
                    self.oldgtp = ddot(n, &self.pk, &self.g);
                    self.ustpmax = self.stepmx / (dnrm2(n, &self.pk) + DBL_EPSILON);
                    self.spe = step_max(
                        self.ustpmax,
                        n,
                        &self.x,
                        &self.pk,
                        &self.pivot,
                        &self.low,
                        &self.up,
                        &self.xscale,
                        &self.xoffset,
                    );
                    if self.spe > 0.0 {
                        self.alpha =
                            initial_step(self.f, self.fmin / self.fscale, self.oldgtp, self.spe);
                        let p = self.pk.clone();
                        let (line, outcome) = LineSearch::start(self, self.alpha, p, self.spe);
                        match outcome {
                            LsOutcome::Request(point) => {
                                self.line = Some(line);
                                self.stage = Stage::WaitLine;
                                return CoreAction::Request(point);
                            }
                            LsOutcome::Done(rc) => {
                                self.line = None;
                                self.stage = Stage::AfterLine;
                                return self.after_line(rc);
                            }
                        }
                    } else {
                        self.newcon = true;
                        self.stage = Stage::AfterLine;
                        continue;
                    }
                }
                Stage::AfterLine => {
                    return self.after_line(LsRc::Ok);
                }
                Stage::WaitDirection | Stage::WaitLine => {
                    return CoreAction::Request(self.x.clone());
                }
                Stage::NeedInitial => {
                    return CoreAction::Request(self.x.clone());
                }
                Stage::Done => {
                    return CoreAction::Done(ReturnCode::LocalMinimum);
                }
            }
        }
    }

    fn after_line(&mut self, lsrc: LsRc) -> CoreAction {
        let n = self.n;
        if self.spe > 0.0 {
            if self.alpha >= 0.9 * self.ustpmax {
                self.stepmx *= 1e2;
            }
            if self.alpha - self.spe >= -DBL_EPSILON * 10.0 {
                self.newcon = true;
            } else {
                if lsrc != LsRc::Ok {
                    let rc = if lsrc == LsRc::MaxFun {
                        ReturnCode::MaxFun
                    } else {
                        ReturnCode::LineSearchFailed
                    };
                    return self.finish(rc);
                }
                self.newcon = false;
            }
        }
        if self.newcon {
            let added = add_constraint(
                n,
                &mut self.x,
                &self.pk,
                &mut self.pivot,
                &self.low,
                &self.up,
                &self.xscale,
                &self.xoffset,
            );
            if !added && self.nfeval == self.oldnfeval {
                return self.finish(ReturnCode::NoProgress);
            }
            self.f_last_constraint = self.f;
        }
        self.niter += 1;
        self.difold = self.difnew;
        self.difnew = self.oldf - self.f;
        if self.icycle == 1 {
            if self.difnew > self.difold * 2.0 {
                self.epsred += self.epsred;
            }
            if self.difnew < self.difold * 0.5 {
                self.epsred *= 0.5;
            }
        }
        dcopy(n, &self.gfull, &mut self.g);
        scaleg(n, &mut self.g, &self.xscale, self.fscale);
        dcopy(n, &self.g, &mut self.temp);
        project(n, &mut self.temp, &self.pivot);
        self.gnorm = dnrm2(n, &self.temp);
        self.remcon = remove_constraint(
            self.oldgtp,
            self.gnorm,
            self.pgtol * self.fscale,
            self.f,
            self.f_last_constraint,
            &self.g,
            &mut self.pivot,
            n,
        );
        if self.remcon {
            dcopy(n, &self.g, &mut self.temp);
            project(n, &mut self.temp, &self.pivot);
            self.gnorm = dnrm2(n, &self.temp);
            self.f_last_constraint = self.f;
        }
        if !self.remcon && !self.newcon {
            if self.difnew.abs() <= self.ftol * self.fscale {
                return self.finish(ReturnCode::FConverged);
            }
            if self.alpha * dnrm2(n, &self.pk) <= self.xtol {
                return self.finish(ReturnCode::XConverged);
            }
        }
        project(n, &mut self.g, &self.pivot);
        if !self.newcon {
            for i in 0..n {
                self.yk[i] = self.g[i] - self.oldg[i];
                self.sk[i] = self.alpha * self.pk[i];
            }
            self.yksk = ddot(n, &self.yk, &self.sk);
            if self.icycle == n as i32 - 1
                || self.difnew < self.epsred * (self.f_last_reset - self.f)
            {
                self.lreset = true;
            } else {
                self.yrsr = ddot(n, &self.yr, &self.sr);
                self.lreset = self.yrsr <= 0.0;
            }
            self.upd1 = false;
        }
        self.stage = Stage::MainTop;
        self.advance()
    }

    fn finish(&mut self, rc: ReturnCode) -> CoreAction {
        if self.started_minimize {
            unscalex(self.n, &mut self.x, &self.xscale, &self.xoffset);
            coercex(self.n, &mut self.x, &self.low, &self.up);
            self.f /= self.fscale;
        }
        self.finished_x = self.x.clone();
        self.stage = Stage::Done;
        CoreAction::Done(rc)
    }
}

// ---------------------------------------------------------------------------
// Public state
// ---------------------------------------------------------------------------

/// The state of one TNC run.
///
/// The state owns the translated C algorithm and asks the caller for the objective and gradient
/// at each requested point. Host `f64` slices are required for the bound and scaling vectors.
///
/// # Examples
///
/// ```
/// use tsci_optimize::tnc::{ReturnCode, Step, TncConfig, TncOptions, TncState};
///
/// let config = TncConfig::new(TncOptions::default())?;
/// let mut state = TncState::new(&config, &mut (), vec![1.0])?;
/// loop {
///     match state.ask() {
///         Step::Evaluate { x } => {
///             let value = (x[0] - 0.5) * (x[0] - 0.5);
///             let grad = vec![2.0 * (x[0] - 0.5)];
///             state.tell(value, &grad)?;
///         }
///         Step::Converged(code) => {
///             assert_eq!(code, ReturnCode::LocalMinimum);
///             break;
///         }
///     }
/// }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct TncState<V> {
    core: Core,
    point: V,
    terminated: Option<ReturnCode>,
}

impl<V> TncState<V>
where
    V: Vector + AsRef<[f64]> + AsMut<[f64]>,
{
    /// Creates a TNC state and requests the first objective/gradient evaluation.
    ///
    /// # Errors
    ///
    /// Returns [`StartError::BoundsDimension`], [`StartError::ScaleDimension`] or
    /// [`StartError::OffsetDimension`] for a dimension mismatch, and
    /// [`StartError::InvalidBounds`] for a NaN bound endpoint.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::tnc::{Step, TncConfig, TncOptions, TncState};
    ///
    /// let config = TncConfig::new(TncOptions::default())?;
    /// let state = TncState::new(&config, &mut (), vec![1.0, 2.0])?;
    /// assert!(matches!(state.ask(), Step::Evaluate { .. }));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(config: &TncConfig, _ctx: &mut V::Ctx, x0: V) -> Result<Self, StartError> {
        let mut core = Core::new(config, x0.as_ref())?;
        let action = core.begin();
        let mut point = x0;
        let mut terminated = None;
        match action {
            CoreAction::Request(values) => {
                point.as_mut().copy_from_slice(&values);
            }
            CoreAction::Done(code) => {
                point.as_mut().copy_from_slice(&core.finished_x);
                terminated = Some(code);
            }
        }
        Ok(Self {
            core,
            point,
            terminated,
        })
    }

    /// Returns the next point to evaluate or the final return code.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::tnc::{Step, TncConfig, TncOptions, TncState};
    /// let config = TncConfig::new(TncOptions::default())?;
    /// let state = TncState::new(&config, &mut (), vec![1.0])?;
    /// assert!(matches!(state.ask(), Step::Evaluate { .. }));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn ask(&self) -> Step<'_, V> {
        match self.terminated {
            Some(code) => Step::Converged(code),
            None => Step::Evaluate { x: &self.point },
        }
    }

    /// Supplies the objective value and gradient for the last requested point.
    ///
    /// # Errors
    ///
    /// Returns [`TellError::GradientDimensionMismatch`] if the gradient length differs from
    /// the point dimension while the state is active.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::tnc::{Step, TncConfig, TncOptions, TncState};
    ///
    /// let config = TncConfig::new(TncOptions::default())?;
    /// let mut state = TncState::new(&config, &mut (), vec![0.0])?;
    /// let Step::Evaluate { x } = state.ask() else { panic!("expected a point") };
    /// let value = (x[0] - 1.0) * (x[0] - 1.0);
    /// state.tell(value, &vec![2.0 * (x[0] - 1.0)])?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn tell(&mut self, f: f64, gradient: &V) -> Result<(), TellError> {
        if self.terminated.is_some() {
            return Ok(());
        }
        if gradient.as_ref().len() != self.point.as_ref().len() {
            return Err(TellError::GradientDimensionMismatch {
                point: self.point.as_ref().len(),
                gradient: gradient.as_ref().len(),
            });
        }
        let action = self.core.resume(f, gradient.as_ref());
        match action {
            CoreAction::Request(values) => {
                self.point.as_mut().copy_from_slice(&values);
            }
            CoreAction::Done(code) => {
                self.point.as_mut().copy_from_slice(&self.core.finished_x);
                self.terminated = Some(code);
            }
        }
        Ok(())
    }

    /// The final point after termination (the initial point before termination).
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::tnc::{TncConfig, TncOptions, TncState};
    /// let config = TncConfig::new(TncOptions::default())?;
    /// let state = TncState::new(&config, &mut (), vec![2.0])?;
    /// assert_eq!(state.x(), &vec![2.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn x(&self) -> &V {
        &self.point
    }

    /// The internal objective value (scaled by `fscale` before unscaling at termination).
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::tnc::{TncConfig, TncOptions, TncState};
    /// let config = TncConfig::new(TncOptions::default())?;
    /// let state = TncState::new(&config, &mut (), vec![2.0])?;
    /// assert_eq!(state.fun(), 0.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn fun(&self) -> f64 {
        self.core.f
    }

    /// Accepted iterations, corresponding to SciPy's `nit`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::tnc::{TncConfig, TncOptions, TncState};
    /// let config = TncConfig::new(TncOptions::default())?;
    /// let state = TncState::new(&config, &mut (), vec![1.0])?;
    /// assert_eq!(state.iterations(), 0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn iterations(&self) -> usize {
        self.core.niter
    }

    /// Function evaluations requested by the translated algorithm (C `nfeval`).
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::tnc::{TncConfig, TncOptions, TncState};
    /// let config = TncConfig::new(TncOptions::default())?;
    /// let state = TncState::new(&config, &mut (), vec![1.0])?;
    /// assert_eq!(state.evaluations(), 0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn evaluations(&self) -> usize {
        self.core.nfeval
    }

    /// The termination code, or `None` while evaluations are still requested.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::tnc::{TncConfig, TncOptions, TncState};
    /// let config = TncConfig::new(TncOptions::default())?;
    /// let state = TncState::new(&config, &mut (), vec![1.0])?;
    /// assert_eq!(state.return_code(), None);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn return_code(&self) -> Option<ReturnCode> {
        self.terminated
    }
}

/// Final result of a TNC driver.
///
/// # Examples
///
/// ```
/// use tsci_optimize::tnc::{minimize, ReturnCode, TncConfig, TncOptions};
///
/// let config = TncConfig::new(TncOptions::default())?;
/// let report = minimize(
///     |_, x: &Vec<f64>, g: &mut Vec<f64>| {
///         g[0] = 2.0 * (x[0] - 1.0);
///         (x[0] - 1.0) * (x[0] - 1.0)
///     },
///     vec![0.0],
///     &config,
///     &mut (),
/// )?;
/// assert_eq!(report.return_code, ReturnCode::LocalMinimum);
/// assert!((report.x[0] - 1.0).abs() < 1e-8);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct Report<V> {
    /// Final feasible point.
    pub x: V,
    /// Objective at [`x`](Self::x), re-evaluated at the end as SciPy does.
    pub fun: f64,
    /// Gradient at [`x`](Self::x), re-evaluated at the end as SciPy does.
    pub grad: V,
    /// Typed return code.
    pub return_code: ReturnCode,
    /// SciPy's numeric status.
    pub status: i8,
    /// Whether SciPy would report success.
    pub success: bool,
    /// SciPy's message for the return code.
    pub message: &'static str,
    /// Accepted iterations (`nit`).
    pub iterations: usize,
    /// Objective calls made by the driver, including SciPy's initial cache fill and final sync
    /// (`nfev`).
    pub evaluations: usize,
    /// Function calls counted by the translated TNC algorithm (`nfeval`).
    pub algorithm_evaluations: usize,
}

impl<V> Report<V> {
    fn from_state(
        state: &TncState<V>,
        code: ReturnCode,
        x: V,
        fun: f64,
        grad: V,
        evaluations: usize,
    ) -> Self
    where
        V: Clone,
    {
        Self {
            x,
            fun,
            grad,
            return_code: code,
            status: code.code(),
            success: code.success(),
            message: code.message(),
            iterations: state.core.niter,
            evaluations,
            algorithm_evaluations: state.core.nfeval,
        }
    }
}

/// Checks the bounds, scale and offset against the problem dimension `n`.
///
/// Every driver calls this before it indexes the bounds or evaluates the objective, so a
/// mismatched configuration returns [`StartError`] instead of panicking or spending calls.
fn validate_start(options: &TncOptions, n: usize) -> Result<(), StartError> {
    if let Some(bounds) = &options.bounds {
        if bounds.len() != n {
            return Err(StartError::BoundsDimension {
                expected: n,
                actual: bounds.len(),
            });
        }
        for (index, &(lower, upper)) in bounds.iter().enumerate() {
            if lower.is_some_and(f64::is_nan) || upper.is_some_and(f64::is_nan) {
                return Err(StartError::InvalidBounds { index });
            }
        }
    }
    if let Some(scale) = &options.scale
        && scale.len() != n
    {
        return Err(StartError::ScaleDimension {
            expected: n,
            actual: scale.len(),
        });
    }
    if let Some(offset) = &options.offset
        && offset.len() != n
    {
        return Err(StartError::OffsetDimension {
            expected: n,
            actual: offset.len(),
        });
    }
    Ok(())
}

fn bounds_are_ordered(options: &TncOptions) -> bool {
    match &options.bounds {
        Some(bounds) => bounds.iter().all(|&(lower, upper)| {
            let lo = lower.unwrap_or(f64::NEG_INFINITY);
            let hi = upper.unwrap_or(f64::INFINITY);
            lo <= hi
        }),
        None => true,
    }
}

/// The coordinates whose bounds differ, and the finite-difference bounds of those coordinates.
fn free_bounds(
    options: &TncOptions,
    n: usize,
) -> Result<(Vec<usize>, FiniteDiffBounds), StartError> {
    let mut free = Vec::with_capacity(n);
    let mut lower = Vec::with_capacity(n);
    let mut upper = Vec::with_capacity(n);
    for i in 0..n {
        let (lo, hi) = match &options.bounds {
            Some(bounds) => bounds[i],
            None => (None, None),
        };
        let lo = lo.unwrap_or(f64::NEG_INFINITY);
        let hi = hi.unwrap_or(f64::INFINITY);
        if lo != hi {
            free.push(i);
            lower.push(lo);
            upper.push(hi);
        }
    }
    let bounds = FiniteDiffBounds::new(lower, upper).map_err(|_| StartError::Evaluation)?;
    Ok((free, bounds))
}

struct CachedPoint<V> {
    point: V,
    value: f64,
    gradient: V,
    valid: bool,
    gradient_valid: bool,
}

fn drive_analytic<V, F>(
    mut f: F,
    x0: V,
    cfg: &TncConfig,
    ctx: &mut V::Ctx,
) -> Result<Report<V>, StartError>
where
    V: Vector + AsRef<[f64]> + AsMut<[f64]>,
    F: FnMut(&mut V::Ctx, &V, &mut V) -> f64,
{
    validate_start(cfg.options(), x0.as_ref().len())?;
    if !bounds_are_ordered(cfg.options()) {
        let state = TncState::new(cfg, ctx, x0.clone())?;
        let code = state.terminated.unwrap_or(ReturnCode::Infeasible);
        let mut grad = x0.clone();
        grad.as_mut().fill(0.0);
        return Ok(Report::from_state(&state, code, x0, 0.0, grad, 0));
    }
    let mut evaluations = 0usize;
    let mut cache = CachedPoint {
        point: x0.clone(),
        value: 0.0,
        gradient: x0.clone(),
        valid: false,
        gradient_valid: false,
    };
    {
        let value = f(ctx, &x0, &mut cache.gradient);
        evaluations += 1;
        cache.point.clone_from(&x0);
        cache.value = value;
        cache.valid = true;
        cache.gradient_valid = true;
    }
    let mut state = TncState::new(cfg, ctx, x0)?;
    let code = loop {
        match state.ask() {
            Step::Evaluate { x } => {
                let (value, gradient) = if cache.valid && x.as_ref() == cache.point.as_ref() {
                    (cache.value, cache.gradient.clone())
                } else {
                    cache.point.clone_from(x);
                    let value = f(ctx, x, &mut cache.gradient);
                    evaluations += 1;
                    cache.value = value;
                    cache.valid = true;
                    cache.gradient_valid = true;
                    (cache.value, cache.gradient.clone())
                };
                state
                    .tell(value, &gradient)
                    .map_err(|_| StartError::Evaluation)?;
            }
            Step::Converged(code) => break code,
        }
    };
    let final_x = state.x().clone();
    if !(cache.valid && final_x.as_ref() == cache.point.as_ref()) {
        cache.point.clone_from(&final_x);
        cache.value = f(ctx, &final_x, &mut cache.gradient);
        evaluations += 1;
        cache.valid = true;
        cache.gradient_valid = true;
    }
    Ok(Report::from_state(
        &state,
        code,
        final_x,
        cache.value,
        cache.gradient.clone(),
        evaluations,
    ))
}

fn drive_numerical<V, F>(
    mut f: F,
    x0: V,
    cfg: &TncConfig,
    ctx: &mut V::Ctx,
) -> Result<Report<V>, StartError>
where
    V: Vector + AsRef<[f64]> + AsMut<[f64]>,
    F: FnMut(&mut V::Ctx, &V) -> f64,
{
    let n = x0.as_ref().len();
    validate_start(cfg.options(), n)?;
    if !bounds_are_ordered(cfg.options()) {
        let state = TncState::new(cfg, ctx, x0.clone())?;
        let code = state.terminated.unwrap_or(ReturnCode::Infeasible);
        let mut grad = x0.clone();
        grad.as_mut().fill(0.0);
        return Ok(Report::from_state(&state, code, x0, 0.0, grad, 0));
    }
    let (free, bounds) = free_bounds(cfg.options(), n)?;
    let eps = cfg.options().eps;
    let mut evaluations = 0usize;
    let mut cache = CachedPoint {
        point: x0.clone(),
        value: 0.0,
        gradient: x0.clone(),
        valid: false,
        gradient_valid: false,
    };
    let mut probe = x0.clone();
    let eval_at = |point: &V,
                   f: &mut F,
                   ctx: &mut V::Ctx,
                   evaluations: &mut usize,
                   cache: &mut CachedPoint<V>,
                   probe: &mut V|
     -> Result<(), StartError> {
        if !(cache.valid && point.as_ref() == cache.point.as_ref()) {
            cache.point.clone_from(point);
            let value = f(ctx, point);
            *evaluations += 1;
            cache.value = value;
            cache.valid = true;
            cache.gradient_valid = false;
        }
        if !cache.gradient_valid {
            // A coordinate with equal bounds cannot move and leaves no room for a difference step.
            // Its gradient component is 0 and only the free coordinates are differentiated, as
            // SciPy's `minimize` removes such variables before it calls TNC.
            let base_point = point.as_ref();
            let base_value = cache.value;
            let gradient = cache.gradient.as_mut();
            gradient.fill(0.0);
            if !free.is_empty() {
                let free_values: Vec<f64> = free.iter().map(|&i| base_point[i]).collect();
                let options = DiffOptions::new(DifferenceMethod::TwoPoint)
                    .with_absolute_step(StepSize::Scalar(eps))
                    .with_bounds(&bounds);
                let jacobian = approx_derivative(
                    &free_values,
                    |probe_values: &[f64]| {
                        if probe_values == free_values.as_slice() {
                            base_value
                        } else {
                            let full = probe.as_mut();
                            full.copy_from_slice(base_point);
                            for (&i, &value) in free.iter().zip(probe_values) {
                                full[i] = value;
                            }
                            *evaluations += 1;
                            f(ctx, probe)
                        }
                    },
                    &options,
                )
                .map_err(|_| StartError::Evaluation)?;
                for (column, &i) in free.iter().enumerate() {
                    gradient[i] = jacobian.get(0, column).unwrap_or(f64::NAN);
                }
            }
            cache.gradient_valid = true;
        }
        Ok(())
    };
    eval_at(&x0, &mut f, ctx, &mut evaluations, &mut cache, &mut probe)?;
    let mut state = TncState::new(cfg, ctx, x0)?;
    let code = loop {
        match state.ask() {
            Step::Evaluate { x } => {
                let point = x.clone();
                eval_at(
                    &point,
                    &mut f,
                    ctx,
                    &mut evaluations,
                    &mut cache,
                    &mut probe,
                )?;
                state
                    .tell(cache.value, &cache.gradient)
                    .map_err(|_| StartError::Evaluation)?;
            }
            Step::Converged(code) => break code,
        }
    };
    let final_x = state.x().clone();
    eval_at(
        &final_x,
        &mut f,
        ctx,
        &mut evaluations,
        &mut cache,
        &mut probe,
    )?;
    Ok(Report::from_state(
        &state,
        code,
        final_x,
        cache.value,
        cache.gradient.clone(),
        evaluations,
    ))
}

/// Minimizes `f` from `x0` with an analytic-gradient closure.
///
/// The driver reproduces SciPy's `ScalarFunction` cache: it evaluates the starting point once
/// before the translated algorithm runs and re-evaluates the final point, and `evaluations`
/// counts those user calls (`nfev`).
///
/// # Errors
///
/// Returns [`StartError`] for invalid bounds, scale, or offset dimensions, a NaN bound, or a
/// dimension mismatch.
///
/// # Examples
///
/// ```
/// use tsci_optimize::tnc::{minimize, ReturnCode, TncConfig, TncOptions};
///
/// let config = TncConfig::new(TncOptions::default())?;
/// let report = minimize(
///     |_, x: &Vec<f64>, g: &mut Vec<f64>| {
///         g[0] = x[0] - 2.0;
///         0.5 * (x[0] - 2.0).powi(2)
///     },
///     vec![0.0],
///     &config,
///     &mut (),
/// )?;
/// assert_eq!(report.return_code, ReturnCode::LocalMinimum);
/// assert!((report.x[0] - 2.0).abs() < 1e-8);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn minimize<V, F>(
    f: F,
    x0: V,
    cfg: &TncConfig,
    ctx: &mut V::Ctx,
) -> Result<Report<V>, StartError>
where
    V: Vector + AsRef<[f64]> + AsMut<[f64]>,
    F: FnMut(&mut V::Ctx, &V, &mut V) -> f64,
{
    drive_analytic(f, x0, cfg, ctx)
}

/// Minimizes `f` from `x0` with a forward-difference gradient (SciPy's `jac=None` path).
///
/// The finite-difference step is [`TncOptions::eps`] and respects the configured bounds; the
/// evaluation count includes every objective probe, matching SciPy's `nfev`.
///
/// A coordinate with equal lower and upper bounds is held at that value: the objective is not
/// differentiated along it and its component of [`Report::grad`] is 0 (SciPy's `minimize`
/// reports NaN there). If all coordinates are fixed, the point given by the bounds is returned
/// with [`ReturnCode::Constant`].
///
/// # Errors
///
/// Returns [`StartError`] for invalid input dimensions, a NaN bound, or a finite-difference
/// failure.
///
/// # Examples
///
/// ```
/// use tsci_optimize::tnc::{minimize_numerical, ReturnCode, TncConfig, TncOptions};
///
/// let config = TncConfig::new(TncOptions::default())?;
/// let report = minimize_numerical(
///     |_, x: &Vec<f64>| (x[0] - 1.5).powi(2),
///     vec![0.0],
///     &config,
///     &mut (),
/// )?;
/// assert_eq!(report.return_code, ReturnCode::LocalMinimum);
/// assert!((report.x[0] - 1.5).abs() < 1e-4);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn minimize_numerical<V, F>(
    f: F,
    x0: V,
    cfg: &TncConfig,
    ctx: &mut V::Ctx,
) -> Result<Report<V>, StartError>
where
    V: Vector + AsRef<[f64]> + AsMut<[f64]>,
    F: FnMut(&mut V::Ctx, &V) -> f64,
{
    drive_numerical(f, x0, cfg, ctx)
}

/// SciPy-compatible `fmin_tnc` spelling with an optional analytic gradient.
///
/// `f` is the scalar objective; `gradient` fills the gradient vector when supplied. With
/// `gradient = None` the objective is differentiated by forward differences, matching
/// `fmin_tnc(..., approx_grad=True)`. Coordinates with equal bounds are handled as in
/// [`minimize_numerical`]; SciPy's `fmin_tnc` gets a NaN gradient there and stops at the start.
///
/// # Errors
///
/// Returns the same [`StartError`] as [`minimize`] and [`minimize_numerical`].
///
/// # Examples
///
/// ```
/// use tsci_optimize::tnc::{fmin_tnc, ReturnCode, TncConfig, TncOptions};
///
/// let config = TncConfig::new(TncOptions::default())?;
/// let report = fmin_tnc(
///     |_: &mut (), x: &Vec<f64>| x[0] * x[0],
///     Some(|_: &mut (), x: &Vec<f64>, g: &mut Vec<f64>| {
///         g[0] = 2.0 * x[0];
///     }),
///     vec![1.0],
///     &config,
///     &mut (),
/// )?;
/// assert_eq!(report.return_code, ReturnCode::LocalMinimum);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn fmin_tnc<V, F, G>(
    mut f: F,
    mut gradient: Option<G>,
    x0: V,
    cfg: &TncConfig,
    ctx: &mut V::Ctx,
) -> Result<Report<V>, StartError>
where
    V: Vector + AsRef<[f64]> + AsMut<[f64]>,
    F: FnMut(&mut V::Ctx, &V) -> f64,
    G: FnMut(&mut V::Ctx, &V, &mut V),
{
    match gradient.take() {
        Some(mut g) => drive_analytic(
            |ctx: &mut V::Ctx, x: &V, grad_out: &mut V| {
                g(ctx, x, grad_out);
                f(ctx, x)
            },
            x0,
            cfg,
            ctx,
        ),
        None => drive_numerical(f, x0, cfg, ctx),
    }
}

impl<V> crate::Optimizer<V> for TncConfig
where
    V: Vector + AsRef<[f64]> + AsMut<[f64]>,
{
    type Report = Result<Report<V>, StartError>;

    fn minimize<F>(&self, f: F, x0: V, ctx: &mut V::Ctx) -> Self::Report
    where
        F: FnMut(&mut V::Ctx, &V, &mut V) -> f64,
    {
        crate::tnc::minimize(f, x0, self, ctx)
    }
}
