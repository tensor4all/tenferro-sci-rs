//! Double-exponential (tanh-sinh) quadrature.
//!
//! Ported from SciPy v1.16.3 (commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`),
//! `scipy/integrate/_tanhsinh.py` (`tanhsinh`, `_get_base_step`, `_compute_pair`,
//! `_transform_to_limits`, `_euler_maclaurin_sum`, `_estimate_error`,
//! `_transform_integrals`, `_tanhsinh_iv`) and
//! `scipy/_lib/_elementwise_iterative_method.py` (`_initialize`, `_loop`).
//! Upstream license: `LICENSE-BSD-3-Clause-scipy`.

use std::f64::consts::{FRAC_PI_2, LN_2, PI};

use num_complex::Complex;

use crate::error::{ConfigError, TellError};
use crate::logsumexp::{logsumexp_complex, nan_clip, nan_max};
use crate::scalar::QuadratureValue;

/// Maximum supported refinement level (prevents overflow of `8 << maxlevel` on
/// 32-bit targets such as `wasm32-unknown-unknown` and bounds memory use).
///
/// # Examples
///
/// ```
/// use tsci_integrate::{TanhSinhConfig, TanhSinhState, MAX_SUPPORTED_LEVEL};
///
/// assert!(TanhSinhState::<f64>::new(0.0, 1.0, &TanhSinhConfig::default().with_maxlevel(MAX_SUPPORTED_LEVEL + 1)).is_err());
/// ```
pub const MAX_SUPPORTED_LEVEL: usize = 24;

const N_BASE_STEPS: usize = 8;

/// Configuration for [`tanhsinh`], [`tanhsinh_batch`], and [`TanhSinhState`].
///
/// `Default` matches SciPy 1.16.3 defaults: `log = false`, `minlevel = 2`,
/// `maxlevel = 10`, `atol = None` (`0.0` in linear mode, `-inf` in log mode),
/// `rtol = None` (`eps^0.75` in linear mode, `0.75 * ln(eps)` in log mode).
///
/// # Examples
///
/// ```
/// use tsci_integrate::TanhSinhConfig;
///
/// let cfg = TanhSinhConfig::default()
///     .with_minlevel(0)
///     .with_maxlevel(6)
///     .with_rtol(1e-10);
/// assert_eq!(cfg.minlevel, 0);
/// assert_eq!(cfg.maxlevel, 6);
/// assert_eq!(cfg.rtol, Some(1e-10));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TanhSinhConfig {
    /// If `true`, the integrand returns the natural logarithm of the integrand,
    /// tolerances are expressed in log space, and results are returned in log space.
    pub log: bool,
    /// Maximum refinement level (default `10`).
    pub maxlevel: usize,
    /// Initial refinement level (default `2`). Clamped to `maxlevel` if `minlevel > maxlevel`.
    pub minlevel: usize,
    /// Optional absolute tolerance (default `0.0` if `!log`, `-inf` if `log`).
    pub atol: Option<f64>,
    /// Optional relative tolerance (default `eps^0.75` if `!log`, `0.75 * ln(eps)` if `log`).
    pub rtol: Option<f64>,
}

impl Default for TanhSinhConfig {
    fn default() -> Self {
        Self {
            log: false,
            maxlevel: 10,
            minlevel: 2,
            atol: None,
            rtol: None,
        }
    }
}

impl TanhSinhConfig {
    /// Sets log-space integration mode.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_integrate::TanhSinhConfig;
    ///
    /// let cfg = TanhSinhConfig::default().with_log(true);
    /// assert!(cfg.log);
    /// ```
    pub const fn with_log(mut self, log: bool) -> Self {
        self.log = log;
        self
    }

    /// Sets the maximum refinement level.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_integrate::TanhSinhConfig;
    ///
    /// let cfg = TanhSinhConfig::default().with_maxlevel(8);
    /// assert_eq!(cfg.maxlevel, 8);
    /// ```
    pub const fn with_maxlevel(mut self, maxlevel: usize) -> Self {
        self.maxlevel = maxlevel;
        self
    }

    /// Sets the initial refinement level.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_integrate::TanhSinhConfig;
    ///
    /// let cfg = TanhSinhConfig::default().with_minlevel(0);
    /// assert_eq!(cfg.minlevel, 0);
    /// ```
    pub const fn with_minlevel(mut self, minlevel: usize) -> Self {
        self.minlevel = minlevel;
        self
    }

    /// Sets the absolute tolerance.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_integrate::TanhSinhConfig;
    ///
    /// let cfg = TanhSinhConfig::default().with_atol(1e-12);
    /// assert_eq!(cfg.atol, Some(1e-12));
    /// ```
    pub const fn with_atol(mut self, atol: f64) -> Self {
        self.atol = Some(atol);
        self
    }

    /// Sets the relative tolerance.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_integrate::TanhSinhConfig;
    ///
    /// let cfg = TanhSinhConfig::default().with_rtol(1e-10);
    /// assert_eq!(cfg.rtol, Some(1e-10));
    /// ```
    pub const fn with_rtol(mut self, rtol: f64) -> Self {
        self.rtol = Some(rtol);
        self
    }
}

/// Termination status of [`tanhsinh`] / [`TanhSinhState`].
///
/// # Examples
///
/// ```
/// use tsci_integrate::TanhSinhStatus;
///
/// assert!(TanhSinhStatus::Converged.is_converged());
/// assert_eq!(TanhSinhStatus::Converged.code(), 0);
/// assert_eq!(TanhSinhStatus::MaxLevel.code(), -2);
/// assert_eq!(TanhSinhStatus::NonFiniteValue.code(), -3);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TanhSinhStatus {
    /// Converged to the requested `atol` or `rtol` (SciPy status `0`).
    Converged,
    /// Reached `maxlevel` without meeting the requested tolerance (SciPy status `-2`).
    MaxLevel,
    /// Encountered a non-finite integral estimate or `NaN` input/probe (SciPy status `-3`).
    NonFiniteValue,
}

impl TanhSinhStatus {
    /// Returns `true` when the status is [`TanhSinhStatus::Converged`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_integrate::TanhSinhStatus;
    ///
    /// assert!(TanhSinhStatus::Converged.is_converged());
    /// assert!(!TanhSinhStatus::MaxLevel.is_converged());
    /// ```
    pub const fn is_converged(self) -> bool {
        matches!(self, Self::Converged)
    }

    /// Returns SciPy's integer status code (`0`, `-2`, or `-3`).
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_integrate::TanhSinhStatus;
    ///
    /// assert_eq!(TanhSinhStatus::MaxLevel.code(), -2);
    /// ```
    pub const fn code(self) -> i32 {
        match self {
            Self::Converged => 0,
            Self::MaxLevel => -2,
            Self::NonFiniteValue => -3,
        }
    }
}

/// Result returned by [`tanhsinh`], [`tanhsinh_batch`], or [`TanhSinhStep::Done`].
///
/// # Examples
///
/// ```
/// use tsci_integrate::{tanhsinh, TanhSinhConfig, TanhSinhStatus};
///
/// let res = tanhsinh(|x: f64| x, 0.0, 1.0, &TanhSinhConfig::default())?;
/// assert!(res.success);
/// assert_eq!(res.status, TanhSinhStatus::Converged);
/// assert!((res.integral - 0.5).abs() < 1e-12);
/// # Ok::<(), tsci_integrate::ConfigError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TanhSinhResult<T: QuadratureValue> {
    /// Estimated value of the integral (or log-integral when `log = true`).
    pub integral: T,
    /// Estimated absolute error (or log absolute error when `log = true`), or
    /// `NaN` if fewer than two levels were completed.
    pub error: f64,
    /// Termination status.
    pub status: TanhSinhStatus,
    /// `true` iff `status == TanhSinhStatus::Converged`.
    pub success: bool,
    /// Highest refinement level completed, or `None` if terminated before level `0`
    /// (SciPy reports `-1` in that case).
    pub maxlevel: Option<usize>,
    /// Total number of abscissae evaluated, including the initial midpoint probe.
    pub nfev: usize,
}

/// Next action requested by [`TanhSinhState::ask`].
///
/// # Examples
///
/// ```
/// use tsci_integrate::{TanhSinhConfig, TanhSinhState, TanhSinhStep};
///
/// let state = TanhSinhState::<f64>::new(0.0, 1.0, &TanhSinhConfig::default())?;
/// assert!(matches!(state.ask(), TanhSinhStep::Evaluate(_)));
/// # Ok::<(), tsci_integrate::ConfigError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TanhSinhStep<'a, T: QuadratureValue> {
    /// Evaluate the integrand at each abscissa in the slice and pass the
    /// results to [`TanhSinhState::tell`].
    Evaluate(&'a [f64]),
    /// Quadrature terminated with the final result.
    Done(TanhSinhResult<T>),
}

pub(crate) fn validate_tolerance(
    name: &'static str,
    value: f64,
    log: bool,
) -> Result<f64, ConfigError> {
    if log {
        if value.is_nan() || (value.is_infinite() && value > 0.0) {
            return Err(ConfigError::InvalidTolerance { name, value, log });
        }
    } else if !value.is_finite() || value < 0.0 {
        return Err(ConfigError::InvalidTolerance { name, value, log });
    }
    Ok(value)
}

#[inline]
fn base_step_f64() -> f64 {
    let fmin = 4.0 * f64::MIN_POSITIVE;
    let tmax = ((2.0 / fmin - 1.0).ln() / PI).asinh();
    tmax / (N_BASE_STEPS as f64)
}

#[derive(Clone, Debug)]
struct PairCache {
    h0: f64,
    xjc: Vec<f64>,
    wj: Vec<f64>,
    indices: Vec<usize>,
}

impl PairCache {
    fn new(h0: f64) -> Self {
        Self {
            h0,
            xjc: Vec::new(),
            wj: Vec::new(),
            indices: vec![0],
        }
    }

    fn ensure_level(&mut self, k: usize) {
        let current = self.indices.len() - 1;
        for level in current..=k {
            let two_pow = (1usize << level) as f64;
            let h = self.h0 / two_pow;
            let max_j = N_BASE_STEPS << level;
            let start_count = self.xjc.len();
            if level == 0 {
                for j in 0..=max_j {
                    let (xjc, mut wj) = compute_single_pair(j, h);
                    if j == 0 {
                        wj *= 0.5;
                    }
                    self.xjc.push(xjc);
                    self.wj.push(wj);
                }
            } else {
                let mut j = 1usize;
                while j <= max_j {
                    let (xjc, wj) = compute_single_pair(j, h);
                    self.xjc.push(xjc);
                    self.wj.push(wj);
                    j += 2;
                }
            }
            self.indices
                .push(start_count + (self.xjc.len() - start_count));
        }
    }

    fn pairs(&mut self, k: usize, inclusive: bool) -> (&[f64], &[f64]) {
        self.ensure_level(k);
        let start = if inclusive { 0 } else { self.indices[k] };
        let end = self.indices[k + 1];
        (&self.xjc[start..end], &self.wj[start..end])
    }
}

#[inline]
fn compute_single_pair(j: usize, h: f64) -> (f64, f64) {
    let jh = (j as f64) * h;
    let u1 = FRAC_PI_2 * jh.cosh();
    let u2 = FRAC_PI_2 * jh.sinh();
    let cosh_u2 = u2.cosh();
    let wj = u1 / (cosh_u2 * cosh_u2);
    let xjc = 1.0 / (u2.exp() * cosh_u2);
    (xjc, wj)
}

/// Pairwise summation reducing rounding error from O(n * eps) to O(log(n) * eps),
/// matching NumPy's `np.sum` behavior on large level batches.
fn pairwise_sum<T: QuadratureValue>(slice: &[T]) -> T {
    const LEAF: usize = 16;
    if slice.len() <= LEAF {
        let mut acc = T::zero();
        for &v in slice {
            acc = acc.add_val(v);
        }
        acc
    } else {
        let mid = slice.len() / 2;
        pairwise_sum(&slice[..mid]).add_val(pairwise_sum(&slice[mid..]))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Probe,
    Level,
    Done,
}

/// Ask/tell state machine for tanh-sinh quadrature over batches of abscissae.
///
/// # Examples
///
/// ```
/// use tsci_integrate::{TanhSinhConfig, TanhSinhState, TanhSinhStep};
///
/// let mut state = TanhSinhState::<f64>::new(0.0, 1.0, &TanhSinhConfig::default())?;
/// let res = loop {
///     match state.ask() {
///         TanhSinhStep::Evaluate(xs) => {
///             let vals: Vec<f64> = xs.iter().map(|&x| x * (1.0 + x).ln()).collect();
///             state.tell(&vals).unwrap();
///         }
///         TanhSinhStep::Done(res) => break res,
///     }
/// };
/// assert!(res.success);
/// assert!((res.integral - 0.25).abs() < 1e-12);
/// # Ok::<(), tsci_integrate::ConfigError>(())
/// ```
#[derive(Clone, Debug)]
pub struct TanhSinhState<T: QuadratureValue> {
    // Transformed integration limits and improper-integral flags.
    a: f64,
    b: f64,
    a0: f64,
    ab_same: bool,
    a_or_b_nan: bool,
    negative: bool,
    abinf: bool,
    ainf: bool,
    binf: bool,

    // Configuration parameters.
    log: bool,
    minlevel: usize,
    maxiter: usize,
    atol: f64,
    rtol: f64,
    h0: f64,

    // Iteration state.
    phase: Phase,
    level: usize,
    nit: usize,
    nfev: usize,
    h: f64,
    sn: T,
    sk: Vec<T>,
    aerr: f64,
    status: TanhSinhStatus,

    // Extreme-term tracking for d4 error estimate ([1] Section 5).
    xr0: f64,
    fr0: T,
    wr0: f64,
    xl0: f64,
    fl0: T,
    wl0: f64,
    d4: f64,

    // Active batch buffers.
    pair_cache: PairCache,
    work_xj: Vec<f64>,
    work_wj: Vec<f64>,
    eval_xs: Vec<f64>,
    fjwj: Vec<T>,
    has_estimate: bool,
}

impl<T: QuadratureValue> TanhSinhState<T> {
    /// Creates a new tanh-sinh state machine for integrating over `[a, b]`.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::InvalidTolerance`] if `atol` or `rtol` is invalid,
    /// [`ConfigError::MaxLevelTooLarge`] if `config.maxlevel > MAX_SUPPORTED_LEVEL`,
    /// or [`ConfigError::ReversedLimitsForRealLog`] if `T` is `f64`, `config.log`
    /// is `true`, and `b < a`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_integrate::{TanhSinhConfig, TanhSinhState};
    ///
    /// let state = TanhSinhState::<f64>::new(0.0, 1.0, &TanhSinhConfig::default())?;
    /// assert!(state.current_estimate().is_none());
    /// # Ok::<(), tsci_integrate::ConfigError>(())
    /// ```
    pub fn new(a_orig: f64, b_orig: f64, config: &TanhSinhConfig) -> Result<Self, ConfigError> {
        if config.maxlevel > MAX_SUPPORTED_LEVEL {
            return Err(ConfigError::MaxLevelTooLarge {
                maxlevel: config.maxlevel,
                limit: MAX_SUPPORTED_LEVEL,
            });
        }
        let log = config.log;
        let atol = match config.atol {
            Some(v) => validate_tolerance("atol", v, log)?,
            None => {
                if log {
                    f64::NEG_INFINITY
                } else {
                    0.0
                }
            }
        };
        let rtol = match config.rtol {
            Some(v) => validate_tolerance("rtol", v, log)?,
            None => {
                if log {
                    0.75 * f64::EPSILON.ln()
                } else {
                    f64::EPSILON.powf(0.75)
                }
            }
        };

        if log && !T::SUPPORTS_REVERSED_LOG && b_orig < a_orig {
            return Err(ConfigError::ReversedLimitsForRealLog {
                a: a_orig,
                b: b_orig,
            });
        }

        let minlevel = config.minlevel.min(config.maxlevel);
        let maxiter = config.maxlevel - minlevel + 1;

        // Initial probe midpoint (mirrors SciPy lines 341-345).
        let inf_a = a_orig.is_infinite();
        let inf_b = b_orig.is_infinite();
        let probe_c = if inf_a && inf_b {
            0.0
        } else if inf_b {
            a_orig + 1.0
        } else if inf_a {
            b_orig - 1.0
        } else {
            (a_orig + b_orig) * 0.5
        };

        // Transform improper integrals (mirrors SciPy `_transform_integrals`).
        let a_or_b_nan = a_orig.is_nan() || b_orig.is_nan();
        let ab_same = a_orig == b_orig;
        let mut a = a_orig;
        let mut b = b_orig;
        if ab_same {
            a = 1.0;
            b = 1.0;
        }
        let negative = b < a;
        if negative {
            std::mem::swap(&mut a, &mut b);
        }
        let abinf = a.is_infinite() && b.is_infinite();
        if abinf {
            a = -1.0;
            b = 1.0;
        }
        let ainf = a.is_infinite();
        if ainf {
            let new_a = -b;
            let new_b = -a;
            a = new_a;
            b = new_b;
        }
        let binf = b.is_infinite();
        let a0 = a;
        if binf {
            a = 0.0;
            b = 1.0;
        }

        let h0 = base_step_f64();
        let zero = if log { T::neg_inf() } else { T::zero() };

        Ok(Self {
            a,
            b,
            a0,
            ab_same,
            a_or_b_nan,
            negative,
            abinf,
            ainf,
            binf,
            log,
            minlevel,
            maxiter,
            atol,
            rtol,
            h0,
            phase: Phase::Probe,
            level: minlevel,
            nit: 0,
            nfev: 0,
            h: h0,
            sn: zero,
            sk: Vec::new(),
            aerr: f64::NAN,
            status: TanhSinhStatus::MaxLevel,
            xr0: f64::NEG_INFINITY,
            fr0: T::nan(),
            wr0: 0.0,
            xl0: f64::INFINITY,
            fl0: T::nan(),
            wl0: 0.0,
            d4: 0.0,
            pair_cache: PairCache::new(h0),
            work_xj: Vec::new(),
            work_wj: Vec::new(),
            eval_xs: vec![probe_c],
            fjwj: Vec::new(),
            has_estimate: false,
        })
    }

    /// Returns either the next batch of abscissae to evaluate or the final result.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_integrate::{TanhSinhConfig, TanhSinhState, TanhSinhStep};
    ///
    /// let state = TanhSinhState::<f64>::new(0.0, 1.0, &TanhSinhConfig::default())?;
    /// let TanhSinhStep::Evaluate(xs) = state.ask() else { unreachable!() };
    /// assert_eq!(xs, &[0.5]);
    /// # Ok::<(), tsci_integrate::ConfigError>(())
    /// ```
    pub fn ask(&self) -> TanhSinhStep<'_, T> {
        match self.phase {
            Phase::Probe | Phase::Level => TanhSinhStep::Evaluate(&self.eval_xs),
            Phase::Done => TanhSinhStep::Done(self.build_result()),
        }
    }

    /// Supplies the integrand values corresponding to the latest [`TanhSinhStep::Evaluate`] batch.
    ///
    /// # Errors
    ///
    /// Returns [`TellError::AlreadyFinished`] if the state has already terminated, or
    /// [`TellError::LengthMismatch`] if `values.len()` does not match the active batch length.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_integrate::{TanhSinhConfig, TanhSinhState, TanhSinhStep};
    ///
    /// let mut state = TanhSinhState::<f64>::new(0.0, 1.0, &TanhSinhConfig::default())?;
    /// if let TanhSinhStep::Evaluate(xs) = state.ask() {
    ///     let vals: Vec<f64> = xs.iter().copied().collect();
    ///     state.tell(&vals)?;
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn tell(&mut self, values: &[T]) -> Result<(), TellError> {
        if self.phase == Phase::Done {
            return Err(TellError::AlreadyFinished);
        }
        if values.len() != self.eval_xs.len() {
            return Err(TellError::LengthMismatch {
                expected: self.eval_xs.len(),
                actual: values.len(),
            });
        }

        match self.phase {
            Phase::Probe => {
                self.nfev += 1;
                let f0 = values[0];
                if self.a_or_b_nan || f0.is_nan_val() {
                    self.sn = T::nan();
                }
                self.has_estimate = true;

                // Termination check at nit == 0 (mirrors SciPy lines 440-467).
                if self.ab_same {
                    if self.sn.is_nan_val() {
                        self.sn = T::nan();
                        self.aerr = f64::NAN;
                    } else {
                        self.sn = if self.log { T::neg_inf() } else { T::zero() };
                        self.aerr = if self.log { f64::NEG_INFINITY } else { 0.0 };
                    }
                    self.status = TanhSinhStatus::Converged;
                    self.phase = Phase::Done;
                    return Ok(());
                }

                if self.is_sn_invalid() {
                    self.status = TanhSinhStatus::NonFiniteValue;
                    self.phase = Phase::Done;
                    return Ok(());
                }

                self.prepare_level_abscissae();
                self.phase = Phase::Level;
                Ok(())
            }
            Phase::Level => {
                self.nfev += values.len();
                self.process_level_values(values);
                self.nit += 1;
                self.has_estimate = true;

                let (rerr, aerr) = self.estimate_error();
                self.aerr = aerr;

                if rerr < self.rtol || aerr < self.atol {
                    self.status = TanhSinhStatus::Converged;
                    self.phase = Phase::Done;
                    return Ok(());
                }

                if self.is_sn_invalid() {
                    self.status = TanhSinhStatus::NonFiniteValue;
                    self.phase = Phase::Done;
                    return Ok(());
                }

                if self.nit >= self.maxiter {
                    self.status = TanhSinhStatus::MaxLevel;
                    self.phase = Phase::Done;
                    return Ok(());
                }

                // Advance to next level (mirrors `post_termination_check`).
                self.sk.push(self.sn);
                self.level += 1;
                self.prepare_level_abscissae();
                Ok(())
            }
            Phase::Done => Err(TellError::AlreadyFinished),
        }
    }

    /// Returns the most recent level-by-level estimate (after at least one probe
    /// or level has been answered), or `None` before the initial probe has been answered.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_integrate::{TanhSinhConfig, TanhSinhState, TanhSinhStep};
    ///
    /// let mut state = TanhSinhState::<f64>::new(0.0, 1.0, &TanhSinhConfig::default().with_minlevel(0).with_maxlevel(2))?;
    /// assert!(state.current_estimate().is_none());
    /// if let TanhSinhStep::Evaluate(xs) = state.ask() {
    ///     let vals = vec![0.5; xs.len()];
    ///     state.tell(&vals).unwrap();
    /// }
    /// assert!(state.current_estimate().is_some());
    /// # Ok::<(), tsci_integrate::ConfigError>(())
    /// ```
    pub fn current_estimate(&self) -> Option<TanhSinhResult<T>> {
        if self.has_estimate {
            Some(self.build_result())
        } else {
            None
        }
    }

    fn is_sn_invalid(&self) -> bool {
        if self.log {
            let re = self.sn.real_part();
            (re.is_infinite() && re > 0.0) || self.sn.is_nan_val()
        } else {
            !self.sn.is_finite_val()
        }
    }

    fn build_result(&self) -> TanhSinhResult<T> {
        let mut integral = self.sn;
        if self.negative {
            if self.log {
                integral = integral.add_i_pi();
            } else {
                integral = integral.neg_val();
            }
        }
        let maxlevel = if self.nit == 0 {
            None
        } else {
            Some(self.minlevel + self.nit - 1)
        };
        TanhSinhResult {
            integral,
            error: self.aerr,
            status: self.status,
            success: self.status.is_converged(),
            maxlevel,
            nfev: self.nfev,
        }
    }

    fn prepare_level_abscissae(&mut self) {
        self.h = self.h0 / ((1usize << self.level) as f64);
        let inclusive = self.level == self.minlevel;
        let (xjc, wj) = self.pair_cache.pairs(self.level, inclusive);
        let half = xjc.len();
        let total = 2 * half;

        self.work_xj.clear();
        self.work_xj.reserve(total);
        self.work_wj.clear();
        self.work_wj.reserve(total);

        let alpha = (self.b - self.a) * 0.5;
        // Right half: -alpha * xjc + b
        for &c in xjc {
            self.work_xj.push(-alpha * c + self.b);
        }
        // Left half: alpha * xjc + a
        for &c in xjc {
            self.work_xj.push(alpha * c + self.a);
        }
        // Weights for right and left halves, zeroing boundary points.
        for (&x, &w) in self.work_xj.iter().zip(wj.iter().chain(wj.iter())) {
            let wa = if x <= self.a || x >= self.b {
                0.0
            } else {
                w * alpha
            };
            self.work_wj.push(wa);
        }

        // Apply improper-integral substitutions to build `eval_xs`.
        self.eval_xs.clear();
        self.eval_xs.reserve(total);
        for &t in &self.work_xj {
            let mut x = t;
            if self.abinf {
                x = t / (1.0 - t * t);
            }
            if self.binf {
                x = 1.0 / x - 1.0 + self.a0;
            }
            if self.ainf {
                x = -x;
            }
            self.eval_xs.push(x);
        }
    }

    fn process_level_values(&mut self, values: &[T]) {
        let total = values.len();
        let half = total / 2;

        // Apply Jacobian weights for improper-integral substitutions.
        let mut fj: Vec<T> = values.to_vec();
        if self.abinf {
            for (val, &t) in fj.iter_mut().zip(&self.work_xj) {
                let t2 = t * t;
                if self.log {
                    let jac = (1.0 + t2).ln() - 2.0 * (1.0 - t2).ln();
                    *val = val.add_real(jac);
                } else {
                    let denom = 1.0 - t2;
                    let jac = (1.0 + t2) / (denom * denom);
                    *val = val.scale_real(jac);
                }
            }
        }
        if self.binf {
            for (val, &t) in fj.iter_mut().zip(&self.work_xj) {
                if self.log {
                    *val = val.add_real(-2.0 * t.ln());
                } else {
                    *val = val.scale_real(t.powi(-2));
                }
            }
        }

        // Split right (0..half) and left (half..total) to track extreme valid terms
        // and replace invalid (non-finite or zero-weight) values (SciPy `_euler_maclaurin_sum`).
        let mut invalid_r = vec![false; half];
        let mut best_xr = f64::NEG_INFINITY;
        let mut best_ir: Option<usize> = None;
        for i in 0..half {
            let inv = !fj[i].is_finite_val() || self.work_wj[i] == 0.0;
            invalid_r[i] = inv;
            if !inv {
                let x = self.work_xj[i];
                if best_ir.is_none() || x > best_xr {
                    best_xr = x;
                    best_ir = Some(i);
                }
            }
        }
        if let Some(ir) = best_ir
            && best_xr > self.xr0
        {
            self.xr0 = best_xr;
            self.fr0 = fj[ir];
            self.wr0 = self.work_wj[ir];
        }

        let mut invalid_l = vec![false; half];
        let mut best_xl = f64::INFINITY;
        let mut best_il: Option<usize> = None;
        for (i, inv_slot) in invalid_l.iter_mut().enumerate() {
            let idx = half + i;
            let inv = !fj[idx].is_finite_val() || self.work_wj[idx] == 0.0;
            *inv_slot = inv;
            if !inv {
                let x = self.work_xj[idx];
                if best_il.is_none() || x < best_xl {
                    best_xl = x;
                    best_il = Some(i);
                }
            }
        }
        if let Some(il) = best_il
            && best_xl < self.xl0
        {
            self.xl0 = best_xl;
            self.fl0 = fj[half + il];
            self.wl0 = self.work_wj[half + il];
        }

        // Compute d4: magnitude of leftmost or rightmost extreme term.
        if self.log {
            let flwl0 = self.fl0.add_real(self.wl0.ln()).real_part();
            let frwr0 = self.fr0.add_real(self.wr0.ln()).real_part();
            self.d4 = nan_max(flwl0, frwr0);
        } else {
            let flwl0 = self.fl0.scale_real(self.wl0).abs_val();
            let frwr0 = self.fr0.scale_real(self.wr0).abs_val();
            self.d4 = nan_max(flwl0, frwr0);
        }

        // Replace invalid function values with nearest valid extreme value.
        for i in 0..half {
            if invalid_r[i] {
                fj[i] = self.fr0;
            }
            if invalid_l[i] {
                fj[half + i] = self.fl0;
            }
        }

        // Compute fjwj and Euler-Maclaurin sum for this level.
        self.fjwj.clear();
        self.fjwj.reserve(total);
        if self.log {
            for (&fval, &w) in fj.iter().zip(&self.work_wj) {
                self.fjwj.push(fval.add_real(w.ln()));
            }
            let sn_level = T::logsumexp_shifted_slice(&self.fjwj, self.h.ln());
            self.sn = if let Some(&snm1) = self.sk.last() {
                T::logsumexp_pair(snm1.add_real(-LN_2), sn_level)
            } else {
                sn_level
            };
        } else {
            for (&fval, &w) in fj.iter().zip(&self.work_wj) {
                self.fjwj.push(fval.scale_real(w));
            }
            let sn_level = pairwise_sum(&self.fjwj).scale_real(self.h);
            self.sn = if let Some(&snm1) = self.sk.last() {
                snm1.scale_real(0.5).add_val(sn_level)
            } else {
                sn_level
            };
        }
    }

    fn sub_level_sum(&self, n_x: usize, h_sub: f64) -> T {
        let half = self.fjwj.len() / 2;
        if self.log {
            let mut sub = Vec::with_capacity(2 * n_x);
            sub.extend_from_slice(&self.fjwj[..n_x]);
            sub.extend_from_slice(&self.fjwj[half..half + n_x]);
            T::logsumexp_slice(&sub).add_real(h_sub.ln())
        } else {
            let sum =
                pairwise_sum(&self.fjwj[..n_x]).add_val(pairwise_sum(&self.fjwj[half..half + n_x]));
            sum.scale_real(h_sub)
        }
    }

    fn estimate_error(&mut self) -> (f64, f64) {
        if self.level == 0 || self.nit == 0 {
            return (f64::NAN, f64::NAN);
        }

        // Jumpstart backfill for Snm1 when starting at minlevel >= 1.
        if self.sk.is_empty() {
            let h_prev = 2.0 * self.h;
            let n_x = self.pair_cache.indices[self.level];
            let snm1 = self.sub_level_sum(n_x, h_prev);
            self.sk.push(snm1);
        }

        if self.level == 1 {
            return (f64::NAN, f64::NAN);
        }

        // Jumpstart backfill for Snm2 when starting at minlevel >= 2.
        if self.sk.len() < 2 {
            let h_prev2 = 4.0 * self.h;
            let n_x = self.pair_cache.indices[self.level - 1];
            let snm2 = self.sub_level_sum(n_x, h_prev2);
            self.sk.insert(0, snm2);
        }

        let len = self.sk.len();
        let snm2 = self.sk[len - 2];
        let snm1 = self.sk[len - 1];
        let e1 = f64::EPSILON;

        if self.log {
            let log_e1 = e1.ln();
            let sn_c = self.sn.to_complex();
            let snm1_neg = snm1.to_complex() + Complex::new(0.0, PI);
            let snm2_neg = snm2.to_complex() + Complex::new(0.0, PI);
            let d1 = logsumexp_complex(&[sn_c, snm1_neg]).re;
            let d2 = logsumexp_complex(&[sn_c, snm2_neg]).re;

            let mut max_fjwj = f64::NEG_INFINITY;
            for &v in &self.fjwj {
                max_fjwj = nan_max(max_fjwj, v.real_part());
            }
            let d3 = log_e1 + max_fjwj;
            let d4 = self.d4;
            let d5 = log_e1 + self.sn.real_part();
            let temp = if d1 > f64::NEG_INFINITY {
                (d1 * d1) / d2
            } else {
                f64::NEG_INFINITY
            };
            let ds_max = nan_max(nan_max(temp, 2.0 * d1), nan_max(d3, d4));
            let aerr = nan_clip(ds_max, d5, d1);
            let rerr = aerr - self.sn.real_part();
            (rerr, aerr)
        } else {
            let d1 = self.sn.sub_val(snm1).abs_val();
            let d2 = self.sn.sub_val(snm2).abs_val();
            let mut max_fjwj = f64::NEG_INFINITY;
            for &v in &self.fjwj {
                max_fjwj = nan_max(max_fjwj, v.abs_val());
            }
            let d3 = e1 * max_fjwj;
            let d4 = self.d4;
            let d5 = e1 * self.sn.abs_val();
            let temp = if d1 > 0.0 {
                d1.powf(d1.ln() / d2.ln())
            } else {
                0.0
            };
            let ds_max = nan_max(nan_max(temp, d1 * d1), nan_max(d3, d4));
            let aerr = nan_clip(ds_max, d5, d1);
            let rerr = aerr / self.sn.abs_val();
            (rerr, aerr)
        }
    }
}

/// Integrates a scalar closure `f` over `[a, b]` using tanh-sinh quadrature.
///
/// # Errors
///
/// Returns [`ConfigError`] if `config` or the `(a, b, log)` combination is invalid.
///
/// # Examples
///
/// ```
/// use tsci_integrate::{tanhsinh, TanhSinhConfig};
///
/// let res = tanhsinh(|t: f64| t.sqrt() * t.ln(), 0.0, 1.0, &TanhSinhConfig::default())?;
/// assert!(res.success);
/// assert!((res.integral + 4.0 / 9.0).abs() < 1e-12);
/// # Ok::<(), tsci_integrate::ConfigError>(())
/// ```
pub fn tanhsinh<T, F>(
    mut f: F,
    a: f64,
    b: f64,
    config: &TanhSinhConfig,
) -> Result<TanhSinhResult<T>, ConfigError>
where
    T: QuadratureValue,
    F: FnMut(f64) -> T,
{
    tanhsinh_batch(
        |xs, out| {
            for (dst, &x) in out.iter_mut().zip(xs) {
                *dst = f(x);
            }
        },
        a,
        b,
        config,
    )
}

/// Integrates a batched closure `f(xs, out)` over `[a, b]` using tanh-sinh quadrature.
///
/// # Errors
///
/// Returns [`ConfigError`] if `config` or the `(a, b, log)` combination is invalid.
///
/// # Examples
///
/// ```
/// use tsci_integrate::{tanhsinh_batch, TanhSinhConfig};
///
/// let res = tanhsinh_batch(
///     |xs, out: &mut [f64]| {
///         for (y, &x) in out.iter_mut().zip(xs) {
///             *y = (-x * x).exp();
///         }
///     },
///     f64::NEG_INFINITY,
///     f64::INFINITY,
///     &TanhSinhConfig::default(),
/// )?;
/// assert!(res.success);
/// assert!((res.integral - std::f64::consts::PI.sqrt()).abs() < 1e-12);
/// # Ok::<(), tsci_integrate::ConfigError>(())
/// ```
pub fn tanhsinh_batch<T, F>(
    mut f: F,
    a: f64,
    b: f64,
    config: &TanhSinhConfig,
) -> Result<TanhSinhResult<T>, ConfigError>
where
    T: QuadratureValue,
    F: FnMut(&[f64], &mut [T]),
{
    let mut state = TanhSinhState::<T>::new(a, b, config)?;
    let mut buf: Vec<T> = Vec::new();
    loop {
        match state.ask() {
            TanhSinhStep::Evaluate(xs) => {
                buf.resize(xs.len(), T::zero());
                f(xs, &mut buf);
                let _ = state.tell(&buf);
            }
            TanhSinhStep::Done(res) => return Ok(res),
        }
    }
}
