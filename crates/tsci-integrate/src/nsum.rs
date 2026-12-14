//! Numerical series summation with an integral tail bound (`nsum`).
//!
//! Ported from SciPy v1.16.3 (commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`),
//! `scipy/integrate/_tanhsinh.py` (`nsum`, `_nsum_iv`, `_direct`,
//! `_integral_bound`).
//! Upstream license: `LICENSE-BSD-3-Clause-scipy`.

use std::f64::consts::{LN_2, PI};

use num_complex::Complex;

use crate::error::{ConfigError, TellError};
use crate::logsumexp::{logsumexp_complex, logsumexp_real};
use crate::tanhsinh::{
    validate_tolerance, TanhSinhConfig, TanhSinhResult, TanhSinhState, TanhSinhStatus, TanhSinhStep,
};

/// Configuration for [`nsum`], [`nsum_batch`], and [`NSumState`].
///
/// `Default` matches SciPy 1.16.3 defaults: `step = 1.0`, `log = false`,
/// `maxterms = 1 << 20`, `atol = None` (`0.0` in linear mode, `-inf` in log mode),
/// `rtol = None` (`sqrt(eps)` in linear mode, `0.5 * ln(eps)` in log mode).
///
/// # Examples
///
/// ```
/// use tsci_integrate::NSumConfig;
///
/// let cfg = NSumConfig::default()
///     .with_step(2.0)
///     .with_maxterms(1000)
///     .with_atol(1e-8);
/// assert_eq!(cfg.step, 2.0);
/// assert_eq!(cfg.maxterms, 1000);
/// assert_eq!(cfg.atol, Some(1e-8));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NSumConfig {
    /// Positive finite step between summed terms (default `1.0`).
    pub step: f64,
    /// If `true`, the summand returns the natural logarithm of each term and
    /// tolerances/results are expressed in log space.
    pub log: bool,
    /// Maximum number of terms evaluated by direct summation (default `1 << 20`).
    pub maxterms: usize,
    /// Optional absolute tolerance (default `0.0` if `!log`, `-inf` if `log`).
    pub atol: Option<f64>,
    /// Optional relative tolerance (default `sqrt(eps)` if `!log`, `0.5 * ln(eps)` if `log`).
    pub rtol: Option<f64>,
}

impl Default for NSumConfig {
    fn default() -> Self {
        Self {
            step: 1.0,
            log: false,
            maxterms: 1 << 20,
            atol: None,
            rtol: None,
        }
    }
}

impl NSumConfig {
    /// Sets the step between consecutive summed terms.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_integrate::NSumConfig;
    ///
    /// let cfg = NSumConfig::default().with_step(0.5);
    /// assert_eq!(cfg.step, 0.5);
    /// ```
    pub const fn with_step(mut self, step: f64) -> Self {
        self.step = step;
        self
    }

    /// Sets log-space summation mode.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_integrate::NSumConfig;
    ///
    /// let cfg = NSumConfig::default().with_log(true);
    /// assert!(cfg.log);
    /// ```
    pub const fn with_log(mut self, log: bool) -> Self {
        self.log = log;
        self
    }

    /// Sets the maximum number of directly summed terms.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_integrate::NSumConfig;
    ///
    /// let cfg = NSumConfig::default().with_maxterms(500);
    /// assert_eq!(cfg.maxterms, 500);
    /// ```
    pub const fn with_maxterms(mut self, maxterms: usize) -> Self {
        self.maxterms = maxterms;
        self
    }

    /// Sets the absolute tolerance.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_integrate::NSumConfig;
    ///
    /// let cfg = NSumConfig::default().with_atol(1e-6);
    /// assert_eq!(cfg.atol, Some(1e-6));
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
    /// use tsci_integrate::NSumConfig;
    ///
    /// let cfg = NSumConfig::default().with_rtol(1e-12);
    /// assert_eq!(cfg.rtol, Some(1e-12));
    /// ```
    pub const fn with_rtol(mut self, rtol: f64) -> Self {
        self.rtol = Some(rtol);
        self
    }
}

/// Termination status of [`nsum`] / [`NSumState`].
///
/// # Examples
///
/// ```
/// use tsci_integrate::NSumStatus;
///
/// assert!(NSumStatus::Converged.is_converged());
/// assert_eq!(NSumStatus::Converged.code(), 0);
/// assert_eq!(NSumStatus::InvalidInput.code(), -1);
/// assert_eq!(NSumStatus::MaxLevel.code(), -2);
/// assert_eq!(NSumStatus::NonFiniteValue.code(), -3);
/// assert_eq!(NSumStatus::MaxTerms.code(), -4);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NSumStatus {
    /// Converged to the requested tolerances (SciPy status `0`).
    Converged,
    /// Invalid `a`, `b`, or `step` (SciPy status `-1`).
    InvalidInput,
    /// Tail numerical integration reached its level limit (SciPy status `-2`).
    MaxLevel,
    /// Non-finite value encountered (SciPy status `-3`).
    NonFiniteValue,
    /// Last partial-sum term still exceeds tolerance or summand is not decreasing (SciPy status `-4`).
    MaxTerms,
}

impl NSumStatus {
    /// Returns `true` when the status is [`NSumStatus::Converged`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_integrate::NSumStatus;
    ///
    /// assert!(NSumStatus::Converged.is_converged());
    /// assert!(!NSumStatus::MaxTerms.is_converged());
    /// ```
    pub const fn is_converged(self) -> bool {
        matches!(self, Self::Converged)
    }

    /// Returns SciPy's integer status code (`0`, `-1`, `-2`, `-3`, or `-4`).
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_integrate::NSumStatus;
    ///
    /// assert_eq!(NSumStatus::MaxTerms.code(), -4);
    /// ```
    pub const fn code(self) -> i32 {
        match self {
            Self::Converged => 0,
            Self::InvalidInput => -1,
            Self::MaxLevel => -2,
            Self::NonFiniteValue => -3,
            Self::MaxTerms => -4,
        }
    }
}

/// Result returned by [`nsum`], [`nsum_batch`], or [`NSumStep::Done`].
///
/// # Examples
///
/// ```
/// use tsci_integrate::{nsum, NSumConfig, NSumStatus};
///
/// let res = nsum(|k| 1.0 / (k * k), 1.0, 10.0, &NSumConfig::default())?;
/// assert!(res.success);
/// assert_eq!(res.status, NSumStatus::Converged);
/// assert!((res.sum - 1.549_767_731_166_540_8).abs() < 1e-14);
/// # Ok::<(), tsci_integrate::ConfigError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NSumResult {
    /// Estimated value of the sum (or log-sum when `log = true`).
    pub sum: f64,
    /// Estimated absolute error (or log absolute error when `log = true`).
    pub error: f64,
    /// Termination status.
    pub status: NSumStatus,
    /// `true` iff `status == NSumStatus::Converged`.
    pub success: bool,
    /// Total number of summand evaluations performed.
    pub nfev: usize,
}

/// Next action requested by [`NSumState::ask`].
///
/// # Examples
///
/// ```
/// use tsci_integrate::{NSumConfig, NSumState, NSumStep};
///
/// let state = NSumState::new(1.0, 10.0, &NSumConfig::default())?;
/// assert!(matches!(state.ask(), NSumStep::Evaluate(_)));
/// # Ok::<(), tsci_integrate::ConfigError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NSumStep<'a> {
    /// Evaluate the summand at each point in the slice and pass the results to [`NSumState::tell`].
    Evaluate(&'a [f64]),
    /// Summation terminated with the final result.
    Done(NSumResult),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DomainTransform {
    Identity,
    Negate,
    FoldZero,
}

#[derive(Clone, Debug)]
struct IntegralBoundData {
    a: f64,
    b: f64,
    step: f64,
    tol: f64,
    i_skip: bool,
    status: NSumStatus,
    n_steps_list: Vec<usize>,
    fks: Vec<f64>,
    nt: usize,
    i_fk_insufficient: bool,
    k: f64,
    left: f64,
    left_error: f64,
    right_res: Option<TanhSinhResult<f64>>,
}

#[derive(Clone, Debug)]
enum Phase {
    InitialProbe,
    DirectSum,
    LowerBound {
        inner: Box<TanhSinhState<f64>>,
        data: IntegralBoundData,
    },
    ProbeKs {
        data: IntegralBoundData,
    },
    ProbeKsp1 {
        data: IntegralBoundData,
    },
    DirectLeft {
        data: IntegralBoundData,
    },
    RightIntegral {
        inner: Box<TanhSinhState<f64>>,
        data: IntegralBoundData,
    },
    EndpointFb {
        data: IntegralBoundData,
    },
    Done(NSumResult),
}

fn map_tanhsinh_status(st: TanhSinhStatus) -> NSumStatus {
    match st {
        TanhSinhStatus::Converged => NSumStatus::Converged,
        TanhSinhStatus::MaxLevel => NSumStatus::MaxLevel,
        TanhSinhStatus::NonFiniteValue => NSumStatus::NonFiniteValue,
    }
}

fn pairwise_sum_f64(slice: &[f64]) -> f64 {
    const LEAF: usize = 16;
    if slice.len() <= LEAF {
        let mut acc = 0.0_f64;
        for &v in slice {
            acc += v;
        }
        acc
    } else {
        let mid = slice.len() / 2;
        pairwise_sum_f64(&slice[..mid]) + pairwise_sum_f64(&slice[mid..])
    }
}

fn build_n_steps_list(maxterms: usize) -> Vec<usize> {
    let mut out = Vec::new();
    if maxterms > 0 {
        let log2maxterms = maxterms.ilog2();
        for p in 0..log2maxterms {
            out.push(1usize << p);
        }
    }
    out.push(maxterms);
    out
}

/// Ask/tell state machine for series summation over batches of points.
///
/// # Examples
///
/// ```
/// use tsci_integrate::{NSumConfig, NSumState, NSumStep};
///
/// let mut state = NSumState::new(1.0, f64::INFINITY, &NSumConfig::default())?;
/// let res = loop {
///     match state.ask() {
///         NSumStep::Evaluate(xs) => {
///             let vals: Vec<f64> = xs.iter().map(|&k| 1.0 / (k * k)).collect();
///             state.tell(&vals).unwrap();
///         }
///         NSumStep::Done(res) => break res,
///     }
/// };
/// assert!(res.success);
/// assert!((res.sum - std::f64::consts::PI.powi(2) / 6.0).abs() < 1e-10);
/// # Ok::<(), tsci_integrate::ConfigError>(())
/// ```
#[derive(Clone, Debug)]
pub struct NSumState {
    a: f64,
    b: f64,
    step: f64,
    valid_abstep: bool,
    nterms: f64,
    log: bool,
    maxterms: usize,
    atol: f64,
    rtol: f64,
    transform: DomainTransform,
    nfev: usize,
    inner_xs: Vec<f64>,
    eval_xs: Vec<f64>,
    phase: Phase,
}

impl NSumState {
    /// Creates a new series-summation state machine for summing over `[a, b]`
    /// with step `config.step`.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::InvalidTolerance`] if `atol` or `rtol` is invalid.
    /// Invalid `a`, `b`, or `step` values are reported in [`NSumResult::status`]
    /// as [`NSumStatus::InvalidInput`] (matching SciPy), rather than as a
    /// [`ConfigError`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_integrate::{NSumConfig, NSumState, NSumStep};
    ///
    /// let state = NSumState::new(1.0, 10.0, &NSumConfig::default())?;
    /// let NSumStep::Evaluate(xs) = state.ask() else { unreachable!() };
    /// assert_eq!(xs, &[1.0]);
    /// # Ok::<(), tsci_integrate::ConfigError>(())
    /// ```
    pub fn new(a: f64, b: f64, config: &NSumConfig) -> Result<Self, ConfigError> {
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
                    0.5 * f64::EPSILON.ln()
                } else {
                    f64::EPSILON.sqrt()
                }
            }
        };

        let step = config.step;
        let valid_b = b >= a;
        let valid_step = step.is_finite() && step > 0.0;
        let valid_abstep = valid_b && valid_step;

        let nterms = ((b - a) / step).floor();
        let b_adj = if nterms.is_finite() {
            a + nterms * step
        } else {
            b
        };

        Ok(Self {
            a,
            b: b_adj,
            step,
            valid_abstep,
            nterms,
            log,
            maxterms: config.maxterms,
            atol,
            rtol,
            transform: DomainTransform::Identity,
            nfev: 0,
            inner_xs: vec![a],
            eval_xs: vec![a],
            phase: Phase::InitialProbe,
        })
    }

    /// Returns either the next batch of points to evaluate or the final result.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_integrate::{NSumConfig, NSumState, NSumStep};
    ///
    /// let state = NSumState::new(1.0, 5.0, &NSumConfig::default())?;
    /// assert!(matches!(state.ask(), NSumStep::Evaluate(&[1.0])));
    /// # Ok::<(), tsci_integrate::ConfigError>(())
    /// ```
    pub fn ask(&self) -> NSumStep<'_> {
        match &self.phase {
            Phase::Done(res) => NSumStep::Done(*res),
            _ => NSumStep::Evaluate(&self.eval_xs),
        }
    }

    /// Supplies the summand values corresponding to the latest [`NSumStep::Evaluate`] batch.
    ///
    /// # Errors
    ///
    /// Returns [`TellError::AlreadyFinished`] if the state has already terminated, or
    /// [`TellError::LengthMismatch`] if `values.len()` does not match the active batch length.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_integrate::{NSumConfig, NSumState, NSumStep};
    ///
    /// let mut state = NSumState::new(1.0, 5.0, &NSumConfig::default())?;
    /// if let NSumStep::Evaluate(xs) = state.ask() {
    ///     let vals: Vec<f64> = xs.iter().map(|&k| 1.0 / (k * k)).collect();
    ///     state.tell(&vals)?;
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn tell(&mut self, values: &[f64]) -> Result<(), TellError> {
        if matches!(self.phase, Phase::Done(_)) {
            return Err(TellError::AlreadyFinished);
        }
        if values.len() != self.eval_xs.len() {
            return Err(TellError::LengthMismatch {
                expected: self.eval_xs.len(),
                actual: values.len(),
            });
        }
        self.nfev += values.len();

        let phase = std::mem::replace(&mut self.phase, Phase::InitialProbe);
        match phase {
            Phase::InitialProbe => {
                self.handle_initial_probe();
            }
            Phase::DirectSum => {
                let (sum, error) = self.sum_direct(values);
                let status = if sum.is_finite() {
                    NSumStatus::Converged
                } else {
                    NSumStatus::NonFiniteValue
                };
                self.phase = Phase::Done(NSumResult {
                    sum,
                    error,
                    status,
                    success: status.is_converged(),
                    nfev: self.nfev,
                });
            }
            Phase::LowerBound {
                mut inner,
                mut data,
            } => {
                let inner_vals = self.untransform_values(values);
                let _ = inner.tell(&inner_vals);
                match inner.ask() {
                    TanhSinhStep::Evaluate(xs) => {
                        let next_xs = xs.to_vec();
                        self.set_inner_batch(&next_xs);
                        self.phase = Phase::LowerBound { inner, data };
                    }
                    TanhSinhStep::Done(lb) => {
                        let mut tol = if self.log {
                            logsumexp_real(&[self.atol, self.rtol + lb.integral])
                        } else {
                            self.atol + self.rtol * lb.integral
                        };
                        let i_skip = lb.status == TanhSinhStatus::NonFiniteValue;
                        if i_skip {
                            tol = f64::NAN;
                        }
                        data.tol = tol;
                        data.i_skip = i_skip;
                        data.status = map_tanhsinh_status(lb.status);

                        let ks: Vec<f64> = data
                            .n_steps_list
                            .iter()
                            .map(|&n| data.a + (n as f64) * data.step)
                            .collect();
                        self.set_inner_batch(&ks);
                        self.phase = Phase::ProbeKs { data };
                    }
                }
            }
            Phase::ProbeKs { mut data } => {
                data.fks = self.untransform_values(values);
                let ksp1: Vec<f64> = data
                    .n_steps_list
                    .iter()
                    .map(|&n| data.a + (n as f64) * data.step + data.step)
                    .collect();
                self.set_inner_batch(&ksp1);
                self.phase = Phase::ProbeKsp1 { data };
            }
            Phase::ProbeKsp1 { mut data } => {
                let fksp1 = self.untransform_values(values);
                let mut n_insufficient = 0usize;
                for (&fk, &fkp1) in data.fks.iter().zip(&fksp1) {
                    if fk > data.tol || fkp1 > fk {
                        n_insufficient += 1;
                    }
                }
                let count = data.n_steps_list.len();
                data.nt = n_insufficient.min(count - 1);
                data.i_fk_insufficient = n_insufficient == count;
                let n_steps = data.n_steps_list[data.nt];
                data.k = data.a + (n_steps as f64) * data.step;

                let direct_steps = ((data.k - data.a) / data.step).round() as usize;
                if direct_steps > 0 {
                    let xs: Vec<f64> = (0..direct_steps)
                        .map(|i| data.a + (i as f64) * data.step)
                        .collect();
                    self.set_inner_batch(&xs);
                    self.phase = Phase::DirectLeft { data };
                } else {
                    // Zero terms in left direct sum (e.g. maxterms == 0).
                    let zero = if self.log { f64::NEG_INFINITY } else { 0.0 };
                    data.left = zero;
                    data.left_error = if self.log {
                        zero + f64::EPSILON.ln()
                    } else {
                        0.0
                    };
                    self.start_right_integral(data);
                }
            }
            Phase::DirectLeft { mut data } => {
                let inner_vals = self.untransform_values(values);
                let (left, left_error) = self.sum_direct(&inner_vals);
                data.left = left;
                data.left_error = left_error;
                if left.is_infinite() && left > 0.0 {
                    data.i_skip = true;
                    data.status = NSumStatus::NonFiniteValue;
                }
                self.start_right_integral(data);
            }
            Phase::RightIntegral {
                mut inner,
                mut data,
            } => {
                let inner_vals = self.untransform_values(values);
                let _ = inner.tell(&inner_vals);
                match inner.ask() {
                    TanhSinhStep::Evaluate(xs) => {
                        let next_xs = xs.to_vec();
                        self.set_inner_batch(&next_xs);
                        self.phase = Phase::RightIntegral { inner, data };
                    }
                    TanhSinhStep::Done(right) => {
                        data.right_res = Some(right);
                        if data.b.is_finite() {
                            self.set_inner_batch(&[data.b]);
                            self.phase = Phase::EndpointFb { data };
                        } else {
                            let fb = if self.log { f64::NEG_INFINITY } else { 0.0 };
                            self.finish_integral_bound(data, fb);
                        }
                    }
                }
            }
            Phase::EndpointFb { data } => {
                let inner_vals = self.untransform_values(values);
                let fb = inner_vals[0];
                self.finish_integral_bound(data, fb);
            }
            Phase::Done(res) => {
                self.phase = Phase::Done(res);
                return Err(TellError::AlreadyFinished);
            }
        }
        Ok(())
    }

    fn handle_initial_probe(&mut self) {
        let zero = if self.log { f64::NEG_INFINITY } else { 0.0 };

        // Branch i0 / i0b: invalid a, b, or step (mirrors SciPy lines 1182-1195).
        if !self.valid_abstep {
            if self.b < self.a {
                self.phase = Phase::Done(NSumResult {
                    sum: zero,
                    error: zero,
                    status: NSumStatus::Converged,
                    success: true,
                    nfev: self.nfev,
                });
            } else {
                self.phase = Phase::Done(NSumResult {
                    sum: f64::NAN,
                    error: f64::NAN,
                    status: NSumStatus::InvalidInput,
                    success: false,
                    nfev: self.nfev,
                });
            }
            return;
        }

        // Branch i1: direct sum evaluation.
        if self.nterms + 1.0 <= self.maxterms as f64 {
            let steps = ((self.b - self.a) / self.step).round() as usize + 1;
            let xs: Vec<f64> = (0..steps)
                .map(|i| self.a + (i as f64) * self.step)
                .collect();
            self.transform = DomainTransform::Identity;
            self.set_inner_batch(&xs);
            self.phase = Phase::DirectSum;
            return;
        }

        // Branches i2, i3, i4: integral tail bound.
        let (eff_a, eff_b, transform) = if self.a.is_finite() {
            (self.a, self.b, DomainTransform::Identity)
        } else if self.b.is_finite() {
            (-self.b, -self.a, DomainTransform::Negate)
        } else {
            (0.0, self.b, DomainTransform::FoldZero)
        };
        self.transform = transform;

        let ts_cfg = TanhSinhConfig::default()
            .with_log(self.log)
            .with_atol(self.atol)
            .with_rtol(self.rtol);
        // `atol` and `rtol` were already validated and `eff_a <= eff_b`.
        let Ok(inner) = TanhSinhState::<f64>::new(eff_a, eff_b, &ts_cfg) else {
            self.phase = Phase::Done(NSumResult {
                sum: f64::NAN,
                error: f64::NAN,
                status: NSumStatus::InvalidInput,
                success: false,
                nfev: self.nfev,
            });
            return;
        };

        let data = IntegralBoundData {
            a: eff_a,
            b: eff_b,
            step: self.step,
            tol: f64::NAN,
            i_skip: false,
            status: NSumStatus::Converged,
            n_steps_list: build_n_steps_list(self.maxterms),
            fks: Vec::new(),
            nt: 0,
            i_fk_insufficient: false,
            k: eff_a,
            left: zero,
            left_error: zero,
            right_res: None,
        };

        let next_xs = match inner.ask() {
            TanhSinhStep::Evaluate(xs) => xs.to_vec(),
            TanhSinhStep::Done(_) => Vec::new(),
        };
        self.set_inner_batch(&next_xs);
        self.phase = Phase::LowerBound {
            inner: Box::new(inner),
            data,
        };
    }

    fn start_right_integral(&mut self, data: IntegralBoundData) {
        let k_right = if data.i_skip { f64::NAN } else { data.k };
        let ts_cfg = TanhSinhConfig::default()
            .with_log(self.log)
            .with_atol(self.atol)
            .with_rtol(self.rtol);
        let Ok(inner) = TanhSinhState::<f64>::new(k_right, data.b, &ts_cfg) else {
            self.phase = Phase::Done(NSumResult {
                sum: f64::NAN,
                error: f64::NAN,
                status: NSumStatus::InvalidInput,
                success: false,
                nfev: self.nfev,
            });
            return;
        };
        let next_xs = match inner.ask() {
            TanhSinhStep::Evaluate(xs) => xs.to_vec(),
            TanhSinhStep::Done(_) => Vec::new(),
        };
        self.set_inner_batch(&next_xs);
        self.phase = Phase::RightIntegral {
            inner: Box::new(inner),
            data,
        };
    }

    fn finish_integral_bound(&mut self, data: IntegralBoundData, fb: f64) {
        let Some(right) = data.right_res else {
            self.phase = Phase::Done(NSumResult {
                sum: f64::NAN,
                error: f64::NAN,
                status: NSumStatus::NonFiniteValue,
                success: false,
                nfev: self.nfev,
            });
            return;
        };
        let fk = data.fks[data.nt];
        let (sum, error) = if self.log {
            let log_step = data.step.ln();
            let s = logsumexp_real(&[data.left, right.integral - log_step, fk - LN_2, fb - LN_2]);
            let e = logsumexp_complex(&[
                Complex::new(data.left_error, 0.0),
                Complex::new(right.error - log_step, 0.0),
                Complex::new(fk - LN_2, 0.0),
                Complex::new(fb - LN_2, PI),
            ])
            .re;
            (s, e)
        } else {
            let s = data.left + right.integral / data.step + fk * 0.5 + fb * 0.5;
            let e = data.left_error + right.error / data.step + fk * 0.5 - fb * 0.5;
            (s, e)
        };

        let mut status = if data.i_skip {
            data.status
        } else {
            map_tanhsinh_status(right.status)
        };
        if status == NSumStatus::Converged && data.i_fk_insufficient {
            status = NSumStatus::MaxTerms;
        }

        self.phase = Phase::Done(NSumResult {
            sum,
            error,
            status,
            success: status.is_converged(),
            nfev: self.nfev,
        });
    }

    fn sum_direct(&self, vals: &[f64]) -> (f64, f64) {
        if self.log {
            let s = logsumexp_real(vals);
            let e = s + f64::EPSILON.ln();
            (s, e)
        } else {
            let s = pairwise_sum_f64(vals);
            let e = f64::EPSILON * s.abs();
            (s, e)
        }
    }

    fn set_inner_batch(&mut self, xs: &[f64]) {
        self.inner_xs.clear();
        self.inner_xs.extend_from_slice(xs);
        self.eval_xs.clear();
        match self.transform {
            DomainTransform::Identity => {
                self.eval_xs.extend_from_slice(xs);
            }
            DomainTransform::Negate => {
                self.eval_xs.extend(xs.iter().map(|&x| -x));
            }
            DomainTransform::FoldZero => {
                self.eval_xs.reserve(2 * xs.len());
                self.eval_xs.extend_from_slice(xs);
                self.eval_xs.extend(xs.iter().map(|&x| -x));
            }
        }
    }

    fn untransform_values(&self, values: &[f64]) -> Vec<f64> {
        match self.transform {
            DomainTransform::Identity | DomainTransform::Negate => values.to_vec(),
            DomainTransform::FoldZero => {
                let m = self.inner_xs.len();
                let mut out = Vec::with_capacity(m);
                for i in 0..m {
                    let pos = values[i];
                    let neg = values[m + i];
                    let x = self.inner_xs[i];
                    let combined = if self.log {
                        let log_factor = if x == 0.0 { 0.5_f64.ln() } else { 0.0 };
                        logsumexp_real(&[pos, neg]) + log_factor
                    } else {
                        let factor = if x == 0.0 { 0.5 } else { 1.0 };
                        (pos + neg) * factor
                    };
                    out.push(combined);
                }
                out
            }
        }
    }
}

/// Evaluates a convergent finite or infinite series using direct summation and
/// an integral tail bound.
///
/// # Errors
///
/// Returns [`ConfigError::InvalidTolerance`] if `config.atol` or `config.rtol` is invalid.
///
/// # Examples
///
/// ```
/// use tsci_integrate::{nsum, NSumConfig};
///
/// let cfg = NSumConfig::default().with_step(2.0);
/// let res = nsum(|x| 1.0 / x - 1.0 / (x + 1.0), 1.0, f64::INFINITY, &cfg)?;
/// assert!(res.success);
/// assert!((res.sum - 2.0_f64.ln()).abs() < 1e-10);
/// # Ok::<(), tsci_integrate::ConfigError>(())
/// ```
pub fn nsum<F>(mut f: F, a: f64, b: f64, config: &NSumConfig) -> Result<NSumResult, ConfigError>
where
    F: FnMut(f64) -> f64,
{
    nsum_batch(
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

/// Evaluates a convergent finite or infinite series using a batched summand
/// closure `f(xs, out)`.
///
/// # Errors
///
/// Returns [`ConfigError::InvalidTolerance`] if `config.atol` or `config.rtol` is invalid.
///
/// # Examples
///
/// ```
/// use tsci_integrate::{nsum_batch, NSumConfig};
///
/// let res = nsum_batch(
///     |xs, out| {
///         for (y, &k) in out.iter_mut().zip(xs) {
///             *y = 1.0 / (k * k * k);
///         }
///     },
///     1.0,
///     f64::INFINITY,
///     &NSumConfig::default(),
/// )?;
/// assert!(res.success);
/// assert!((res.sum - 1.202_056_903_159_594_2).abs() < 1e-10);
/// # Ok::<(), tsci_integrate::ConfigError>(())
/// ```
pub fn nsum_batch<F>(
    mut f: F,
    a: f64,
    b: f64,
    config: &NSumConfig,
) -> Result<NSumResult, ConfigError>
where
    F: FnMut(&[f64], &mut [f64]),
{
    let mut state = NSumState::new(a, b, config)?;
    let mut buf: Vec<f64> = Vec::new();
    loop {
        match state.ask() {
            NSumStep::Evaluate(xs) => {
                buf.resize(xs.len(), 0.0);
                f(xs, &mut buf);
                let _ = state.tell(&buf);
            }
            NSumStep::Done(res) => return Ok(res),
        }
    }
}
