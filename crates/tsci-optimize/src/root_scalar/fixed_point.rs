//! Scalar fixed-point iteration.
//!
//! The scalar recurrence follows SciPy v1.16.3 (commit
//! `b9105ccc2237f57acb1060202cd77f6dd264fb34`),
//! `scipy/optimize/_minpack_py.py` (`fixed_point`, `_fixed_point_helper`,
//! and `_del2`). It supports ordinary iteration and Steffensen acceleration
//! with Aitken's Δ² process.

use super::state::RootTermination;

/// Fixed-point iteration mode.
///
/// # Examples
///
/// ```
/// use tsci_optimize::root_scalar::FixedPointMethod;
///
/// assert_eq!(FixedPointMethod::Del2, FixedPointMethod::Del2);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FixedPointMethod {
    /// Steffensen iteration with Aitken's Δ² acceleration.
    Del2,
    /// Unaccelerated repeated application of the function.
    Iteration,
}

/// Validated options for scalar [`fixed_point`].
///
/// # Examples
///
/// ```
/// use tsci_optimize::root_scalar::{FixedPointConfig, FixedPointMethod};
///
/// let cfg = FixedPointConfig::new(FixedPointMethod::Del2, 1e-8, 100)?;
/// assert_eq!(cfg.xtol(), 1e-8);
/// # Ok::<(), tsci_optimize::root_scalar::FixedPointError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FixedPointConfig {
    method: FixedPointMethod,
    xtol: f64,
    maxiter: usize,
    del2_fallback: bool,
}

impl FixedPointConfig {
    /// Builds configuration for scalar fixed-point iteration.
    ///
    /// # Errors
    ///
    /// Returns [`FixedPointError::InvalidTolerance`] when `xtol` is not
    /// positive and finite, or [`FixedPointError::ZeroMaxIter`] when the
    /// iteration limit is zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::root_scalar::{FixedPointConfig, FixedPointMethod};
    ///
    /// let cfg = FixedPointConfig::new(FixedPointMethod::Iteration, 1e-8, 100)?;
    /// assert_eq!(cfg.maxiter(), 100);
    /// # Ok::<(), tsci_optimize::root_scalar::FixedPointError>(())
    /// ```
    pub fn new(
        method: FixedPointMethod,
        xtol: f64,
        maxiter: usize,
    ) -> Result<Self, FixedPointError> {
        if !xtol.is_finite() || xtol <= 0.0 {
            return Err(FixedPointError::InvalidTolerance);
        }
        if maxiter == 0 {
            return Err(FixedPointError::ZeroMaxIter);
        }
        Ok(Self {
            method,
            xtol,
            maxiter,
            del2_fallback: false,
        })
    }

    /// Enables domain fallback for [`FixedPointMethod::Del2`] only.
    ///
    /// With this option, a finite extrapolation is evaluated before it is
    /// accepted, even on the last iteration. A non-finite result discards the
    /// extrapolation and accepts the already computed second plain iterate
    /// instead. Either accepted step counts as one iteration. Every requested
    /// evaluation counts once, including rejected trials; successful trial
    /// values are reused on the next iteration. Non-finite plain evaluations
    /// or extrapolated coordinates still terminate the solve.
    ///
    /// This option is off by default to preserve SciPy's call sequence.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::root_scalar::{fixed_point, FixedPointConfig, FixedPointMethod};
    ///
    /// let cfg = FixedPointConfig::new(FixedPointMethod::Del2, 1e-10, 500)?
    ///     .with_del2_fallback();
    /// let result = fixed_point(f64::sqrt, 0.001, &cfg)?;
    /// assert!((result.root - 1.0).abs() <= 1e-8);
    /// # Ok::<(), tsci_optimize::root_scalar::FixedPointError>(())
    /// ```
    #[must_use]
    pub const fn with_del2_fallback(mut self) -> Self {
        self.del2_fallback = true;
        self
    }

    /// Returns the selected fixed-point method.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::root_scalar::{FixedPointConfig, FixedPointMethod};
    ///
    /// let cfg = FixedPointConfig::new(FixedPointMethod::Del2, 1e-8, 100)?;
    /// assert_eq!(cfg.method(), FixedPointMethod::Del2);
    /// # Ok::<(), tsci_optimize::root_scalar::FixedPointError>(())
    /// ```
    pub const fn method(&self) -> FixedPointMethod {
        self.method
    }

    /// Returns the relative convergence tolerance.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::root_scalar::{FixedPointConfig, FixedPointMethod};
    ///
    /// let cfg = FixedPointConfig::new(FixedPointMethod::Del2, 1e-8, 100)?;
    /// assert_eq!(cfg.xtol(), 1e-8);
    /// # Ok::<(), tsci_optimize::root_scalar::FixedPointError>(())
    /// ```
    pub const fn xtol(&self) -> f64 {
        self.xtol
    }

    /// Returns the maximum number of fixed-point iterations.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::root_scalar::{FixedPointConfig, FixedPointMethod};
    ///
    /// let cfg = FixedPointConfig::new(FixedPointMethod::Del2, 1e-8, 100)?;
    /// assert_eq!(cfg.maxiter(), 100);
    /// # Ok::<(), tsci_optimize::root_scalar::FixedPointError>(())
    /// ```
    pub const fn maxiter(&self) -> usize {
        self.maxiter
    }
}

/// Why scalar fixed-point configuration or evaluation failed.
///
/// # Examples
///
/// ```
/// use tsci_optimize::root_scalar::{FixedPointConfig, FixedPointError, FixedPointMethod};
///
/// assert_eq!(FixedPointConfig::new(FixedPointMethod::Del2, 0.0, 100), Err(FixedPointError::InvalidTolerance));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum FixedPointError {
    /// The absolute or relative tolerance is invalid.
    #[error("xtol must be positive and finite")]
    InvalidTolerance,
    /// The iteration limit is zero.
    #[error("maxiter must be positive")]
    ZeroMaxIter,
    /// The initial value is non-finite.
    #[error("fixed-point initial value is non-finite")]
    NonFiniteInitialValue,
    /// There is no outstanding function request to answer.
    #[error("there is no pending fixed-point evaluation")]
    NoEvaluationPending,
}

/// Fixed-point result with call and iteration counts.
///
/// Counts follow SciPy by default. See [`FixedPointConfig::with_del2_fallback`]
/// for accounting with the optional safeguard.
///
/// # Examples
///
/// ```
/// use tsci_optimize::root_scalar::{FixedPointConfig, FixedPointMethod, fixed_point};
///
/// let cfg = FixedPointConfig::new(FixedPointMethod::Del2, 1e-8, 100)?;
/// let result = fixed_point(f64::sqrt, 1.05, &cfg)?;
/// assert!((result.root - 1.0).abs() < 1e-8);
/// # Ok::<(), tsci_optimize::root_scalar::FixedPointError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FixedPointReport {
    /// Approximate fixed point.
    pub root: f64,
    /// Number of completed fixed-point iterations.
    pub iterations: usize,
    /// Number of calls to the supplied function.
    pub function_calls: usize,
    /// Convergence or failure status.
    pub termination: RootTermination,
}

/// What a resumable fixed-point state needs next.
///
/// # Examples
///
/// ```
/// use tsci_optimize::root_scalar::{FixedPointConfig, FixedPointMethod, FixedPointState, FixedPointStep};
///
/// let cfg = FixedPointConfig::new(FixedPointMethod::Iteration, 1e-8, 100)?;
/// let state = FixedPointState::new(1.05, &cfg)?;
/// assert!(matches!(state.ask(), FixedPointStep::Evaluate { x: 1.05 }));
/// # Ok::<(), tsci_optimize::root_scalar::FixedPointError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FixedPointStep {
    /// Evaluate `g(x)` and pass the result to [`FixedPointState::tell`].
    Evaluate { x: f64 },
    /// The state has stopped.
    Done(FixedPointReport),
}

impl FixedPointStep {
    /// Returns the next point to evaluate, or `None` after completion.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::root_scalar::{FixedPointConfig, FixedPointMethod, FixedPointState};
    ///
    /// let config = FixedPointConfig::new(FixedPointMethod::Iteration, 1e-8, 100)?;
    /// let state = FixedPointState::new(1.05, &config)?;
    /// assert_eq!(state.ask().evaluation(), Some(1.05));
    /// # Ok::<(), tsci_optimize::root_scalar::FixedPointError>(())
    /// ```
    pub const fn evaluation(self) -> Option<f64> {
        match self {
            Self::Evaluate { x } => Some(x),
            Self::Done(_) => None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Phase {
    First,
    Second,
    Trial(f64),
}

/// Resumable scalar fixed-point state with no stored closure.
///
/// # Examples
///
/// ```
/// use tsci_optimize::root_scalar::{FixedPointConfig, FixedPointMethod, FixedPointState, FixedPointStep};
///
/// let cfg = FixedPointConfig::new(FixedPointMethod::Iteration, 1e-8, 100)?;
/// let mut state = FixedPointState::new(1.05, &cfg)?;
/// loop {
///     match state.ask() {
///         FixedPointStep::Evaluate { x } => { state.tell(&cfg, x.sqrt())?; }
///         FixedPointStep::Done(report) => {
///             assert!((report.root - 1.0).abs() < 1e-8);
///             break;
///         }
///     }
/// }
/// # Ok::<(), tsci_optimize::root_scalar::FixedPointError>(())
/// ```
#[derive(Clone, Debug)]
pub struct FixedPointState {
    p0: f64,
    p1: f64,
    p2: f64,
    phase: Phase,
    pending: bool,
    iterations: usize,
    function_calls: usize,
    report: Option<FixedPointReport>,
}

impl FixedPointState {
    /// Creates a state from a finite starting point.
    ///
    /// # Errors
    ///
    /// Returns [`FixedPointError::NonFiniteInitialValue`] if `x0` is NaN or infinite.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::root_scalar::{FixedPointConfig, FixedPointMethod, FixedPointState};
    ///
    /// let cfg = FixedPointConfig::new(FixedPointMethod::Del2, 1e-8, 100)?;
    /// let state = FixedPointState::new(1.05, &cfg)?;
    /// assert_eq!(state.ask().evaluation(), Some(1.05));
    /// # Ok::<(), tsci_optimize::root_scalar::FixedPointError>(())
    /// ```
    pub fn new(x0: f64, _config: &FixedPointConfig) -> Result<Self, FixedPointError> {
        if !x0.is_finite() {
            return Err(FixedPointError::NonFiniteInitialValue);
        }
        Ok(Self {
            p0: x0,
            p1: f64::NAN,
            p2: f64::NAN,
            phase: Phase::First,
            pending: true,
            iterations: 0,
            function_calls: 0,
            report: None,
        })
    }

    /// Returns the current function request or completed result.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::root_scalar::{FixedPointConfig, FixedPointMethod, FixedPointState};
    ///
    /// let cfg = FixedPointConfig::new(FixedPointMethod::Del2, 1e-8, 100)?;
    /// let state = FixedPointState::new(1.05, &cfg)?;
    /// assert_eq!(state.ask().evaluation(), Some(1.05));
    /// # Ok::<(), tsci_optimize::root_scalar::FixedPointError>(())
    /// ```
    pub fn ask(&self) -> FixedPointStep {
        if let Some(report) = self.report {
            FixedPointStep::Done(report)
        } else if self.pending {
            FixedPointStep::Evaluate {
                x: match self.phase {
                    Phase::First => self.p0,
                    Phase::Second => self.p1,
                    Phase::Trial(x) => x,
                },
            }
        } else {
            FixedPointStep::Done(self.report(self.p0, RootTermination::MaxIter))
        }
    }

    /// Supplies `g(x)` and advances the state.
    ///
    /// # Errors
    ///
    /// Returns [`FixedPointError::NoEvaluationPending`] when there is no
    /// outstanding request. A non-finite supplied value or Steffensen update
    /// completes the state with [`RootTermination::NonFiniteValue`]; the report
    /// retains the last finite iterate. With the optional Del2 safeguard,
    /// a non-finite trial result instead accepts the second plain iterate.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::root_scalar::{FixedPointConfig, FixedPointMethod, FixedPointState};
    ///
    /// let cfg = FixedPointConfig::new(FixedPointMethod::Iteration, 1e-8, 100)?;
    /// let mut state = FixedPointState::new(1.05, &cfg)?;
    /// state.tell(&cfg, 1.02469507659596)?;
    /// # Ok::<(), tsci_optimize::root_scalar::FixedPointError>(())
    /// ```
    pub fn tell(
        &mut self,
        config: &FixedPointConfig,
        value: f64,
    ) -> Result<FixedPointStep, FixedPointError> {
        if !self.pending {
            return Err(FixedPointError::NoEvaluationPending);
        }
        self.function_calls += 1;
        let action = if let Phase::Trial(x) = self.phase {
            if value.is_finite() {
                let action = self.accept_iterate(config, x);
                if action.is_none() {
                    self.p1 = value;
                    self.phase = Phase::Second;
                }
                action
            } else {
                // Compare consecutive plain iterates: p2 == p0 can be a two-cycle.
                self.p0 = self.p1;
                self.accept_iterate(config, self.p2)
            }
        } else if !value.is_finite() {
            Some((self.p0, RootTermination::NonFiniteValue))
        } else {
            match config.method() {
                FixedPointMethod::Iteration => self.accept_iterate(config, value),
                FixedPointMethod::Del2 => self.tell_del2(config, value),
            }
        };
        if let Some((root, termination)) = action {
            self.finish(root, termination);
        }
        Ok(self.ask())
    }

    fn accept_iterate(
        &mut self,
        config: &FixedPointConfig,
        value: f64,
    ) -> Option<(f64, RootTermination)> {
        let relative_error = if self.p0 != 0.0 {
            (value - self.p0) / self.p0
        } else {
            value
        };
        self.iterations += 1;
        if relative_error.abs() < config.xtol() {
            return Some((value, RootTermination::Converged));
        }
        self.p0 = value;
        if self.iterations >= config.maxiter() {
            return Some((value, RootTermination::MaxIter));
        }
        self.phase = Phase::First;
        self.pending = true;
        None
    }

    fn tell_del2(
        &mut self,
        config: &FixedPointConfig,
        value: f64,
    ) -> Option<(f64, RootTermination)> {
        if matches!(self.phase, Phase::First) {
            self.p1 = value;
            self.phase = Phase::Second;
            self.pending = true;
            return None;
        }
        self.p2 = value;
        let difference = self.p2 - 2.0 * self.p1 + self.p0;
        let accelerated = if difference != 0.0 {
            self.p0 - (self.p1 - self.p0) * (self.p1 - self.p0) / difference
        } else {
            self.p2
        };
        if !accelerated.is_finite() {
            return Some((self.p0, RootTermination::NonFiniteValue));
        }
        if config.del2_fallback && difference != 0.0 {
            self.phase = Phase::Trial(accelerated);
            None
        } else {
            self.accept_iterate(config, accelerated)
        }
    }

    fn finish(&mut self, root: f64, termination: RootTermination) {
        self.pending = false;
        self.report = Some(self.report(root, termination));
    }

    fn report(&self, root: f64, termination: RootTermination) -> FixedPointReport {
        FixedPointReport {
            root,
            iterations: self.iterations,
            function_calls: self.function_calls,
            termination,
        }
    }
}

/// Runs scalar fixed-point iteration through the closure interface.
///
/// # Errors
///
/// Returns [`FixedPointError`] for an invalid start or invalid options.
/// A non-finite function value or intermediate iterate, including a non-finite
/// Steffensen update, and reaching `maxiter` are reported in the returned
/// [`FixedPointReport::termination`]. On a non-finite outcome, the report's
/// root is the last finite iterate. See [`FixedPointConfig::with_del2_fallback`]
/// for the optional recovery from a non-finite accelerated trial result.
///
/// # Examples
///
/// ```
/// use tsci_optimize::root_scalar::{FixedPointConfig, FixedPointMethod, fixed_point};
///
/// let cfg = FixedPointConfig::new(FixedPointMethod::Del2, 1e-8, 100)?;
/// let result = fixed_point(f64::sqrt, 1.05, &cfg)?;
/// assert_eq!(result.termination, tsci_optimize::root_scalar::RootTermination::Converged);
/// # Ok::<(), tsci_optimize::root_scalar::FixedPointError>(())
/// ```
pub fn fixed_point<F>(
    mut func: F,
    x0: f64,
    config: &FixedPointConfig,
) -> Result<FixedPointReport, FixedPointError>
where
    F: FnMut(f64) -> f64,
{
    let mut state = FixedPointState::new(x0, config)?;
    loop {
        match state.ask() {
            FixedPointStep::Evaluate { x } => {
                state.tell(config, func(x))?;
            }
            FixedPointStep::Done(report) => return Ok(report),
        }
    }
}
