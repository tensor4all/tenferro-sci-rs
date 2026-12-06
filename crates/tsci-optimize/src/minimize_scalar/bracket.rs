//! Downhill bracket discovery adapted from SciPy's scalar optimizer.
//!
//! The request order and expansion formulas follow SciPy v1.16.3 (commit
//! `b9105ccc2237f57acb1060202cd77f6dd264fb34`),
//! `scipy/optimize/_optimize.py::bracket`. This is a Rust reimplementation;
//! SciPy's BSD-3-Clause notice is included in `LICENSE-BSD-3-Clause-scipy`.

use super::config::ConfigError;

// Match SciPy's deliberately rounded `1.618034` bracket expansion factor.
#[allow(clippy::approx_constant)]
const GOLDEN_RATIO: f64 = 1.618_034;
const VERY_SMALL: f64 = 1e-21;

/// Options for downhill bracket discovery.
///
/// # Examples
///
/// ```
/// use tsci_optimize::minimize_scalar::BracketConfig;
///
/// let cfg = BracketConfig::new(0.0, 1.0)?;
/// assert_eq!(cfg.grow_limit(), 110.0);
/// # Ok::<(), tsci_optimize::minimize_scalar::ConfigError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BracketConfig {
    xa: f64,
    xb: f64,
    grow_limit: f64,
    maxiter: usize,
}

impl BracketConfig {
    /// Creates bracket-search options from two distinct finite points.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::NonFinite`] or [`ConfigError::EqualBracketPoints`]
    /// for invalid initial points.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::minimize_scalar::BracketConfig;
    ///
    /// let cfg = BracketConfig::new(-1.0, 1.0)?;
    /// assert_eq!(cfg.xa(), -1.0);
    /// # Ok::<(), tsci_optimize::minimize_scalar::ConfigError>(())
    /// ```
    pub fn new(xa: f64, xb: f64) -> Result<Self, ConfigError> {
        let config = Self {
            xa,
            xb,
            grow_limit: 110.0,
            maxiter: 1000,
        };
        config.validate()?;
        Ok(config)
    }

    /// Sets the maximum downhill growth factor.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::minimize_scalar::BracketConfig;
    ///
    /// let cfg = BracketConfig::new(0.0, 1.0)?.with_grow_limit(80.0);
    /// assert_eq!(cfg.grow_limit(), 80.0);
    /// # Ok::<(), tsci_optimize::minimize_scalar::ConfigError>(())
    /// ```
    pub const fn with_grow_limit(mut self, grow_limit: f64) -> Self {
        self.grow_limit = grow_limit;
        self
    }

    /// Sets the maximum number of bracket expansions.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::minimize_scalar::BracketConfig;
    ///
    /// let cfg = BracketConfig::new(0.0, 1.0)?.with_maxiter(20);
    /// assert_eq!(cfg.maxiter(), 20);
    /// # Ok::<(), tsci_optimize::minimize_scalar::ConfigError>(())
    /// ```
    pub const fn with_maxiter(mut self, maxiter: usize) -> Self {
        self.maxiter = maxiter;
        self
    }

    /// Returns the first starting point.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::minimize_scalar::BracketConfig;
    ///
    /// let cfg = BracketConfig::new(-1.0, 1.0)?;
    /// assert_eq!(cfg.xa(), -1.0);
    /// # Ok::<(), tsci_optimize::minimize_scalar::ConfigError>(())
    /// ```
    pub const fn xa(&self) -> f64 {
        self.xa
    }

    /// Returns the second starting point.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::minimize_scalar::BracketConfig;
    ///
    /// let cfg = BracketConfig::new(-1.0, 1.0)?;
    /// assert_eq!(cfg.xb(), 1.0);
    /// # Ok::<(), tsci_optimize::minimize_scalar::ConfigError>(())
    /// ```
    pub const fn xb(&self) -> f64 {
        self.xb
    }

    /// Returns the growth limit.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::minimize_scalar::BracketConfig;
    ///
    /// let cfg = BracketConfig::new(0.0, 1.0)?;
    /// assert_eq!(cfg.grow_limit(), 110.0);
    /// # Ok::<(), tsci_optimize::minimize_scalar::ConfigError>(())
    /// ```
    pub const fn grow_limit(&self) -> f64 {
        self.grow_limit
    }

    /// Returns the expansion limit.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::minimize_scalar::BracketConfig;
    ///
    /// let cfg = BracketConfig::new(0.0, 1.0)?;
    /// assert_eq!(cfg.maxiter(), 1000);
    /// # Ok::<(), tsci_optimize::minimize_scalar::ConfigError>(())
    /// ```
    pub const fn maxiter(&self) -> usize {
        self.maxiter
    }

    fn validate(&self) -> Result<(), ConfigError> {
        if !self.xa.is_finite() || !self.xb.is_finite() || !self.grow_limit.is_finite() {
            return Err(ConfigError::NonFinite);
        }
        if self.xa == self.xb {
            return Err(ConfigError::EqualBracketPoints);
        }
        if self.grow_limit <= 0.0 {
            return Err(ConfigError::InvalidGrowLimit);
        }
        Ok(())
    }
}

/// Status of downhill bracket discovery.
///
/// # Examples
///
/// ```
/// use tsci_optimize::minimize_scalar::BracketTermination;
///
/// assert!(BracketTermination::Bracketed.is_bracketed());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BracketTermination {
    /// A valid downhill bracket was found.
    Bracketed,
    /// The final points do not satisfy SciPy's bracket conditions.
    InvalidBracket,
    /// The expansion limit was exceeded.
    MaxIter,
    /// An objective value or candidate point was non-finite.
    NonFiniteValue,
}

impl BracketTermination {
    /// Returns whether the points bracket a local minimum.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::minimize_scalar::BracketTermination;
    ///
    /// assert!(BracketTermination::Bracketed.is_bracketed());
    /// assert!(!BracketTermination::InvalidBracket.is_bracketed());
    /// ```
    pub const fn is_bracketed(self) -> bool {
        matches!(self, Self::Bracketed)
    }
}

/// Result of a downhill bracket search.
///
/// # Examples
///
/// ```
/// use tsci_optimize::minimize_scalar::{bracket, BracketConfig, BracketTermination};
///
/// let result = bracket(|x| (x - 2.0) * (x - 2.0), &BracketConfig::new(0.0, 1.0)?)?;
/// assert_eq!(result.termination, BracketTermination::Bracketed);
/// assert!(result.fb < result.fa && result.fb < result.fc);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BracketReport {
    /// First endpoint returned by SciPy's bracketer.
    pub xa: f64,
    /// Middle point at the local minimum.
    pub xb: f64,
    /// Other endpoint returned by SciPy's bracketer.
    pub xc: f64,
    /// Objective value at `xa`.
    pub fa: f64,
    /// Objective value at `xb`.
    pub fb: f64,
    /// Objective value at `xc`.
    pub fc: f64,
    /// Number of expansion steps started.
    pub iterations: usize,
    /// Number of objective evaluations requested.
    pub function_calls: usize,
    /// Why the bracketer stopped.
    pub termination: BracketTermination,
}

/// Next request from a resumable bracket search.
///
/// # Examples
///
/// ```
/// use tsci_optimize::minimize_scalar::{BracketConfig, BracketState, BracketStep};
///
/// let state = BracketState::new(&BracketConfig::new(0.0, 1.0)?)?;
/// assert!(matches!(state.ask(), BracketStep::Evaluate { x: 0.0 }));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BracketStep {
    /// Evaluate the objective at this point and pass it to [`BracketState::tell`].
    Evaluate {
        /// Objective argument.
        x: f64,
    },
    /// Bracket search has stopped.
    Done(BracketReport),
}

/// Error from answering a bracket request when none is outstanding.
///
/// # Examples
///
/// ```
/// use tsci_optimize::minimize_scalar::BracketTellError;
///
/// assert_eq!(BracketTellError::NoEvaluationPending, BracketTellError::NoEvaluationPending);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum BracketTellError {
    /// `tell` was called before `ask`, or after completion.
    #[error("there is no pending bracket objective evaluation")]
    NoEvaluationPending,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Expansion {
    Inside,
    Limit,
    Between,
    BetweenExtra,
    Golden,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    First,
    Second,
    Third,
    Expanding(Expansion),
}

/// Resumable downhill bracket search. It owns the points and values but not
/// the objective closure.
///
/// # Examples
///
/// ```
/// use tsci_optimize::minimize_scalar::{BracketConfig, BracketState, BracketStep};
///
/// let cfg = BracketConfig::new(0.0, 1.0)?;
/// let mut state = BracketState::new(&cfg)?;
/// loop {
///     match state.ask() {
///         BracketStep::Evaluate { x } => { state.tell((x - 2.0).powi(2))?; }
///         BracketStep::Done(report) => {
///             assert!(report.termination.is_bracketed());
///             break;
///         }
///     }
/// }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct BracketState {
    config: BracketConfig,
    xa: f64,
    xb: f64,
    xc: f64,
    fa: f64,
    fb: f64,
    fc: f64,
    phase: Phase,
    pending: Option<f64>,
    iterations: usize,
    function_calls: usize,
    report: Option<BracketReport>,
}

impl BracketState {
    /// Creates a bracket search from validated options.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] if an option is invalid.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::minimize_scalar::{BracketConfig, BracketState};
    ///
    /// let state = BracketState::new(&BracketConfig::new(-1.0, 1.0)?)?;
    /// assert_eq!(state.ask().evaluation(), Some(-1.0));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(config: &BracketConfig) -> Result<Self, ConfigError> {
        config.validate()?;
        Ok(Self {
            config: *config,
            xa: config.xa,
            xb: config.xb,
            xc: f64::NAN,
            fa: f64::NAN,
            fb: f64::NAN,
            fc: f64::NAN,
            phase: Phase::First,
            pending: Some(config.xa),
            iterations: 0,
            function_calls: 0,
            report: None,
        })
    }

    /// Returns the current request or completed result.
    ///
    /// Calling `ask` before answering returns the same request.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::minimize_scalar::{BracketConfig, BracketState};
    ///
    /// let mut state = BracketState::new(&BracketConfig::new(0.0, 1.0)?)?;
    /// assert_eq!(state.ask().evaluation(), Some(0.0));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn ask(&self) -> BracketStep {
        if let Some(report) = self.report {
            BracketStep::Done(report)
        } else {
            BracketStep::Evaluate {
                x: self.pending.unwrap_or(f64::NAN),
            }
        }
    }

    /// Supplies the requested objective value and advances the bracket search.
    ///
    /// Non-finite values finish with [`BracketTermination::NonFiniteValue`].
    ///
    /// # Errors
    ///
    /// Returns [`BracketTellError::NoEvaluationPending`] if no request is
    /// outstanding.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::minimize_scalar::{BracketConfig, BracketState};
    ///
    /// let mut state = BracketState::new(&BracketConfig::new(0.0, 1.0)?)?;
    /// state.tell(4.0)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn tell(&mut self, value: f64) -> Result<BracketStep, BracketTellError> {
        let Some(x) = self.pending.take() else {
            return Err(BracketTellError::NoEvaluationPending);
        };
        self.function_calls += 1;
        if !value.is_finite() {
            self.finish(BracketTermination::NonFiniteValue);
            return Ok(self.ask());
        }

        match self.phase {
            Phase::First => {
                self.fa = value;
                self.phase = Phase::Second;
                self.request(self.xb);
            }
            Phase::Second => {
                self.fb = value;
                if self.fa < self.fb {
                    std::mem::swap(&mut self.xa, &mut self.xb);
                    std::mem::swap(&mut self.fa, &mut self.fb);
                }
                self.xc = self.xb + GOLDEN_RATIO * (self.xb - self.xa);
                self.phase = Phase::Third;
                self.request(self.xc);
            }
            Phase::Third => {
                self.fc = value;
                if self.fc < self.fb {
                    self.expand();
                } else {
                    self.finish_validity();
                }
            }
            Phase::Expanding(kind) => self.expansion_tell(kind, x, value),
        }
        Ok(self.ask())
    }

    fn expand(&mut self) {
        if self.iterations > self.config.maxiter {
            self.finish(BracketTermination::MaxIter);
            return;
        }
        self.iterations += 1;

        let tmp1 = (self.xb - self.xa) * (self.fb - self.fc);
        let tmp2 = (self.xb - self.xc) * (self.fb - self.fa);
        let val = tmp2 - tmp1;
        let denom = if val.abs() < VERY_SMALL {
            2.0 * VERY_SMALL
        } else {
            2.0 * val
        };
        let w = self.xb - ((self.xb - self.xc) * tmp2 - (self.xb - self.xa) * tmp1) / denom;
        let wlim = self.xb + self.config.grow_limit * (self.xc - self.xb);

        if (w - self.xc) * (self.xb - w) > 0.0 {
            self.phase = Phase::Expanding(Expansion::Inside);
            self.request(w);
        } else if (w - wlim) * (wlim - self.xc) >= 0.0 {
            self.phase = Phase::Expanding(Expansion::Limit);
            self.request(wlim);
        } else if (w - wlim) * (self.xc - w) > 0.0 {
            self.phase = Phase::Expanding(Expansion::Between);
            self.request(w);
        } else {
            self.phase = Phase::Expanding(Expansion::Golden);
            self.request(self.xc + GOLDEN_RATIO * (self.xc - self.xb));
        }
    }

    fn expansion_tell(&mut self, kind: Expansion, x: f64, value: f64) {
        match kind {
            Expansion::Inside => {
                if value < self.fc {
                    self.xa = self.xb;
                    self.xb = x;
                    self.fa = self.fb;
                    self.fb = value;
                    self.finish_validity();
                } else if value > self.fb {
                    self.xc = x;
                    self.fc = value;
                    self.finish_validity();
                } else {
                    self.phase = Phase::Expanding(Expansion::Golden);
                    self.request(self.xc + GOLDEN_RATIO * (self.xc - self.xb));
                }
            }
            Expansion::Between => {
                if value < self.fc {
                    self.xa = self.xb;
                    self.xb = self.xc;
                    self.xc = x;
                    self.fa = self.fb;
                    self.fb = self.fc;
                    self.fc = value;
                    self.phase = Phase::Expanding(Expansion::BetweenExtra);
                    self.request(self.xc + GOLDEN_RATIO * (self.xc - self.xb));
                } else {
                    self.shift(x, value);
                }
            }
            Expansion::BetweenExtra => self.shift(x, value),
            Expansion::Limit | Expansion::Golden => self.shift(x, value),
        }
    }

    fn shift(&mut self, x: f64, value: f64) {
        self.xa = self.xb;
        self.xb = self.xc;
        self.xc = x;
        self.fa = self.fb;
        self.fb = self.fc;
        self.fc = value;
        if self.fc < self.fb {
            self.expand();
        } else {
            self.finish_validity();
        }
    }

    fn request(&mut self, x: f64) {
        if x.is_finite() {
            self.pending = Some(x);
        } else {
            self.finish(BracketTermination::NonFiniteValue);
        }
    }

    fn finish_validity(&mut self) {
        let condition1 =
            (self.fb < self.fc && self.fb <= self.fa) || (self.fb < self.fa && self.fb <= self.fc);
        let condition2 =
            (self.xa < self.xb && self.xb < self.xc) || (self.xc < self.xb && self.xb < self.xa);
        if condition1
            && condition2
            && self.xa.is_finite()
            && self.xb.is_finite()
            && self.xc.is_finite()
        {
            self.finish(BracketTermination::Bracketed);
        } else {
            self.finish(BracketTermination::InvalidBracket);
        }
    }

    fn finish(&mut self, termination: BracketTermination) {
        self.pending = None;
        self.report = Some(BracketReport {
            xa: self.xa,
            xb: self.xb,
            xc: self.xc,
            fa: self.fa,
            fb: self.fb,
            fc: self.fc,
            iterations: self.iterations,
            function_calls: self.function_calls,
            termination,
        });
    }
}

impl BracketStep {
    /// Returns the next point to evaluate, or `None` after completion.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::minimize_scalar::{BracketConfig, BracketState};
    ///
    /// let state = BracketState::new(&BracketConfig::new(0.0, 1.0)?)?;
    /// assert_eq!(state.ask().evaluation(), Some(0.0));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub const fn evaluation(self) -> Option<f64> {
        match self {
            Self::Evaluate { x } => Some(x),
            Self::Done(_) => None,
        }
    }
}
