//! Hager–Zhang approximate-Wolfe line search, implemented independently from the papers.
//!
//! The update, bracket, secant, and bisection rules follow Hager and Zhang (2006), §3,
//! equations (22)–(29), with the parameter defaults from §4, pp. 126–127. The initial
//! quadratic probe follows rule I1 on p. 124. No implementation source was used.
//!
//! The search checks ordinary Wolfe conditions (T1) and approximate Wolfe conditions (T2) at
//! every generated positive trial, before the point can update a bracket. Its caller supplies
//! `phi(0)`, `phi'(0)`, the positive initial trial, and the current value-error allowance.
//!
//! # Example
//!
//! ```
//! use tsci_optimize::linesearch::{
//!     scalar_search_hager_zhang, HagerZhangConfig, HagerZhangReason,
//! };
//!
//! let report = scalar_search_hager_zhang(
//!     |a| (a - 1.0) * (a - 1.0),
//!     |a| 2.0 * (a - 1.0),
//!     1.0,
//!     -2.0,
//!     2.0,
//!     0.0,
//!     &HagerZhangConfig::default(),
//! );
//! assert_eq!(report.reason, HagerZhangReason::T1);
//! assert!((report.point.unwrap().alpha - 1.0).abs() < 1e-14);
//! ```
//!
//! # References
//!
//! - W. W. Hager and H. Zhang, “A New Conjugate Gradient Method with Guaranteed Descent and an
//!   Efficient Line Search,” *SIAM Journal on Optimization* 16(1), 170–192 (2005),
//!   [doi:10.1137/030601880](https://doi.org/10.1137/030601880).
//! - W. W. Hager and H. Zhang, “Algorithm 851: CG_DESCENT, a Conjugate Gradient Method with
//!   Guaranteed Descent,” *ACM Transactions on Mathematical Software* 32(1), 113–137 (2006),
//!   [doi:10.1145/1132973.1132979](https://doi.org/10.1145/1132973.1132979).

use super::Point;

/// Why an [`HagerZhangConfig`] was refused.
///
/// # Examples
///
/// ```
/// use tsci_optimize::linesearch::{HagerZhangConfig, HagerZhangConfigError};
/// assert_eq!(
///     HagerZhangConfig::new(0.6, 0.9, 0.5, 0.66, 5.0, 100),
///     Err(HagerZhangConfigError::InvalidDelta)
/// );
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum HagerZhangConfigError {
    /// A floating-point parameter is NaN or infinite.
    #[error("Hager-Zhang parameters must be finite")]
    NonFinite,
    /// `0 < delta < 1/2` does not hold.
    #[error("delta must satisfy 0 < delta < 1/2")]
    InvalidDelta,
    /// `delta <= sigma < 1` does not hold.
    #[error("sigma must satisfy delta <= sigma < 1")]
    InvalidSigma,
    /// `theta` is not strictly between zero and one.
    #[error("theta must satisfy 0 < theta < 1")]
    InvalidTheta,
    /// `gamma` is not strictly between zero and one.
    #[error("gamma must satisfy 0 < gamma < 1")]
    InvalidGamma,
    /// `rho` is not greater than one.
    #[error("rho must be greater than one")]
    InvalidRho,
    /// The trial evaluation budget is zero.
    #[error("the line-search evaluation budget must be at least one")]
    ZeroEvaluationBudget,
}

/// Validated constants for [`HagerZhang`].
///
/// The defaults are `delta=0.1`, `sigma=0.9`, `theta=0.5`, `gamma=0.66`, `rho=5`, and at most
/// 100 distinct positive trial evaluations, following Hager and Zhang (2006), §4, pp. 126–127.
/// The value-error allowance is supplied to [`HagerZhang::start`] because it belongs to the
/// current objective history, not to the scalar search configuration.
///
/// # Examples
///
/// ```
/// use tsci_optimize::linesearch::HagerZhangConfig;
/// let cfg = HagerZhangConfig::default();
/// assert_eq!((cfg.delta(), cfg.sigma()), (0.1, 0.9));
/// assert_eq!(cfg.max_evaluations(), 100);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HagerZhangConfig {
    delta: f64,
    sigma: f64,
    theta: f64,
    gamma: f64,
    rho: f64,
    max_evaluations: usize,
}

impl Default for HagerZhangConfig {
    fn default() -> Self {
        Self {
            delta: 0.1,
            sigma: 0.9,
            theta: 0.5,
            gamma: 0.66,
            rho: 5.0,
            max_evaluations: 100,
        }
    }
}

impl HagerZhangConfig {
    /// Builds validated line-search parameters.
    ///
    /// # Errors
    ///
    /// - [`HagerZhangConfigError::NonFinite`] if a floating-point parameter is not finite,
    /// - [`HagerZhangConfigError::InvalidDelta`] unless `0 < delta < 1/2`,
    /// - [`HagerZhangConfigError::InvalidSigma`] unless `delta <= sigma < 1`,
    /// - [`HagerZhangConfigError::InvalidTheta`] unless `0 < theta < 1`,
    /// - [`HagerZhangConfigError::InvalidGamma`] unless `0 < gamma < 1`,
    /// - [`HagerZhangConfigError::InvalidRho`] unless `rho > 1`,
    /// - [`HagerZhangConfigError::ZeroEvaluationBudget`] if the budget is zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::linesearch::HagerZhangConfig;
    /// let cfg = HagerZhangConfig::new(0.1, 0.9, 0.5, 0.66, 5.0, 100)?;
    /// assert_eq!(cfg.rho(), 5.0);
    /// # Ok::<(), tsci_optimize::linesearch::HagerZhangConfigError>(())
    /// ```
    pub fn new(
        delta: f64,
        sigma: f64,
        theta: f64,
        gamma: f64,
        rho: f64,
        max_evaluations: usize,
    ) -> Result<Self, HagerZhangConfigError> {
        if !(delta.is_finite()
            && sigma.is_finite()
            && theta.is_finite()
            && gamma.is_finite()
            && rho.is_finite())
        {
            return Err(HagerZhangConfigError::NonFinite);
        }
        if !(0.0 < delta && delta < 0.5) {
            return Err(HagerZhangConfigError::InvalidDelta);
        }
        if !(delta <= sigma && sigma < 1.0) {
            return Err(HagerZhangConfigError::InvalidSigma);
        }
        if !(0.0 < theta && theta < 1.0) {
            return Err(HagerZhangConfigError::InvalidTheta);
        }
        if !(0.0 < gamma && gamma < 1.0) {
            return Err(HagerZhangConfigError::InvalidGamma);
        }
        if rho <= 1.0 {
            return Err(HagerZhangConfigError::InvalidRho);
        }
        if max_evaluations == 0 {
            return Err(HagerZhangConfigError::ZeroEvaluationBudget);
        }
        Ok(Self {
            delta,
            sigma,
            theta,
            gamma,
            rho,
            max_evaluations,
        })
    }

    /// Returns `delta`, used by the sufficient-decrease and approximate-Wolfe tests.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::linesearch::HagerZhangConfig;
    /// assert_eq!(HagerZhangConfig::default().delta(), 0.1);
    /// ```
    pub fn delta(&self) -> f64 {
        self.delta
    }

    /// Returns `sigma`, used by the Wolfe slope tests.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::linesearch::HagerZhangConfig;
    /// assert_eq!(HagerZhangConfig::default().sigma(), 0.9);
    /// ```
    pub fn sigma(&self) -> f64 {
        self.sigma
    }

    /// Returns the `theta` subdivision fraction in update rule U3.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::linesearch::HagerZhangConfig;
    /// assert_eq!(HagerZhangConfig::default().theta(), 0.5);
    /// ```
    pub fn theta(&self) -> f64 {
        self.theta
    }

    /// Returns the `gamma` bisection safeguard in rule L2.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::linesearch::HagerZhangConfig;
    /// assert_eq!(HagerZhangConfig::default().gamma(), 0.66);
    /// ```
    pub fn gamma(&self) -> f64 {
        self.gamma
    }

    /// Returns the `rho` interval-expansion factor in rule B3.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::linesearch::HagerZhangConfig;
    /// assert_eq!(HagerZhangConfig::default().rho(), 5.0);
    /// ```
    pub fn rho(&self) -> f64 {
        self.rho
    }

    /// Returns the maximum number of distinct positive trials.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::linesearch::HagerZhangConfig;
    /// assert_eq!(HagerZhangConfig::default().max_evaluations(), 100);
    /// ```
    pub fn max_evaluations(&self) -> usize {
        self.max_evaluations
    }

    /// Returns a copy of this configuration with another positive trial budget.
    ///
    /// # Errors
    ///
    /// Returns [`HagerZhangConfigError::ZeroEvaluationBudget`] if `max_evaluations` is zero.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::linesearch::HagerZhangConfig;
    /// let cfg = HagerZhangConfig::default().with_max_evaluations(8)?;
    /// assert_eq!(cfg.max_evaluations(), 8);
    /// # Ok::<(), tsci_optimize::linesearch::HagerZhangConfigError>(())
    /// ```
    pub fn with_max_evaluations(
        mut self,
        max_evaluations: usize,
    ) -> Result<Self, HagerZhangConfigError> {
        if max_evaluations == 0 {
            return Err(HagerZhangConfigError::ZeroEvaluationBudget);
        }
        self.max_evaluations = max_evaluations;
        Ok(self)
    }
}

/// Why the Hager–Zhang search stopped.
///
/// # Examples
///
/// ```
/// use tsci_optimize::linesearch::HagerZhangReason;
/// assert!(HagerZhangReason::T1.is_converged());
/// assert!(!HagerZhangReason::Stagnation.is_converged());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HagerZhangReason {
    /// The ordinary Wolfe conditions (T1) hold.
    T1,
    /// The approximate Wolfe conditions and the value allowance (T2) hold.
    T2,
    /// The configured distinct-trial budget was exhausted.
    EvaluationBudget,
    /// No representable safeguarded point remains.
    Stagnation,
    /// A supplied objective value or derivative was non-finite.
    NonFiniteValue,
    /// A required arithmetic result was non-finite.
    NonFiniteArithmetic,
    /// `phi'(0) >= 0`, so the starting direction is not a descent direction.
    NonDescent,
    /// The initial trial was not finite and positive.
    InvalidInitialStep,
    /// The current value-error allowance was negative or non-finite.
    InvalidAllowance,
}

impl HagerZhangReason {
    /// Whether this reason reports an accepted step.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::linesearch::HagerZhangReason;
    /// assert!(HagerZhangReason::T2.is_converged());
    /// assert!(!HagerZhangReason::EvaluationBudget.is_converged());
    /// ```
    pub fn is_converged(self) -> bool {
        matches!(self, Self::T1 | Self::T2)
    }
}

/// Final result of a scalar Hager–Zhang search.
///
/// `point` is the accepted trial on success and the last evaluated positive trial on failure.
/// The supplied origin does not count as a trial evaluation.
///
/// # Examples
///
/// ```
/// # use tsci_optimize::linesearch::{scalar_search_hager_zhang, HagerZhangConfig};
/// let result = scalar_search_hager_zhang(
///     |a| (a - 1.0).powi(2), |a| 2.0 * (a - 1.0), 1.0, -2.0, 2.0, 0.0,
///     &HagerZhangConfig::default(),
/// );
/// assert_eq!(result.evaluations, 2);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HagerZhangTermination {
    /// The acceptance condition or failure that ended the search.
    pub reason: HagerZhangReason,
    /// Accepted point, or last evaluated point on failure. Absent when no trial was evaluated.
    pub point: Option<Point>,
    /// Number of distinct positive trials, including any seeded I1 probe.
    pub evaluations: usize,
}

/// What [`HagerZhang::ask`] requests next.
///
/// # Examples
///
/// ```
/// # use tsci_optimize::linesearch::{HagerZhang, HagerZhangConfig, HagerZhangStep};
/// let (_, step) = HagerZhang::start(&HagerZhangConfig::default(), 1.0, -2.0, 2.0, 0.0);
/// assert_eq!(step, HagerZhangStep::Evaluate { alpha: 2.0 });
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HagerZhangStep {
    /// Evaluate `phi(alpha)` and `phi'(alpha)`, then pass both values to `tell`.
    Evaluate {
        /// The positive trial step.
        alpha: f64,
    },
    /// The search is over.
    Done(HagerZhangTermination),
}

#[derive(Clone, Copy, Debug)]
enum UpdateAfter {
    BracketReady,
    FirstSecant {
        old_width: f64,
        old_a: Point,
        old_b: Point,
        candidate: f64,
    },
    SecondSecant {
        old_width: f64,
    },
    Bisection {
        old_width: f64,
    },
}

#[derive(Clone, Copy, Debug)]
enum Action {
    Bracket {
        last_good: Point,
    },
    Update {
        a: Point,
        b: Point,
        after: UpdateAfter,
    },
    U3 {
        a: Point,
        b: Point,
        after: UpdateAfter,
    },
}

#[derive(Clone, Debug)]
enum Phase {
    Await {
        alpha: f64,
        action: Action,
    },
    Bracket {
        alpha: f64,
        last_good: Point,
    },
    Update {
        a: Point,
        b: Point,
        c: f64,
        after: UpdateAfter,
    },
    U3 {
        a: Point,
        b: Point,
        after: UpdateAfter,
    },
    Secant {
        a: Point,
        b: Point,
        old_width: f64,
    },
    Done(HagerZhangTermination),
    Ready,
}

/// Resumable Hager–Zhang scalar line search.
///
/// Construct a state with [`start`](Self::start), then evaluate each positive alpha returned by
/// [`ask`](Self::ask) and pass both scalar results to [`tell`](Self::tell). The state owns the
/// current allowance and caches endpoints, so a repeated point is not reevaluated.
///
/// # Examples
///
/// ```
/// use tsci_optimize::linesearch::{HagerZhang, HagerZhangConfig, HagerZhangStep};
/// let cfg = HagerZhangConfig::default();
/// let (mut search, mut step) = HagerZhang::start(&cfg, 1.0, -2.0, 2.0, 0.0);
/// while let HagerZhangStep::Evaluate { alpha } = step {
///     step = search.tell(&cfg, (alpha - 1.0).powi(2), 2.0 * (alpha - 1.0));
/// }
/// let HagerZhangStep::Done(done) = step else { unreachable!() };
/// assert!(done.reason.is_converged());
/// ```
#[derive(Clone, Debug)]
pub struct HagerZhang {
    phi0: f64,
    dphi0: f64,
    threshold: f64,
    gamma: f64,
    points: Vec<Point>,
    last_trial: Option<Point>,
    evaluations: usize,
    phase: Phase,
    #[cfg(test)]
    bracket_snapshots: Vec<(Point, Point)>,
    #[cfg(test)]
    u3_snapshots: Vec<(Point, Point)>,
}

impl HagerZhang {
    /// Starts a search from the supplied origin, positive initial trial, and frozen error allowance.
    ///
    /// Invalid starting data is returned as a typed [`HagerZhangReason`] through the first step.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::linesearch::{HagerZhang, HagerZhangConfig, HagerZhangStep};
    /// let (_, step) = HagerZhang::start(&HagerZhangConfig::default(), 1.0, -2.0, 1.0, 0.0);
    /// assert_eq!(step, HagerZhangStep::Evaluate { alpha: 1.0 });
    /// ```
    pub fn start(
        cfg: &HagerZhangConfig,
        phi0: f64,
        dphi0: f64,
        initial_alpha: f64,
        error_allowance: f64,
    ) -> (Self, HagerZhangStep) {
        Self::start_inner(cfg, phi0, dphi0, initial_alpha, error_allowance, None)
    }

    pub(crate) fn start_seeded(
        cfg: &HagerZhangConfig,
        phi0: f64,
        dphi0: f64,
        initial_alpha: f64,
        error_allowance: f64,
        seed: Point,
    ) -> (Self, HagerZhangStep) {
        Self::start_inner(cfg, phi0, dphi0, initial_alpha, error_allowance, Some(seed))
    }

    fn start_inner(
        cfg: &HagerZhangConfig,
        phi0: f64,
        dphi0: f64,
        initial_alpha: f64,
        error_allowance: f64,
        seed: Option<Point>,
    ) -> (Self, HagerZhangStep) {
        let origin = Point {
            alpha: 0.0,
            phi: phi0,
            dphi: dphi0,
        };
        let mut this = Self {
            phi0,
            dphi0,
            threshold: f64::NAN,
            gamma: cfg.gamma,
            points: vec![origin],
            last_trial: None,
            evaluations: 0,
            phase: Phase::Ready,
            #[cfg(test)]
            bracket_snapshots: Vec::new(),
            #[cfg(test)]
            u3_snapshots: Vec::new(),
        };
        if !(phi0.is_finite() && dphi0.is_finite()) {
            this.finish(HagerZhangReason::NonFiniteValue, None);
        } else if dphi0 >= 0.0 {
            this.finish(HagerZhangReason::NonDescent, None);
        } else if !initial_alpha.is_finite() || initial_alpha <= 0.0 {
            this.finish(HagerZhangReason::InvalidInitialStep, None);
        } else if !error_allowance.is_finite() || error_allowance < 0.0 {
            this.finish(HagerZhangReason::InvalidAllowance, None);
        } else {
            this.threshold = phi0 + error_allowance;
            if !this.threshold.is_finite() {
                this.finish(HagerZhangReason::NonFiniteArithmetic, None);
            } else {
                if let Some(seed) = seed {
                    if !seed.alpha.is_finite()
                        || seed.alpha <= 0.0
                        || !(seed.phi.is_finite() && seed.dphi.is_finite())
                    {
                        this.finish(HagerZhangReason::NonFiniteValue, Some(seed));
                    } else {
                        this.evaluations = 1;
                        this.last_trial = Some(seed);
                        this.points.push(seed);
                        match this.acceptance(cfg, seed) {
                            Ok(Some(reason)) => this.finish(reason, Some(seed)),
                            Ok(None) => {
                                this.phase = Phase::Bracket {
                                    alpha: initial_alpha,
                                    last_good: origin,
                                };
                            }
                            Err(reason) => this.finish(reason, Some(seed)),
                        }
                    }
                } else {
                    this.phase = Phase::Bracket {
                        alpha: initial_alpha,
                        last_good: origin,
                    };
                }
            }
        }
        let step = this.advance(cfg);
        (this, step)
    }

    /// Returns the next positive scalar trial or the final termination.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::linesearch::{HagerZhang, HagerZhangConfig, HagerZhangStep};
    /// let (search, _) = HagerZhang::start(&HagerZhangConfig::default(), 1.0, -2.0, 1.0, 0.0);
    /// assert!(matches!(search.ask(), HagerZhangStep::Evaluate { alpha: 1.0 }));
    /// ```
    pub fn ask(&self) -> HagerZhangStep {
        match &self.phase {
            Phase::Await { alpha, .. } => HagerZhangStep::Evaluate { alpha: *alpha },
            Phase::Done(done) => HagerZhangStep::Done(*done),
            _ => HagerZhangStep::Done(HagerZhangTermination {
                reason: HagerZhangReason::Stagnation,
                point: self.last_trial,
                evaluations: self.evaluations,
            }),
        }
    }

    /// Supplies `phi(alpha)` and `phi'(alpha)` for the most recent [`HagerZhangStep::Evaluate`].
    ///
    /// Non-finite values terminate the search with [`HagerZhangReason::NonFiniteValue`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::linesearch::{HagerZhang, HagerZhangConfig, HagerZhangStep};
    /// let cfg = HagerZhangConfig::default();
    /// let (mut search, step) = HagerZhang::start(&cfg, 1.0, -2.0, 1.0, 0.0);
    /// let HagerZhangStep::Evaluate { alpha } = step else { unreachable!() };
    /// let done = search.tell(&cfg, (alpha - 1.0).powi(2), 2.0 * (alpha - 1.0));
    /// assert!(matches!(done, HagerZhangStep::Done(_)));
    /// ```
    pub fn tell(&mut self, cfg: &HagerZhangConfig, phi: f64, dphi: f64) -> HagerZhangStep {
        let phase = std::mem::replace(&mut self.phase, Phase::Ready);
        let Phase::Await { alpha, action } = phase else {
            self.phase = phase;
            return self.ask();
        };
        self.evaluations += 1;
        let point = Point { alpha, phi, dphi };
        self.last_trial = Some(point);
        if !(phi.is_finite() && dphi.is_finite()) {
            self.finish(HagerZhangReason::NonFiniteValue, Some(point));
            return self.ask();
        }
        self.points.push(point);
        match self.acceptance(cfg, point) {
            Ok(Some(reason)) => {
                self.finish(reason, Some(point));
                return self.ask();
            }
            Err(reason) => {
                self.finish(reason, Some(point));
                return self.ask();
            }
            Ok(None) => {}
        }
        self.apply_action(cfg, action, point);
        self.advance(cfg)
    }

    fn acceptance(
        &self,
        cfg: &HagerZhangConfig,
        point: Point,
    ) -> Result<Option<HagerZhangReason>, HagerZhangReason> {
        Self::acceptance_with_threshold(cfg, self.phi0, self.dphi0, self.threshold, point)
    }

    pub(crate) fn seed_acceptance(
        cfg: &HagerZhangConfig,
        phi0: f64,
        dphi0: f64,
        error_allowance: f64,
        point: Point,
    ) -> Result<Option<HagerZhangReason>, HagerZhangReason> {
        if !(phi0.is_finite() && dphi0.is_finite()) {
            return Err(HagerZhangReason::NonFiniteValue);
        }
        if dphi0 >= 0.0 {
            return Err(HagerZhangReason::NonDescent);
        }
        if !(error_allowance.is_finite() && error_allowance >= 0.0) {
            return Err(HagerZhangReason::InvalidAllowance);
        }
        if !(point.alpha.is_finite()
            && point.alpha > 0.0
            && point.phi.is_finite()
            && point.dphi.is_finite())
        {
            return Err(HagerZhangReason::NonFiniteValue);
        }
        let threshold = phi0 + error_allowance;
        if !threshold.is_finite() {
            return Err(HagerZhangReason::NonFiniteArithmetic);
        }
        Self::acceptance_with_threshold(cfg, phi0, dphi0, threshold, point)
    }

    fn acceptance_with_threshold(
        cfg: &HagerZhangConfig,
        phi0: f64,
        dphi0: f64,
        threshold: f64,
        point: Point,
    ) -> Result<Option<HagerZhangReason>, HagerZhangReason> {
        let decrease = point.phi - phi0;
        let wolfe_rhs = cfg.delta * point.alpha * dphi0;
        let slope_lower = cfg.sigma * dphi0;
        let slope_upper = (2.0 * cfg.delta - 1.0) * dphi0;
        if !(decrease.is_finite()
            && wolfe_rhs.is_finite()
            && slope_lower.is_finite()
            && slope_upper.is_finite())
        {
            return Err(HagerZhangReason::NonFiniteArithmetic);
        }
        if decrease <= wolfe_rhs && point.dphi >= slope_lower {
            return Ok(Some(HagerZhangReason::T1));
        }
        if slope_lower <= point.dphi && point.dphi <= slope_upper && point.phi <= threshold {
            return Ok(Some(HagerZhangReason::T2));
        }
        Ok(None)
    }

    fn apply_action(&mut self, cfg: &HagerZhangConfig, action: Action, point: Point) {
        match action {
            Action::Bracket { last_good } => {
                if point.dphi >= 0.0 {
                    // B1: the first nonnegative slope completes the derivative sign bracket.
                    self.record_bracket(last_good, point);
                    self.phase = Phase::Secant {
                        a: last_good,
                        b: point,
                        old_width: point.alpha - last_good.alpha,
                    };
                } else if point.phi > self.threshold {
                    // U3 handles a trial that is too high while its derivative is still negative.
                    self.phase = Phase::U3 {
                        a: self.points[0],
                        b: point,
                        after: UpdateAfter::BracketReady,
                    };
                } else {
                    // B3: keep expanding while the trial remains under the frozen threshold.
                    let next = point.alpha * cfg.rho;
                    if !next.is_finite() {
                        self.finish(HagerZhangReason::NonFiniteArithmetic, Some(point));
                    } else if next <= point.alpha {
                        self.finish(HagerZhangReason::Stagnation, Some(point));
                    } else {
                        self.phase = Phase::Bracket {
                            alpha: next,
                            last_good: point,
                        };
                    }
                }
            }
            Action::Update { a, b, after } => self.apply_update_point(cfg, a, b, point, after),
            Action::U3 { a, b, after } => {
                if point.dphi >= 0.0 {
                    self.finish_updated(a, point, after);
                } else if point.phi <= self.threshold {
                    let width = b.alpha - point.alpha;
                    if width.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
                        self.finish(HagerZhangReason::Stagnation, Some(point));
                    } else {
                        self.phase = Phase::U3 { a: point, b, after };
                    }
                } else {
                    let width = point.alpha - a.alpha;
                    if width.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
                        self.finish(HagerZhangReason::Stagnation, Some(point));
                    } else {
                        self.phase = Phase::U3 { a, b: point, after };
                    }
                }
            }
        }
    }

    fn apply_update_point(
        &mut self,
        _cfg: &HagerZhangConfig,
        a: Point,
        b: Point,
        point: Point,
        after: UpdateAfter,
    ) {
        if point.dphi >= 0.0 {
            self.finish_updated(a, point, after);
        } else if point.phi <= self.threshold {
            self.finish_updated(point, b, after);
        } else {
            self.phase = Phase::U3 { a, b: point, after };
        }
    }

    fn finish_updated(&mut self, a: Point, b: Point, after: UpdateAfter) {
        if !self.valid_bracket(a, b) {
            self.finish(HagerZhangReason::Stagnation, self.last_trial);
            return;
        }
        match after {
            UpdateAfter::BracketReady => {
                self.record_bracket(a, b);
                self.phase = Phase::Secant {
                    a,
                    b,
                    old_width: b.alpha - a.alpha,
                };
            }
            UpdateAfter::FirstSecant {
                old_width,
                old_a,
                old_b,
                candidate,
            } => {
                self.record_bracket(a, b);
                // S1–S4 take a second secant on the side just updated, using its old endpoint.
                let second = if candidate == b.alpha {
                    secant(old_b, b)
                } else if candidate == a.alpha {
                    secant(old_a, a)
                } else {
                    None
                };
                if let Some(c) = second {
                    self.phase = Phase::Update {
                        a,
                        b,
                        c,
                        after: UpdateAfter::SecondSecant { old_width },
                    };
                } else {
                    self.finish_iteration(a, b, old_width);
                }
            }
            UpdateAfter::SecondSecant { old_width } | UpdateAfter::Bisection { old_width } => {
                self.record_bracket(a, b);
                self.finish_iteration(a, b, old_width);
            }
        }
    }

    fn finish_iteration(&mut self, a: Point, b: Point, old_width: f64) {
        let width = b.alpha - a.alpha;
        let safeguarded_width = self.gamma * old_width;
        if !(width.is_finite() && old_width.is_finite() && safeguarded_width.is_finite()) {
            self.finish(HagerZhangReason::NonFiniteArithmetic, self.last_trial);
            return;
        }
        if width > safeguarded_width {
            // L2 replaces an insufficiently contracting secant interval with its midpoint.
            let midpoint = a.alpha + 0.5 * width;
            if a.alpha < midpoint && midpoint < b.alpha {
                self.phase = Phase::Update {
                    a,
                    b,
                    c: midpoint,
                    after: UpdateAfter::Bisection { old_width },
                };
            } else {
                self.finish(HagerZhangReason::Stagnation, self.last_trial);
            }
        } else {
            self.phase = Phase::Secant {
                a,
                b,
                old_width: width,
            };
        }
    }

    fn advance(&mut self, cfg: &HagerZhangConfig) -> HagerZhangStep {
        loop {
            let phase = std::mem::replace(&mut self.phase, Phase::Ready);
            match phase {
                Phase::Done(done) => {
                    self.phase = Phase::Done(done);
                    return HagerZhangStep::Done(done);
                }
                Phase::Await { alpha, action } => {
                    self.phase = Phase::Await { alpha, action };
                    return HagerZhangStep::Evaluate { alpha };
                }
                Phase::Bracket { alpha, last_good } => {
                    if !alpha.is_finite() {
                        self.finish(HagerZhangReason::NonFiniteArithmetic, self.last_trial);
                        continue;
                    }
                    if alpha <= last_good.alpha {
                        self.finish(HagerZhangReason::Stagnation, self.last_trial);
                        continue;
                    }
                    self.request_or_reuse(alpha, Action::Bracket { last_good }, cfg);
                }
                Phase::Update { a, b, c, after } => {
                    if !c.is_finite() {
                        // U0 leaves the interval unchanged; finish_iteration applies L2.
                        self.finish_updated(a, b, after);
                        continue;
                    }
                    if !(a.alpha < c && c < b.alpha) {
                        self.finish_updated(a, b, after);
                        continue;
                    }
                    self.request_or_reuse(c, Action::Update { a, b, after }, cfg);
                }
                Phase::U3 { a, b, after } => {
                    #[cfg(test)]
                    self.u3_snapshots.push((a, b));
                    // U3 bisects the interval at its configured theta fraction.
                    let midpoint = (1.0 - cfg.theta) * a.alpha + cfg.theta * b.alpha;
                    if !midpoint.is_finite() {
                        self.finish(HagerZhangReason::NonFiniteArithmetic, self.last_trial);
                        continue;
                    }
                    if !(a.alpha < midpoint && midpoint < b.alpha) {
                        self.finish(HagerZhangReason::Stagnation, self.last_trial);
                        continue;
                    }
                    self.request_or_reuse(midpoint, Action::U3 { a, b, after }, cfg);
                }
                Phase::Secant { a, b, old_width } => {
                    if !self.valid_bracket(a, b) {
                        self.finish(HagerZhangReason::Stagnation, self.last_trial);
                        continue;
                    }
                    let Some(c) = secant(a, b) else {
                        self.finish_iteration(a, b, old_width);
                        continue;
                    };
                    self.phase = Phase::Update {
                        a,
                        b,
                        c,
                        after: UpdateAfter::FirstSecant {
                            old_width,
                            old_a: a,
                            old_b: b,
                            candidate: c,
                        },
                    };
                }
                Phase::Ready => {
                    self.finish(HagerZhangReason::Stagnation, self.last_trial);
                }
            }
        }
    }

    fn request_or_reuse(&mut self, alpha: f64, action: Action, cfg: &HagerZhangConfig) {
        if let Some(point) = self
            .points
            .iter()
            .copied()
            .find(|point| point.alpha == alpha)
        {
            match self.acceptance(cfg, point) {
                Ok(Some(reason)) => self.finish(reason, Some(point)),
                Err(reason) => self.finish(reason, Some(point)),
                Ok(None) => self.apply_action(cfg, action, point),
            }
        } else if self.evaluations >= cfg.max_evaluations {
            self.finish(HagerZhangReason::EvaluationBudget, self.last_trial);
        } else {
            self.phase = Phase::Await { alpha, action };
        }
    }

    fn valid_bracket(&self, a: Point, b: Point) -> bool {
        0.0 <= a.alpha
            && a.alpha < b.alpha
            && a.phi <= self.threshold
            && a.dphi < 0.0
            && b.dphi >= 0.0
    }

    fn record_bracket(&mut self, a: Point, b: Point) {
        debug_assert!(self.valid_bracket(a, b));
        #[cfg(test)]
        self.bracket_snapshots.push((a, b));
    }

    fn finish(&mut self, reason: HagerZhangReason, point: Option<Point>) {
        self.phase = Phase::Done(HagerZhangTermination {
            reason,
            point,
            evaluations: self.evaluations,
        });
    }
}

fn secant(a: Point, b: Point) -> Option<f64> {
    let scale = a.dphi.abs().max(b.dphi.abs());
    if scale == 0.0 || !scale.is_finite() {
        return None;
    }
    let ga = a.dphi / scale;
    let gb = b.dphi / scale;
    let denominator = gb - ga;
    if denominator == 0.0 || !denominator.is_finite() {
        return None;
    }
    let ratio = -ga / denominator;
    let width = b.alpha - a.alpha;
    let alpha = a.alpha + width * ratio;
    alpha.is_finite().then_some(alpha)
}

/// Runs Hager–Zhang from supplied origin values, a positive initial trial, and an error allowance.
///
/// Both closures are called at each distinct positive trial. Their values at zero are supplied by
/// the caller and are not counted. The result uses T1 before T2 at every generated trial.
///
/// # Examples
///
/// ```
/// use tsci_optimize::linesearch::{
///     scalar_search_hager_zhang, HagerZhangConfig, HagerZhangReason,
/// };
/// let report = scalar_search_hager_zhang(
///     |a| (a - 1.0).powi(2), |a| 2.0 * (a - 1.0), 1.0, -2.0, 2.0, 0.0,
///     &HagerZhangConfig::default(),
/// );
/// assert_eq!(report.reason, HagerZhangReason::T1);
/// assert_eq!(report.point.unwrap().alpha, 1.0);
/// ```
pub fn scalar_search_hager_zhang<F, G>(
    mut phi: F,
    mut dphi: G,
    phi0: f64,
    dphi0: f64,
    initial_alpha: f64,
    error_allowance: f64,
    cfg: &HagerZhangConfig,
) -> HagerZhangTermination
where
    F: FnMut(f64) -> f64,
    G: FnMut(f64) -> f64,
{
    let (mut search, mut step) =
        HagerZhang::start(cfg, phi0, dphi0, initial_alpha, error_allowance);
    loop {
        match step {
            HagerZhangStep::Evaluate { alpha } => {
                step = search.tell(cfg, phi(alpha), dphi(alpha));
            }
            HagerZhangStep::Done(done) => return done,
        }
    }
}

#[cfg(test)]
#[path = "hager_zhang/tests.rs"]
mod tests;
