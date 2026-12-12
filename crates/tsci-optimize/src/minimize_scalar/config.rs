//! Validated inputs and options for scalar minimization.

/// SciPy scalar-minimization method.
///
/// # Examples
///
/// ```
/// use tsci_optimize::minimize_scalar::ScalarMethod;
///
/// assert_eq!(ScalarMethod::Brent, ScalarMethod::Brent);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalarMethod {
    /// Brent's inverse-parabolic interpolation method.
    Brent,
    /// Golden-section minimization.
    Golden,
    /// Brent's method restricted to finite bounds.
    Bounded,
}

/// Initial points or bounds for a scalar minimization.
///
/// # Examples
///
/// ```
/// use tsci_optimize::minimize_scalar::ScalarInput;
///
/// assert_eq!(ScalarInput::Bracket(0.0, 1.0), ScalarInput::Bracket(0.0, 1.0));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ScalarInput {
    /// Two initial points used to find a downhill bracket.
    Bracket(f64, f64),
    /// Three points `(xa, xb, xc)` with a lower middle function value.
    Bracket3(f64, f64, f64),
    /// Finite lower and upper bounds for the bounded method.
    Bounds(f64, f64),
}

/// Why scalar-minimization configuration was rejected.
///
/// # Examples
///
/// ```
/// use tsci_optimize::minimize_scalar::{MinimizeScalarConfig, ScalarInput, ScalarMethod, MinimizeScalarState, ConfigError};
///
/// let cfg = MinimizeScalarConfig::new(ScalarMethod::Brent, ScalarInput::Bounds(0.0, 1.0));
/// assert_eq!(MinimizeScalarState::new(&cfg).unwrap_err(), ConfigError::WrongInput);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ConfigError {
    /// An input point or option is not finite.
    #[error("scalar-minimization inputs and options must be finite")]
    NonFinite,
    /// Bounds were reversed.
    #[error("lower bound must not exceed upper bound")]
    InvalidBounds,
    /// The two bracket-search starting points are equal.
    #[error("bracket starting points must be distinct")]
    EqualBracketPoints,
    /// The input form does not match the selected method.
    #[error("input points do not match the selected scalar-minimization method")]
    WrongInput,
    /// A tolerance is negative.
    #[error("tolerances must not be negative")]
    NegativeTolerance,
    /// The bracket growth limit is not positive.
    #[error("bracket growth limit must be positive")]
    InvalidGrowLimit,
}

/// Configuration for [`MinimizeScalarState`](super::MinimizeScalarState) and
/// its closure drivers.
///
/// The defaults match SciPy 1.16.3: Brent uses `xtol = 1.48e-8` and 500
/// iterations, golden-section uses `xtol = sqrt(f64::EPSILON)` and 5000
/// iterations, and bounded minimization uses `xatol = 1e-5` and 500 function
/// evaluations. Pair brackets use SciPy's `grow_limit = 110` and bracket
/// `maxiter = 1000`.
///
/// # Examples
///
/// ```
/// use tsci_optimize::minimize_scalar::{MinimizeScalarConfig, ScalarInput, ScalarMethod};
///
/// let cfg = MinimizeScalarConfig::new(ScalarMethod::Brent, ScalarInput::Bracket(-3.0, -2.0))
///     .with_maxiter(100);
/// assert_eq!(cfg.maxiter(), 100);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MinimizeScalarConfig {
    method: ScalarMethod,
    input: ScalarInput,
    xtol: f64,
    maxiter: usize,
    bracket_grow_limit: f64,
    bracket_maxiter: usize,
}

impl MinimizeScalarConfig {
    /// Creates options with SciPy's method-specific defaults.
    ///
    /// Input and tolerance validation occurs when constructing a state or
    /// running a closure driver.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::minimize_scalar::{MinimizeScalarConfig, ScalarInput, ScalarMethod};
    ///
    /// let cfg = MinimizeScalarConfig::new(ScalarMethod::Bounded, ScalarInput::Bounds(0.0, 1.0));
    /// assert_eq!(cfg.xtol(), 1e-5);
    /// ```
    pub const fn new(method: ScalarMethod, input: ScalarInput) -> Self {
        let (xtol, maxiter) = match method {
            ScalarMethod::Brent => (1.48e-8, 500),
            ScalarMethod::Golden => (1.4901161193847656e-8, 5000),
            ScalarMethod::Bounded => (1e-5, 500),
        };
        Self {
            method,
            input,
            xtol,
            maxiter,
            bracket_grow_limit: 110.0,
            bracket_maxiter: 1000,
        }
    }

    /// Sets the stopping tolerance (`xtol` for Brent/golden, `xatol` for bounded).
    ///
    /// The tolerance is in the units of `x`; Brent's and golden's are relative
    /// to `|x|`, and bounded's `xatol` is absolute above a floor of
    /// `sqrt(eps)·|x|`. See [the module's tolerance section](super#tolerances-in-the-callers-coordinate)
    /// for a minimum far from zero relative to its scale.
    ///
    /// Negative or non-finite values are rejected when the config is used.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::minimize_scalar::{MinimizeScalarConfig, ScalarInput, ScalarMethod};
    ///
    /// let cfg = MinimizeScalarConfig::new(ScalarMethod::Brent, ScalarInput::Bracket(0.0, 1.0))
    ///     .with_xtol(1e-9);
    /// assert_eq!(cfg.xtol(), 1e-9);
    /// ```
    pub const fn with_xtol(mut self, xtol: f64) -> Self {
        self.xtol = xtol;
        self
    }

    /// Sets the maximum number of minimizer iterations or function calls.
    ///
    /// SciPy accepts zero for all three methods; it still performs method
    /// initialization evaluations where required.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::minimize_scalar::{MinimizeScalarConfig, ScalarInput, ScalarMethod};
    ///
    /// let cfg = MinimizeScalarConfig::new(ScalarMethod::Golden, ScalarInput::Bracket(0.0, 1.0))
    ///     .with_maxiter(20);
    /// assert_eq!(cfg.maxiter(), 20);
    /// ```
    pub const fn with_maxiter(mut self, maxiter: usize) -> Self {
        self.maxiter = maxiter;
        self
    }

    /// Sets options used to expand a two-point bracket for Brent or golden-section.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::minimize_scalar::{MinimizeScalarConfig, ScalarInput, ScalarMethod};
    ///
    /// let cfg = MinimizeScalarConfig::new(ScalarMethod::Brent, ScalarInput::Bracket(0.0, 1.0))
    ///     .with_bracket_options(80.0, 500);
    /// assert_eq!(cfg.bracket_grow_limit(), 80.0);
    /// ```
    pub const fn with_bracket_options(mut self, grow_limit: f64, maxiter: usize) -> Self {
        self.bracket_grow_limit = grow_limit;
        self.bracket_maxiter = maxiter;
        self
    }

    /// Returns the selected method.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::minimize_scalar::{MinimizeScalarConfig, ScalarInput, ScalarMethod};
    ///
    /// let cfg = MinimizeScalarConfig::new(ScalarMethod::Brent, ScalarInput::Bracket(0.0, 1.0));
    /// assert_eq!(cfg.method(), ScalarMethod::Brent);
    /// ```
    pub const fn method(&self) -> ScalarMethod {
        self.method
    }

    /// Returns the configured input.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::minimize_scalar::{MinimizeScalarConfig, ScalarInput, ScalarMethod};
    ///
    /// let input = ScalarInput::Bracket(-3.0, -2.0);
    /// let cfg = MinimizeScalarConfig::new(ScalarMethod::Brent, input);
    /// assert_eq!(cfg.input(), input);
    /// ```
    pub const fn input(&self) -> ScalarInput {
        self.input
    }

    /// Returns the stopping tolerance.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::minimize_scalar::{MinimizeScalarConfig, ScalarInput, ScalarMethod};
    ///
    /// let cfg = MinimizeScalarConfig::new(ScalarMethod::Golden, ScalarInput::Bracket(0.0, 1.0));
    /// assert_eq!(cfg.xtol(), f64::EPSILON.sqrt());
    /// ```
    pub const fn xtol(&self) -> f64 {
        self.xtol
    }

    /// Returns the iteration or function-evaluation limit.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::minimize_scalar::{MinimizeScalarConfig, ScalarInput, ScalarMethod};
    ///
    /// let cfg = MinimizeScalarConfig::new(ScalarMethod::Brent, ScalarInput::Bracket(0.0, 1.0));
    /// assert_eq!(cfg.maxiter(), 500);
    /// ```
    pub const fn maxiter(&self) -> usize {
        self.maxiter
    }

    /// Returns the downhill bracket growth limit.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::minimize_scalar::{MinimizeScalarConfig, ScalarInput, ScalarMethod};
    ///
    /// let cfg = MinimizeScalarConfig::new(ScalarMethod::Brent, ScalarInput::Bracket(0.0, 1.0));
    /// assert_eq!(cfg.bracket_grow_limit(), 110.0);
    /// ```
    pub const fn bracket_grow_limit(&self) -> f64 {
        self.bracket_grow_limit
    }

    /// Returns the downhill bracket iteration limit.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::minimize_scalar::{MinimizeScalarConfig, ScalarInput, ScalarMethod};
    ///
    /// let cfg = MinimizeScalarConfig::new(ScalarMethod::Brent, ScalarInput::Bracket(0.0, 1.0));
    /// assert_eq!(cfg.bracket_maxiter(), 1000);
    /// ```
    pub const fn bracket_maxiter(&self) -> usize {
        self.bracket_maxiter
    }

    pub(crate) fn validate(&self) -> Result<(), ConfigError> {
        if !self.xtol.is_finite() || !self.bracket_grow_limit.is_finite() {
            return Err(ConfigError::NonFinite);
        }
        if self.xtol < 0.0 {
            return Err(ConfigError::NegativeTolerance);
        }
        if self.bracket_grow_limit <= 0.0 {
            return Err(ConfigError::InvalidGrowLimit);
        }
        match (self.method, self.input) {
            (ScalarMethod::Brent | ScalarMethod::Golden, ScalarInput::Bracket(a, b)) => {
                if !a.is_finite() || !b.is_finite() {
                    return Err(ConfigError::NonFinite);
                }
                if a == b {
                    return Err(ConfigError::EqualBracketPoints);
                }
            }
            (ScalarMethod::Brent | ScalarMethod::Golden, ScalarInput::Bracket3(a, b, c)) => {
                if !a.is_finite() || !b.is_finite() || !c.is_finite() {
                    return Err(ConfigError::NonFinite);
                }
                let (lo, hi) = if a < c { (a, c) } else { (c, a) };
                if !(lo < b && b < hi) {
                    return Err(ConfigError::WrongInput);
                }
            }
            (ScalarMethod::Bounded, ScalarInput::Bounds(a, b)) => {
                if !a.is_finite() || !b.is_finite() {
                    return Err(ConfigError::NonFinite);
                }
                if a > b {
                    return Err(ConfigError::InvalidBounds);
                }
            }
            _ => return Err(ConfigError::WrongInput),
        }
        Ok(())
    }
}
