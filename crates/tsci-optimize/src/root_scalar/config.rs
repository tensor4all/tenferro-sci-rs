//! Validated scalar-root method and input configuration.

/// SciPy scalar root-finding method.
///
/// `Newton`, `Secant`, and `Halley` share the scalar Newton driver, selected by
/// whether the caller supplies the first and second derivatives.
///
/// # Examples
///
/// ```
/// use tsci_optimize::root_scalar::{RootInput, RootMethod, RootScalarConfig};
///
/// let cfg = RootScalarConfig::new(RootMethod::Brentq, RootInput::Bracket(0.0, 2.0));
/// assert_eq!(cfg.method(), RootMethod::Brentq);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RootMethod {
    /// Bisection on a sign-changing bracket.
    Bisect,
    /// Brent's inverse-quadratic interpolation method.
    Brentq,
    /// Brent's hyperbolic extrapolation method.
    Brenth,
    /// Ridder's bracketed method.
    Ridder,
    /// Alefeld–Potra–Shi Algorithm 748.
    Toms748,
    /// Newton's method using a supplied first derivative.
    Newton,
    /// The secant method using one or two initial guesses.
    Secant,
    /// Halley's method using first and second derivatives.
    Halley,
}

/// Initial data for a scalar root-finding method.
///
/// # Examples
///
/// ```
/// use tsci_optimize::root_scalar::RootInput;
///
/// let bracket = RootInput::Bracket(0.0, 2.0);
/// assert!(matches!(bracket, RootInput::Bracket(_, _)));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RootInput {
    /// A finite interval whose endpoint function values must have opposite signs.
    Bracket(f64, f64),
    /// A starting point and optional second point for the secant method.
    Initial {
        /// First estimate.
        x0: f64,
        /// Optional second estimate; `None` uses SciPy's generated second point.
        x1: Option<f64>,
    },
}

/// Why a root-solver configuration was rejected.
///
/// # Examples
///
/// ```
/// use tsci_optimize::root_scalar::{ConfigError, RootInput, RootMethod, RootScalarConfig, RootScalarState};
///
/// let cfg = RootScalarConfig::new(RootMethod::Bisect, RootInput::Bracket(1.0, 0.0));
/// assert_eq!(RootScalarState::new(&cfg).unwrap_err(), ConfigError::InvalidBracket);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ConfigError {
    /// An input point or option is NaN or infinite.
    #[error("root-solver inputs and options must be finite")]
    NonFinite,
    /// The method was given a bracket with `a >= b`.
    #[error("a and b must define an increasing bracket")]
    InvalidBracket,
    /// The method was given an initial guess when it requires a bracket, or conversely.
    #[error("the initial data do not match the selected method")]
    WrongInput,
    /// The two secant starting points are identical.
    #[error("secant starting points must be different")]
    EqualSecantPoints,
    /// The absolute tolerance must be positive.
    #[error("xtol must be positive")]
    NonPositiveXtol,
    /// The relative tolerance is below the method's minimum.
    #[error("rtol is below the method's minimum")]
    RtolTooSmall,
    /// The iteration limit must be positive for the selected method.
    #[error("maxiter must be positive for this method")]
    ZeroMaxIter,
}

/// Immutable options and initial data for one scalar root-finding run.
///
/// The defaults match SciPy 1.16.3: bracket methods use `xtol = 2e-12`,
/// `rtol = 4 * f64::EPSILON`, and `maxiter = 100`; Newton-family methods use
/// `tol = 1.48e-8`, `rtol = 0`, and `maxiter = 50`. TOMS 748 uses `k = 1`.
///
/// # Examples
///
/// ```
/// use tsci_optimize::root_scalar::{RootInput, RootMethod, RootScalarConfig, RootScalarState};
///
/// let cfg = RootScalarConfig::new(RootMethod::Brentq, RootInput::Bracket(0.0, 2.0))
///     .with_xtol(1e-12);
/// let state = RootScalarState::new(&cfg)?;
/// assert_eq!(state.ask().evaluation().map(|request| request.x), Some(0.0));
/// # Ok::<(), tsci_optimize::root_scalar::ConfigError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RootScalarConfig {
    method: RootMethod,
    input: RootInput,
    xtol: f64,
    rtol: f64,
    maxiter: usize,
    k: usize,
}

impl RootScalarConfig {
    /// Creates a configuration with SciPy's method-specific defaults.
    ///
    /// Invalid inputs are reported by [`RootScalarState::new`](crate::root_scalar::RootScalarState::new)
    /// or by the matching closure driver.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::root_scalar::{RootInput, RootMethod, RootScalarConfig};
    ///
    /// let cfg = RootScalarConfig::new(RootMethod::Bisect, RootInput::Bracket(0.0, 1.0));
    /// assert_eq!(cfg.maxiter(), 100);
    /// ```
    pub const fn new(method: RootMethod, input: RootInput) -> Self {
        let bracket_method = matches!(
            method,
            RootMethod::Bisect
                | RootMethod::Brentq
                | RootMethod::Brenth
                | RootMethod::Ridder
                | RootMethod::Toms748
        );
        Self {
            method,
            input,
            xtol: if bracket_method { 2e-12 } else { 1.48e-8 },
            rtol: if bracket_method {
                4.0 * f64::EPSILON
            } else {
                0.0
            },
            maxiter: if bracket_method { 100 } else { 50 },
            k: 1,
        }
    }

    /// Sets the absolute stopping tolerance.
    ///
    /// The value is validated when the state or closure driver is created.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::root_scalar::{RootInput, RootMethod, RootScalarConfig};
    ///
    /// let cfg = RootScalarConfig::new(RootMethod::Bisect, RootInput::Bracket(0.0, 1.0))
    ///     .with_xtol(1e-9);
    /// assert_eq!(cfg.xtol(), 1e-9);
    /// ```
    pub const fn with_xtol(mut self, xtol: f64) -> Self {
        self.xtol = xtol;
        self
    }

    /// Sets the relative stopping tolerance.
    ///
    /// The value is validated when the state or closure driver is created.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::root_scalar::{RootInput, RootMethod, RootScalarConfig};
    ///
    /// let cfg = RootScalarConfig::new(RootMethod::Brentq, RootInput::Bracket(0.0, 1.0))
    ///     .with_rtol(1e-12);
    /// assert_eq!(cfg.rtol(), 1e-12);
    /// ```
    pub const fn with_rtol(mut self, rtol: f64) -> Self {
        self.rtol = rtol;
        self
    }

    /// Sets the iteration limit.
    ///
    /// Bracket methods permit zero iterations, matching SciPy. Newton-family
    /// methods and TOMS 748 require at least one. The value is validated when
    /// the state or closure driver is created.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::root_scalar::{RootInput, RootMethod, RootScalarConfig};
    ///
    /// let cfg = RootScalarConfig::new(RootMethod::Bisect, RootInput::Bracket(0.0, 1.0))
    ///     .with_maxiter(20);
    /// assert_eq!(cfg.maxiter(), 20);
    /// ```
    pub const fn with_maxiter(mut self, maxiter: usize) -> Self {
        self.maxiter = maxiter;
        self
    }

    /// Sets the number of Newton-quadratic steps in each TOMS 748 iteration.
    ///
    /// SciPy promotes values below one to one and caps values above 100. This
    /// option is ignored by other methods.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::root_scalar::{RootInput, RootMethod, RootScalarConfig};
    ///
    /// let cfg = RootScalarConfig::new(RootMethod::Toms748, RootInput::Bracket(0.0, 1.0))
    ///     .with_k(2);
    /// assert_eq!(cfg.k(), 2);
    /// ```
    pub const fn with_k(mut self, k: usize) -> Self {
        self.k = if k < 1 {
            1
        } else if k > 100 {
            100
        } else {
            k
        };
        self
    }

    pub(crate) const fn with_method(mut self, method: RootMethod) -> Self {
        self.method = method;
        self
    }

    /// Returns the selected method.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::root_scalar::{RootInput, RootMethod, RootScalarConfig};
    ///
    /// let cfg = RootScalarConfig::new(RootMethod::Brentq, RootInput::Bracket(0.0, 1.0));
    /// assert_eq!(cfg.method(), RootMethod::Brentq);
    /// ```
    pub const fn method(&self) -> RootMethod {
        self.method
    }

    /// Returns the configured input.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::root_scalar::{RootInput, RootMethod, RootScalarConfig};
    ///
    /// let cfg = RootScalarConfig::new(RootMethod::Bisect, RootInput::Bracket(0.0, 1.0));
    /// assert_eq!(cfg.input(), RootInput::Bracket(0.0, 1.0));
    /// ```
    pub const fn input(&self) -> RootInput {
        self.input
    }

    /// Returns the absolute stopping tolerance.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::root_scalar::{RootInput, RootMethod, RootScalarConfig};
    ///
    /// let cfg = RootScalarConfig::new(RootMethod::Bisect, RootInput::Bracket(0.0, 1.0));
    /// assert_eq!(cfg.xtol(), 2e-12);
    /// ```
    pub const fn xtol(&self) -> f64 {
        self.xtol
    }

    /// Returns the relative stopping tolerance.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::root_scalar::{RootInput, RootMethod, RootScalarConfig};
    ///
    /// let cfg = RootScalarConfig::new(RootMethod::Bisect, RootInput::Bracket(0.0, 1.0));
    /// assert_eq!(cfg.rtol(), 4.0 * f64::EPSILON);
    /// ```
    pub const fn rtol(&self) -> f64 {
        self.rtol
    }

    /// Returns the iteration limit.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::root_scalar::{RootInput, RootMethod, RootScalarConfig};
    ///
    /// let cfg = RootScalarConfig::new(RootMethod::Bisect, RootInput::Bracket(0.0, 1.0));
    /// assert_eq!(cfg.maxiter(), 100);
    /// ```
    pub const fn maxiter(&self) -> usize {
        self.maxiter
    }

    /// Returns the TOMS 748 `k` option.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::root_scalar::{RootInput, RootMethod, RootScalarConfig};
    ///
    /// let cfg = RootScalarConfig::new(RootMethod::Toms748, RootInput::Bracket(0.0, 1.0));
    /// assert_eq!(cfg.k(), 1);
    /// ```
    pub const fn k(&self) -> usize {
        self.k
    }

    pub(crate) fn validate(&self) -> Result<(), ConfigError> {
        if !self.xtol.is_finite() || !self.rtol.is_finite() {
            return Err(ConfigError::NonFinite);
        }
        if self.xtol <= 0.0 {
            return Err(ConfigError::NonPositiveXtol);
        }
        let bracket_method = matches!(
            self.method,
            RootMethod::Bisect
                | RootMethod::Brentq
                | RootMethod::Brenth
                | RootMethod::Ridder
                | RootMethod::Toms748
        );
        let min_rtol = if self.method == RootMethod::Toms748 {
            f64::EPSILON
        } else if bracket_method {
            4.0 * f64::EPSILON
        } else {
            0.0
        };
        if self.rtol < min_rtol {
            return Err(ConfigError::RtolTooSmall);
        }
        match (bracket_method, self.input) {
            (true, RootInput::Bracket(a, b)) => {
                if !a.is_finite() || !b.is_finite() {
                    return Err(ConfigError::NonFinite);
                }
                if a >= b {
                    return Err(ConfigError::InvalidBracket);
                }
            }
            (false, RootInput::Initial { x0, x1 }) => {
                if !x0.is_finite() || x1.is_some_and(|x| !x.is_finite()) {
                    return Err(ConfigError::NonFinite);
                }
                if self.method == RootMethod::Secant && x1.is_some_and(|x| x == x0) {
                    return Err(ConfigError::EqualSecantPoints);
                }
                if self.maxiter == 0 {
                    return Err(ConfigError::ZeroMaxIter);
                }
            }
            _ => return Err(ConfigError::WrongInput),
        }
        if self.method == RootMethod::Toms748 && self.maxiter == 0 {
            return Err(ConfigError::ZeroMaxIter);
        }
        Ok(())
    }
}
