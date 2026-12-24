//! Validated parameters for the trust-region driver.
//!
//! The defaults follow SciPy v1.16.3 (commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`),
//! `scipy/optimize/_trustregion.py::_minimize_trust_region`.

/// Why a [`TrustRegionConfig`] was refused.
///
/// # Examples
///
/// ```
/// use tsci_optimize::trust_region::{TrustRegionConfig, ConfigError};
///
/// assert_eq!(
///     TrustRegionConfig::new(1e-4, 1.0, 1000.0, 0.3, 100),
///     Err(ConfigError::InvalidEta),
/// );
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ConfigError {
    /// A floating-point parameter is NaN or infinite.
    #[error("gtol, trust radii and eta must be finite")]
    NonFinite,
    /// `gtol < 0`.
    #[error("gtol must be nonnegative")]
    NegativeGtol,
    /// `initial_trust_radius <= 0`.
    #[error("initial_trust_radius must be positive")]
    NonPositiveInitialRadius,
    /// `max_trust_radius <= 0`.
    #[error("max_trust_radius must be positive")]
    NonPositiveMaxRadius,
    /// `initial_trust_radius >= max_trust_radius`.
    #[error("initial_trust_radius must be less than max_trust_radius")]
    InitialExceedsMax,
    /// `eta` outside `[0, 0.25)`.
    #[error("eta must satisfy 0 <= eta < 0.25")]
    InvalidEta,
    /// `maxiter == 0`.
    #[error("maxiter must be at least 1")]
    ZeroMaxIter,
}

/// Parameters of [`super::TrustRegionState`] and the trust-region closure
/// drivers.
///
/// - `gtol`: stop when `‖g‖₂ < gtol` (SciPy uses the L2 norm for trust-region
///   methods, unlike the L∞ norm of `lbfgs`/`bfgs`/`cg`),
/// - `initial_trust_radius`: starting trust radius Δ₀,
/// - `max_trust_radius`: cap on the trust radius,
/// - `eta`: acceptance threshold; a step is accepted when `ρ > eta`,
/// - `maxiter`: maximum number of outer iterations.
///
/// # Examples
///
/// ```
/// use tsci_optimize::trust_region::TrustRegionConfig;
///
/// let cfg = TrustRegionConfig::scipy_default(3);
/// assert_eq!(cfg.gtol(), 1e-4);
/// assert_eq!(cfg.initial_trust_radius(), 1.0);
/// assert_eq!(cfg.max_trust_radius(), 1000.0);
/// assert_eq!(cfg.eta(), 0.15);
/// assert_eq!(cfg.maxiter(), 600);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrustRegionConfig {
    gtol: f64,
    initial_trust_radius: f64,
    max_trust_radius: f64,
    eta: f64,
    maxiter: usize,
}

const SCIPY_DEFAULTS: TrustRegionConfig = match TrustRegionConfig::new(1e-4, 1.0, 1000.0, 0.15, 200)
{
    Ok(cfg) => cfg,
    Err(_) => panic!("SciPy's trust-region defaults are valid"),
};

impl TrustRegionConfig {
    /// Creates a configuration from the gradient tolerance, trust-radius
    /// parameters, acceptance threshold, and iteration limit.
    ///
    /// # Errors
    ///
    /// - [`ConfigError::NonFinite`] if any floating-point parameter is NaN or
    ///   infinite,
    /// - [`ConfigError::NegativeGtol`] if `gtol < 0`,
    /// - [`ConfigError::NonPositiveInitialRadius`] if
    ///   `initial_trust_radius <= 0`,
    /// - [`ConfigError::NonPositiveMaxRadius`] if `max_trust_radius <= 0`,
    /// - [`ConfigError::InitialExceedsMax`] if
    ///   `initial_trust_radius >= max_trust_radius`,
    /// - [`ConfigError::InvalidEta`] unless `0 <= eta < 0.25`,
    /// - [`ConfigError::ZeroMaxIter`] if `maxiter == 0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::trust_region::{TrustRegionConfig, ConfigError};
    ///
    /// assert!(TrustRegionConfig::new(1e-6, 0.5, 100.0, 0.1, 500).is_ok());
    /// assert_eq!(
    ///     TrustRegionConfig::new(1e-4, 2000.0, 1000.0, 0.15, 100),
    ///     Err(ConfigError::InitialExceedsMax),
    /// );
    /// ```
    pub const fn new(
        gtol: f64,
        initial_trust_radius: f64,
        max_trust_radius: f64,
        eta: f64,
        maxiter: usize,
    ) -> Result<Self, ConfigError> {
        if !(gtol.is_finite()
            && initial_trust_radius.is_finite()
            && max_trust_radius.is_finite()
            && eta.is_finite())
        {
            return Err(ConfigError::NonFinite);
        }
        if gtol < 0.0 {
            return Err(ConfigError::NegativeGtol);
        }
        if initial_trust_radius <= 0.0 {
            return Err(ConfigError::NonPositiveInitialRadius);
        }
        if max_trust_radius <= 0.0 {
            return Err(ConfigError::NonPositiveMaxRadius);
        }
        if initial_trust_radius >= max_trust_radius {
            return Err(ConfigError::InitialExceedsMax);
        }
        if !(0.0 <= eta && eta < 0.25) {
            return Err(ConfigError::InvalidEta);
        }
        if maxiter == 0 {
            return Err(ConfigError::ZeroMaxIter);
        }
        Ok(Self {
            gtol,
            initial_trust_radius,
            max_trust_radius,
            eta,
            maxiter,
        })
    }

    /// SciPy 1.16.3's defaults: `gtol=1e-4`, `initial_trust_radius=1.0`,
    /// `max_trust_radius=1000.0`, `eta=0.15`, `maxiter=200*n`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::trust_region::TrustRegionConfig;
    ///
    /// assert_eq!(TrustRegionConfig::scipy_default(2).maxiter(), 400);
    /// ```
    pub const fn scipy_default(n: usize) -> Self {
        let mut cfg = SCIPY_DEFAULTS;
        cfg.maxiter = 200usize.saturating_mul(if n == 0 { 1 } else { n });
        cfg
    }

    /// The gradient norm tolerance (L2 norm).
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::trust_region::TrustRegionConfig;
    /// assert_eq!(TrustRegionConfig::scipy_default(1).gtol(), 1e-4);
    /// ```
    pub fn gtol(&self) -> f64 {
        self.gtol
    }

    /// The initial trust radius.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::trust_region::TrustRegionConfig;
    /// assert_eq!(TrustRegionConfig::scipy_default(1).initial_trust_radius(), 1.0);
    /// ```
    pub fn initial_trust_radius(&self) -> f64 {
        self.initial_trust_radius
    }

    /// The maximum trust radius.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::trust_region::TrustRegionConfig;
    /// assert_eq!(TrustRegionConfig::scipy_default(1).max_trust_radius(), 1000.0);
    /// ```
    pub fn max_trust_radius(&self) -> f64 {
        self.max_trust_radius
    }

    /// The step-acceptance threshold: a step is accepted when `ρ > eta`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::trust_region::TrustRegionConfig;
    /// assert_eq!(TrustRegionConfig::scipy_default(1).eta(), 0.15);
    /// ```
    pub fn eta(&self) -> f64 {
        self.eta
    }

    /// The maximum number of outer iterations.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::trust_region::TrustRegionConfig;
    /// assert_eq!(TrustRegionConfig::scipy_default(2).maxiter(), 400);
    /// ```
    pub fn maxiter(&self) -> usize {
        self.maxiter
    }
}
