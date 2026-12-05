//! Validated parameters of the zoom search.
//!
//! Ported from SciPy v1.16.3 (b9105ccc2237f57acb1060202cd77f6dd264fb34)
//! scipy/optimize/_linesearch.py, `_check_c1_c2` and the defaults of `scalar_search_wolfe2`
//! (`c1 = 1e-4`, `c2 = 0.9`, `amax = None`, `maxiter = 10`). Deviations:
//!
//! - The parameters are checked once, at construction, and the configuration is immutable.
//! - `amax` is a plain `f64`, with `+inf` for SciPy's `amax=None`. NaN and negative values are
//!   refused ([`ConfigError::InvalidAmax`]); SciPy accepts them. With `amax < 0` SciPy evaluates
//!   φ(amax) and ends in the "could not find a solution ≤ amax" exit; refusing it makes that exit
//!   unreachable, so it has no [`Reason`](super::Reason). `amax = 0` is valid and reproduces
//!   SciPy's rounding-errors exit.
//! - `maxiter` counts bracketing iterations as in SciPy and may be 0 (one φ call, then
//!   [`Reason::MaxIterLastTrial`](super::Reason::MaxIterLastTrial)). The limit of the zoom phase
//!   is SciPy's hard-coded 10 (11 zoom trials) and is not an option.

/// Why a [`ZoomConfig`] was refused.
///
/// A configuration with several violations reports the first of them in the order of the variants.
///
/// # Examples
///
/// ```
/// use tsci_optimize::linesearch::zoom::{ConfigError, ZoomConfig};
///
/// assert_eq!(ZoomConfig::new(0.9, 0.9, f64::INFINITY, 10), Err(ConfigError::InvalidWolfeParameters));
/// assert_eq!(ZoomConfig::new(1e-4, 0.9, -1.0, 10), Err(ConfigError::InvalidAmax));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ConfigError {
    /// `0 < c1 < c2 < 1` does not hold (SciPy's `_check_c1_c2`, which raises `ValueError`; NaN is
    /// included).
    #[error("c1 and c2 must satisfy 0 < c1 < c2 < 1")]
    InvalidWolfeParameters,
    /// `amax` is NaN or negative (`+inf` means "no cap" and is allowed). SciPy accepts both.
    #[error("amax must not be NaN or negative")]
    InvalidAmax,
}

/// SciPy's defaults, validated when the crate is compiled: a wrong constant is a build error, so
/// [`ZoomConfig::DEFAULT`] cannot fail at run time (as `SCIPY_DEFAULTS` in `bfgs`).
const SCIPY_DEFAULTS: ZoomConfig = match ZoomConfig::new(1e-4, 0.9, f64::INFINITY, 10) {
    Ok(c) => c,
    Err(_) => panic!("SciPy's scalar_search_wolfe2 defaults are valid"),
};

/// Parameters of [`Zoom`](super::Zoom), validated once.
///
/// - `c1`, `c2`: the strong Wolfe parameters, `0 < c1 < c2 < 1`;
/// - `amax`: the largest step (`+inf` for none);
/// - `maxiter`: the number of bracketing iterations;
/// - `extra_condition`: whether the caller is asked to accept or reject each strong-Wolfe point
///   ([`Step::ExtraCondition`](super::Step::ExtraCondition)), SciPy's `extra_condition` argument.
///
/// # Examples
///
/// ```
/// use tsci_optimize::linesearch::zoom::ZoomConfig;
///
/// let cfg = ZoomConfig::new(1e-4, 0.9, f64::INFINITY, 10)?;
/// assert_eq!(cfg, ZoomConfig::DEFAULT);
/// assert_eq!((cfg.c1(), cfg.c2(), cfg.amax(), cfg.maxiter(), cfg.extra_condition()),
///            (1e-4, 0.9, f64::INFINITY, 10, false));
/// # Ok::<(), tsci_optimize::linesearch::zoom::ConfigError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ZoomConfig {
    c1: f64,
    c2: f64,
    amax: f64,
    maxiter: usize,
    extra_condition: bool,
}

impl ZoomConfig {
    /// SciPy's defaults: `c1 = 1e-4`, `c2 = 0.9`, `amax = +inf` (SciPy's `amax=None`), `maxiter = 10`,
    /// no extra condition.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::linesearch::zoom::ZoomConfig;
    ///
    /// let d = ZoomConfig::DEFAULT;
    /// assert_eq!((d.c1(), d.c2(), d.maxiter()), (1e-4, 0.9, 10));
    /// assert!(d.amax().is_infinite() && !d.extra_condition());
    /// assert_eq!(d, ZoomConfig::default());
    /// ```
    pub const DEFAULT: ZoomConfig = SCIPY_DEFAULTS;

    /// Builds a configuration (without the extra condition; see
    /// [`with_extra_condition`](Self::with_extra_condition)).
    ///
    /// `maxiter = 0` and `amax = 0` are valid and reproduce SciPy.
    ///
    /// # Errors
    ///
    /// - [`ConfigError::InvalidWolfeParameters`] if `0 < c1 < c2 < 1` does not hold (including NaN),
    /// - [`ConfigError::InvalidAmax`] if `amax` is NaN or negative.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::linesearch::zoom::{ConfigError, ZoomConfig};
    ///
    /// assert!(ZoomConfig::new(1e-3, 0.1, 0.0, 0).is_ok());
    /// assert_eq!(ZoomConfig::new(0.0, 0.9, 1.0, 10), Err(ConfigError::InvalidWolfeParameters));
    /// assert_eq!(ZoomConfig::new(1e-4, 0.9, f64::NAN, 10), Err(ConfigError::InvalidAmax));
    /// ```
    pub const fn new(c1: f64, c2: f64, amax: f64, maxiter: usize) -> Result<Self, ConfigError> {
        // written so that NaN fails
        if !(0.0 < c1 && c1 < c2 && c2 < 1.0) {
            return Err(ConfigError::InvalidWolfeParameters);
        }
        if amax.is_nan() || amax < 0.0 {
            return Err(ConfigError::InvalidAmax);
        }
        Ok(Self {
            c1,
            c2,
            amax,
            maxiter,
            extra_condition: false,
        })
    }

    /// The same configuration with the extra condition switched on or off.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::linesearch::zoom::ZoomConfig;
    ///
    /// let cfg = ZoomConfig::DEFAULT.with_extra_condition(true);
    /// assert!(cfg.extra_condition());
    /// assert!(!cfg.with_extra_condition(false).extra_condition());
    /// ```
    pub const fn with_extra_condition(self, on: bool) -> Self {
        Self {
            extra_condition: on,
            ..self
        }
    }

    /// Parameter of the sufficient decrease (Armijo) condition.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::linesearch::zoom::ZoomConfig;
    /// assert_eq!(ZoomConfig::DEFAULT.c1(), 1e-4);
    /// ```
    pub fn c1(&self) -> f64 {
        self.c1
    }

    /// Parameter of the curvature condition.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::linesearch::zoom::ZoomConfig;
    /// assert_eq!(ZoomConfig::DEFAULT.c2(), 0.9);
    /// ```
    pub fn c2(&self) -> f64 {
        self.c2
    }

    /// The largest step (possibly `+inf`).
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::linesearch::zoom::ZoomConfig;
    /// assert_eq!(ZoomConfig::new(1e-4, 0.9, 512.0, 10)?.amax(), 512.0);
    /// # Ok::<(), tsci_optimize::linesearch::zoom::ConfigError>(())
    /// ```
    pub fn amax(&self) -> f64 {
        self.amax
    }

    /// The number of bracketing iterations.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::linesearch::zoom::ZoomConfig;
    /// assert_eq!(ZoomConfig::DEFAULT.maxiter(), 10);
    /// ```
    pub fn maxiter(&self) -> usize {
        self.maxiter
    }

    /// Whether strong-Wolfe points are offered to the caller as
    /// [`Step::ExtraCondition`](super::Step::ExtraCondition).
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::linesearch::zoom::ZoomConfig;
    /// assert!(!ZoomConfig::DEFAULT.extra_condition());
    /// ```
    pub fn extra_condition(&self) -> bool {
        self.extra_condition
    }
}

impl Default for ZoomConfig {
    /// SciPy's defaults, [`ZoomConfig::DEFAULT`].
    fn default() -> Self {
        Self::DEFAULT
    }
}
