//! Validated Nelder–Mead options.
//!
//! The option names and defaults follow SciPy v1.16.3,
//! `scipy/optimize/_optimize.py::_minimize_neldermead` and `fmin`, commit
//! `b9105ccc2237f57acb1060202cd77f6dd264fb34`.

/// Why a [`NelderMeadConfig`] was refused.
///
/// # Examples
///
/// ```
/// use tsci_optimize::nelder_mead::{ConfigError, NelderMeadConfig, NelderMeadOptions};
///
/// let mut options = NelderMeadOptions::default();
/// options.xatol = f64::NAN;
/// assert_eq!(NelderMeadConfig::new(options), Err(ConfigError::NonFiniteTolerance));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ConfigError {
    /// `xatol` or `fatol` is NaN or infinite.
    #[error("xatol and fatol must be finite")]
    NonFiniteTolerance,
    /// `xatol` or `fatol` is negative.
    #[error("xatol and fatol must be nonnegative")]
    NegativeTolerance,
}

/// Options for [`NelderMeadConfig`].
///
/// The defaults match SciPy 1.16.3: `xatol = fatol = 1e-4`, no explicit
/// iteration or evaluation cap, classical coefficients, no bounds or custom
/// simplex, and no `allvecs` history.
///
/// # Examples
///
/// ```
/// use tsci_optimize::nelder_mead::{NelderMeadConfig, NelderMeadOptions};
///
/// let mut options = NelderMeadOptions::default();
/// options.adaptive = true;
/// options.return_all = true;
/// let config = NelderMeadConfig::new(options).unwrap();
/// assert!(config.options().adaptive);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct NelderMeadOptions {
    /// Absolute tolerance for the largest coordinate spread of the simplex.
    pub xatol: f64,
    /// Absolute tolerance for the objective-value spread of the simplex.
    pub fatol: f64,
    /// Maximum accepted iterations. If both limits are absent, this defaults to `200 * n`.
    pub maxiter: Option<usize>,
    /// Maximum objective evaluations. If both limits are absent, this defaults to `200 * n`.
    pub maxfev: Option<usize>,
    /// Use the dimension-dependent coefficients of Gao and Han (2012).
    pub adaptive: bool,
    /// Per-coordinate lower and upper bounds. `None` means unbounded.
    pub bounds: Option<Vec<(Option<f64>, Option<f64>)>>,
    /// Initial vertices in SciPy's `(n + 1, n)` row order.
    pub initial_simplex: Option<Vec<Vec<f64>>>,
    /// Keep the best vertex after initialization and each iteration.
    pub return_all: bool,
}

impl Default for NelderMeadOptions {
    fn default() -> Self {
        Self {
            xatol: 1e-4,
            fatol: 1e-4,
            maxiter: None,
            maxfev: None,
            adaptive: false,
            bounds: None,
            initial_simplex: None,
            return_all: false,
        }
    }
}

/// Immutable, validated options for [`super::NelderMeadState`].
///
/// A state resolves missing limits using the problem dimension. If exactly one
/// limit is set, the other is effectively unbounded, matching SciPy's
/// `maxiter=None` / `maxfev=None` behavior.
///
/// # Examples
///
/// ```
/// use tsci_optimize::nelder_mead::{NelderMeadConfig, NelderMeadOptions};
///
/// let config = NelderMeadConfig::new(NelderMeadOptions::default()).unwrap();
/// assert_eq!((config.options().xatol, config.options().fatol), (1e-4, 1e-4));
/// ```
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NelderMeadConfig {
    options: NelderMeadOptions,
}

impl NelderMeadConfig {
    /// Validates and stores Nelder–Mead options.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::NonFiniteTolerance`] for a non-finite tolerance
    /// and [`ConfigError::NegativeTolerance`] for a negative tolerance.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::nelder_mead::{NelderMeadConfig, NelderMeadOptions};
    ///
    /// let config = NelderMeadConfig::new(NelderMeadOptions::default()).unwrap();
    /// assert_eq!(config.options().maxiter, None);
    /// ```
    pub fn new(options: NelderMeadOptions) -> Result<Self, ConfigError> {
        if !options.xatol.is_finite() || !options.fatol.is_finite() {
            return Err(ConfigError::NonFiniteTolerance);
        }
        if options.xatol < 0.0 || options.fatol < 0.0 {
            return Err(ConfigError::NegativeTolerance);
        }
        Ok(Self { options })
    }

    /// The validated options.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::nelder_mead::{NelderMeadConfig, NelderMeadOptions};
    /// let config = NelderMeadConfig::new(NelderMeadOptions::default()).unwrap();
    /// assert!(!config.options().adaptive);
    /// ```
    pub fn options(&self) -> &NelderMeadOptions {
        &self.options
    }

    pub(super) fn limits(&self, dimension: usize) -> (usize, usize) {
        let default = dimension.saturating_mul(200);
        match (self.options.maxiter, self.options.maxfev) {
            (None, None) => (default, default),
            (Some(maxiter), Some(maxfev)) => (maxiter, maxfev),
            (Some(maxiter), None) => (maxiter, usize::MAX),
            (None, Some(maxfev)) => (usize::MAX, maxfev),
        }
    }
}
