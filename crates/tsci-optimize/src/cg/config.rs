//! Validated parameters for nonlinear conjugate gradient.
//!
//! The defaults follow SciPy v1.16.3 (commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`),
//! `scipy/optimize/_optimize.py::_minimize_cg` and `_line_search_wolfe12`.

use crate::linesearch::zoom::ZoomConfig;
use crate::linesearch::MoreThuenteConfig;

/// Why a [`CgConfig`] was refused.
///
/// # Examples
///
/// ```
/// use tsci_optimize::cg::{CgConfig, ConfigError};
///
/// assert_eq!(CgConfig::new(-1.0, 1e-4, 0.4, 20), Err(ConfigError::NegativeGtol));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ConfigError {
    /// `gtol`, `c1` or `c2` is NaN or infinite.
    #[error("gtol, c1 and c2 must be finite")]
    NonFinite,
    /// `gtol < 0`.
    #[error("gtol must be nonnegative")]
    NegativeGtol,
    /// The Wolfe parameters do not satisfy `0 < c1 < c2 < 1`.
    #[error("c1 and c2 must satisfy 0 < c1 < c2 < 1")]
    InvalidWolfeParameters,
    /// `maxiter == 0`.
    #[error("maxiter must be at least 1")]
    ZeroMaxIter,
}

/// Parameters of [`super::CgState`] and the CG closure drivers.
///
/// - `gtol`: stop when `‖g‖∞ <= gtol`,
/// - `c1`, `c2`: strong-Wolfe line-search parameters,
/// - `maxiter`: the maximum number of accepted iterations.
///
/// The line search first uses Moré–Thuente with `amin=1e-100`, `amax=1e100`,
/// `xtol=1e-14`, and at most 100 trials, then falls back to zoom with at most
/// 10 bracketing iterations. These are SciPy's `_line_search_wolfe12` values.
///
/// # Examples
///
/// ```
/// use tsci_optimize::cg::CgConfig;
///
/// let cfg = CgConfig::scipy_default(3);
/// assert_eq!((cfg.gtol(), cfg.c1(), cfg.c2(), cfg.maxiter()), (1e-5, 1e-4, 0.4, 600));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CgConfig {
    gtol: f64,
    c1: f64,
    c2: f64,
    maxiter: usize,
    line_search: MoreThuenteConfig,
    zoom_line_search: ZoomConfig,
}

const SCIPY_DEFAULTS: CgConfig = match CgConfig::new(1e-5, 1e-4, 0.4, 200) {
    Ok(cfg) => cfg,
    Err(_) => panic!("SciPy's CG defaults are valid"),
};

impl CgConfig {
    /// Creates a configuration from the gradient tolerance, Wolfe parameters, and iteration limit.
    ///
    /// # Errors
    ///
    /// - [`ConfigError::NonFinite`] if any floating-point parameter is NaN or infinite,
    /// - [`ConfigError::NegativeGtol`] if `gtol < 0`,
    /// - [`ConfigError::InvalidWolfeParameters`] unless `0 < c1 < c2 < 1`,
    /// - [`ConfigError::ZeroMaxIter`] if `maxiter == 0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::cg::{CgConfig, ConfigError};
    ///
    /// assert!(CgConfig::new(1e-6, 1e-4, 0.4, 500).is_ok());
    /// assert_eq!(CgConfig::new(1e-6, 0.4, 0.4, 500), Err(ConfigError::InvalidWolfeParameters));
    /// ```
    pub const fn new(gtol: f64, c1: f64, c2: f64, maxiter: usize) -> Result<Self, ConfigError> {
        if !(gtol.is_finite() && c1.is_finite() && c2.is_finite()) {
            return Err(ConfigError::NonFinite);
        }
        if gtol < 0.0 {
            return Err(ConfigError::NegativeGtol);
        }
        if !(0.0 < c1 && c1 < c2 && c2 < 1.0) {
            return Err(ConfigError::InvalidWolfeParameters);
        }
        if maxiter == 0 {
            return Err(ConfigError::ZeroMaxIter);
        }
        let line_search = match MoreThuenteConfig::new(c1, c2, 1e-14, 1e-100, 1e100) {
            Ok(cfg) => cfg,
            Err(_) => return Err(ConfigError::InvalidWolfeParameters),
        };
        let zoom_line_search = match ZoomConfig::new(c1, c2, 1e100, 10) {
            Ok(cfg) => cfg.with_extra_condition(true),
            Err(_) => return Err(ConfigError::InvalidWolfeParameters),
        };
        Ok(Self {
            gtol,
            c1,
            c2,
            maxiter,
            line_search,
            zoom_line_search,
        })
    }

    /// SciPy 1.16.3's defaults: `gtol=1e-5`, `c1=1e-4`, `c2=0.4`, `maxiter=200*n`.
    /// The maximum is at least 200 for an empty vector, where SciPy's infinity-norm path raises.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::cg::CgConfig;
    ///
    /// assert_eq!(CgConfig::scipy_default(2).maxiter(), 400);
    /// ```
    pub const fn scipy_default(n: usize) -> Self {
        let mut cfg = SCIPY_DEFAULTS;
        cfg.maxiter = 200usize.saturating_mul(if n == 0 { 1 } else { n });
        cfg
    }

    /// The gradient tolerance in the infinity norm.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::cg::CgConfig;
    /// assert_eq!(CgConfig::scipy_default(1).gtol(), 1e-5);
    /// ```
    pub fn gtol(&self) -> f64 {
        self.gtol
    }

    /// The sufficient-decrease parameter of the Wolfe conditions.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::cg::CgConfig;
    /// assert_eq!(CgConfig::scipy_default(1).c1(), 1e-4);
    /// ```
    pub fn c1(&self) -> f64 {
        self.c1
    }

    /// The curvature parameter of the Wolfe conditions.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::cg::CgConfig;
    /// assert_eq!(CgConfig::scipy_default(1).c2(), 0.4);
    /// ```
    pub fn c2(&self) -> f64 {
        self.c2
    }

    /// The maximum number of accepted steps.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::cg::CgConfig;
    /// assert_eq!(CgConfig::scipy_default(2).maxiter(), 400);
    /// ```
    pub fn maxiter(&self) -> usize {
        self.maxiter
    }

    pub(crate) fn line_search(&self) -> &MoreThuenteConfig {
        &self.line_search
    }

    pub(crate) fn zoom_line_search(&self) -> &ZoomConfig {
        &self.zoom_line_search
    }
}
