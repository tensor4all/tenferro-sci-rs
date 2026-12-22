//! Validated parameters for Newton-CG.
//!
//! The defaults follow SciPy v1.16.3 (commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`),
//! `scipy/optimize/_optimize.py::_minimize_newtoncg` and `_line_search_wolfe12`.

use crate::linesearch::zoom::ZoomConfig;
use crate::linesearch::MoreThuenteConfig;

/// Why a [`NewtonCgConfig`] was refused.
///
/// # Examples
///
/// ```
/// use tsci_optimize::newton_cg::{NewtonCgConfig, ConfigError};
///
/// assert_eq!(NewtonCgConfig::new(-1.0, 1e-4, 0.9, 20), Err(ConfigError::NegativeXtol));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ConfigError {
    /// `xtol`, `c1` or `c2` is NaN or infinite.
    #[error("xtol, c1 and c2 must be finite")]
    NonFinite,
    /// `xtol < 0`.
    #[error("xtol must be nonnegative")]
    NegativeXtol,
    /// The Wolfe parameters do not satisfy `0 < c1 < c2 < 1`.
    #[error("c1 and c2 must satisfy 0 < c1 < c2 < 1")]
    InvalidWolfeParameters,
    /// `maxiter == 0`.
    #[error("maxiter must be at least 1")]
    ZeroMaxIter,
}

/// Parameters of [`super::NewtonCgState`] and the Newton-CG closure drivers.
///
/// - `xtol`: stop when the L1 norm of the last step `‖α p‖₁ <= xtol * n`
///   (SciPy scales the user-facing `xtol` by the problem dimension `n`),
/// - `c1`, `c2`: strong-Wolfe line-search parameters,
/// - `maxiter`: the maximum number of accepted iterations.
///
/// The line search first uses Moré–Thuente with `amin=1e-100`, `amax=1e100`,
/// `xtol=1e-14`, and at most 100 trials, then falls back to zoom with at most
/// 10 bracketing iterations. These are SciPy's `_line_search_wolfe12` values.
/// The CG inner loop that solves `H p = -g` runs at most `20 * n` iterations
/// (SciPy's `cg_maxiter`).
///
/// # Examples
///
/// ```
/// use tsci_optimize::newton_cg::NewtonCgConfig;
///
/// let cfg = NewtonCgConfig::scipy_default(3);
/// assert_eq!((cfg.xtol(), cfg.c1(), cfg.c2(), cfg.maxiter()), (1e-5, 1e-4, 0.9, 600));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NewtonCgConfig {
    xtol: f64,
    c1: f64,
    c2: f64,
    maxiter: usize,
    line_search: MoreThuenteConfig,
    zoom_line_search: ZoomConfig,
}

const SCIPY_DEFAULTS: NewtonCgConfig = match NewtonCgConfig::new(1e-5, 1e-4, 0.9, 200) {
    Ok(cfg) => cfg,
    Err(_) => panic!("SciPy's Newton-CG defaults are valid"),
};

impl NewtonCgConfig {
    /// Creates a configuration from the step tolerance, Wolfe parameters, and iteration limit.
    ///
    /// # Errors
    ///
    /// - [`ConfigError::NonFinite`] if any floating-point parameter is NaN or infinite,
    /// - [`ConfigError::NegativeXtol`] if `xtol < 0`,
    /// - [`ConfigError::InvalidWolfeParameters`] unless `0 < c1 < c2 < 1`,
    /// - [`ConfigError::ZeroMaxIter`] if `maxiter == 0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::newton_cg::{NewtonCgConfig, ConfigError};
    ///
    /// assert!(NewtonCgConfig::new(1e-6, 1e-4, 0.9, 500).is_ok());
    /// assert_eq!(NewtonCgConfig::new(1e-6, 0.9, 0.9, 500), Err(ConfigError::InvalidWolfeParameters));
    /// ```
    pub const fn new(xtol: f64, c1: f64, c2: f64, maxiter: usize) -> Result<Self, ConfigError> {
        if !(xtol.is_finite() && c1.is_finite() && c2.is_finite()) {
            return Err(ConfigError::NonFinite);
        }
        if xtol < 0.0 {
            return Err(ConfigError::NegativeXtol);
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
            Ok(cfg) => cfg,
            Err(_) => return Err(ConfigError::InvalidWolfeParameters),
        };
        Ok(Self {
            xtol,
            c1,
            c2,
            maxiter,
            line_search,
            zoom_line_search,
        })
    }

    /// SciPy 1.16.3's defaults: `xtol=1e-5`, `c1=1e-4`, `c2=0.9`, `maxiter=200*n`.
    /// The maximum is at least 200 for an empty vector.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::newton_cg::NewtonCgConfig;
    ///
    /// assert_eq!(NewtonCgConfig::scipy_default(2).maxiter(), 400);
    /// ```
    pub const fn scipy_default(n: usize) -> Self {
        let mut cfg = SCIPY_DEFAULTS;
        cfg.maxiter = 200usize.saturating_mul(if n == 0 { 1 } else { n });
        cfg
    }

    /// The step tolerance: the run stops when `‖α p‖₁ <= xtol * n`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::newton_cg::NewtonCgConfig;
    /// assert_eq!(NewtonCgConfig::scipy_default(1).xtol(), 1e-5);
    /// ```
    pub fn xtol(&self) -> f64 {
        self.xtol
    }

    /// The sufficient-decrease parameter of the Wolfe conditions.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::newton_cg::NewtonCgConfig;
    /// assert_eq!(NewtonCgConfig::scipy_default(1).c1(), 1e-4);
    /// ```
    pub fn c1(&self) -> f64 {
        self.c1
    }

    /// The curvature parameter of the Wolfe conditions.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::newton_cg::NewtonCgConfig;
    /// assert_eq!(NewtonCgConfig::scipy_default(1).c2(), 0.9);
    /// ```
    pub fn c2(&self) -> f64 {
        self.c2
    }

    /// The maximum number of accepted steps.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tsci_optimize::newton_cg::NewtonCgConfig;
    /// assert_eq!(NewtonCgConfig::scipy_default(2).maxiter(), 400);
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
