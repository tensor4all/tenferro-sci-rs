//! Bounds and configuration for bounded L-BFGS-B.

use crate::lbfgs::LbfgsConfig;

/// A coordinate's optional lower and upper bounds. `None` means unbounded on that side.
///
/// # Examples
///
/// ```
/// use tsci_optimize::lbfgsb::Bound;
///
/// let bound: Bound = (Some(-1.0), Some(2.0));
/// assert_eq!(bound, (Some(-1.0), Some(2.0)));
/// ```
pub type Bound = (Option<f64>, Option<f64>);

/// Why a bounded setup or state input was refused.
///
/// # Examples
///
/// ```
/// use tsci_optimize::lbfgsb::{Bounds, BoundsError};
///
/// assert_eq!(
///     Bounds::new(vec![(Some(2.0), Some(1.0))]),
///     Err(BoundsError::LowerExceedsUpper { index: 0 }),
/// );
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum BoundsError {
    /// A finite lower bound is greater than its upper bound.
    #[error("lower bound exceeds upper bound at coordinate {index}")]
    LowerExceedsUpper {
        /// Coordinate with invalid bounds.
        index: usize,
    },
    /// Explicit bounds must be finite; use `None` for infinity.
    #[error("bound is not finite at coordinate {index}")]
    NonFinite {
        /// Coordinate with a non-finite bound.
        index: usize,
    },
    /// The number of bounds must equal the point dimension.
    #[error("bounds have length {bounds}, but the point has length {point}")]
    DimensionMismatch {
        /// Number of bounded coordinates.
        bounds: usize,
        /// Number of point coordinates.
        point: usize,
    },
    /// The gradient passed to `tell` has a different length from the point.
    #[error("gradient has length {gradient}, but the point has length {point}")]
    GradientDimensionMismatch {
        /// Number of point coordinates.
        point: usize,
        /// Number of gradient entries.
        gradient: usize,
    },
}

/// Validated coordinatewise bounds. A fixed coordinate uses equal lower and upper bounds.
///
/// # Examples
///
/// ```
/// use tsci_optimize::lbfgsb::Bounds;
///
/// let bounds = Bounds::new(vec![(Some(0.0), Some(2.0)), (None, Some(1.0))])?;
/// assert_eq!(bounds.len(), 2);
/// # Ok::<(), tsci_optimize::lbfgsb::BoundsError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Bounds {
    coordinates: Vec<Bound>,
}

impl Bounds {
    /// Builds bounds, rejecting non-finite explicit endpoints or lower bounds above upper bounds.
    ///
    /// Use `None` for an infinite endpoint. Equal finite endpoints fix a coordinate.
    ///
    /// # Errors
    ///
    /// Returns [`BoundsError::NonFinite`] if an explicit endpoint is NaN or infinite, or
    /// [`BoundsError::LowerExceedsUpper`] if a coordinate's lower endpoint exceeds its upper
    /// endpoint.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::lbfgsb::{Bounds, BoundsError};
    ///
    /// let bounds = Bounds::new(vec![(Some(0.0), Some(2.0)), (None, Some(1.0))])?;
    /// assert_eq!(bounds.get(0), Some((Some(0.0), Some(2.0))));
    /// assert_eq!(
    ///     Bounds::new(vec![(Some(2.0), Some(1.0))]),
    ///     Err(BoundsError::LowerExceedsUpper { index: 0 }),
    /// );
    /// assert_eq!(
    ///     Bounds::new(vec![(None, Some(f64::INFINITY))]),
    ///     Err(BoundsError::NonFinite { index: 0 }),
    /// );
    /// # Ok::<(), BoundsError>(())
    /// ```
    pub fn new(coordinates: Vec<Bound>) -> Result<Self, BoundsError> {
        for (index, (lower, upper)) in coordinates.iter().copied().enumerate() {
            if lower.is_some_and(|x| !x.is_finite()) || upper.is_some_and(|x| !x.is_finite()) {
                return Err(BoundsError::NonFinite { index });
            }
            if lower.zip(upper).is_some_and(|(lo, hi)| lo > hi) {
                return Err(BoundsError::LowerExceedsUpper { index });
            }
        }
        Ok(Self { coordinates })
    }

    /// Creates `n` unconstrained coordinates.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::lbfgsb::Bounds;
    ///
    /// assert_eq!(Bounds::unbounded(2).get(0), Some((None, None)));
    /// ```
    pub fn unbounded(n: usize) -> Self {
        Self {
            coordinates: vec![(None, None); n],
        }
    }

    /// The number of bounded coordinates.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::lbfgsb::Bounds;
    ///
    /// assert_eq!(Bounds::unbounded(2).len(), 2);
    /// ```
    pub fn len(&self) -> usize {
        self.coordinates.len()
    }

    /// Whether there are no coordinates.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::lbfgsb::Bounds;
    ///
    /// assert!(Bounds::unbounded(0).is_empty());
    /// ```
    pub fn is_empty(&self) -> bool {
        self.coordinates.is_empty()
    }

    /// The lower and upper endpoints at `index`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::lbfgsb::Bounds;
    ///
    /// let bounds = Bounds::new(vec![(Some(0.0), Some(1.0))])?;
    /// assert_eq!(bounds.get(0), Some((Some(0.0), Some(1.0))));
    /// # Ok::<(), tsci_optimize::lbfgsb::BoundsError>(())
    /// ```
    pub fn get(&self, index: usize) -> Option<Bound> {
        self.coordinates.get(index).copied()
    }

    pub(crate) fn coordinates(&self) -> &[Bound] {
        &self.coordinates
    }

    pub(crate) fn all_coordinates_boxed(&self) -> bool {
        self.coordinates
            .iter()
            .all(|(lower, upper)| lower.is_some() && upper.is_some())
    }
}

/// Configuration of the bounded L-BFGS-B driver.
///
/// The numerical stopping and line-search options are the same validated options used by
/// [`crate::lbfgs::LbfgsConfig`]. `scipy_default` uses SciPy 1.16.3's defaults.
/// The bounded compact Hessian honors `h0`.
/// [`H0::ScaledGamma`](crate::lbfgs::H0::ScaledGamma) uses the newest stored pair's scaling.
/// [`H0::FixedIdentity`](crate::lbfgs::H0::FixedIdentity) uses `H₀ = I` (`θ = 1`).
///
/// # Examples
///
/// ```
/// use tsci_optimize::lbfgsb::{Bounds, LbfgsbConfig};
///
/// let cfg = LbfgsbConfig::scipy_default(Bounds::new(vec![(Some(-1.0), Some(1.0))])?);
/// assert_eq!(cfg.bounds().len(), 1);
/// assert_eq!(cfg.optimizer().maxiter(), 15000);
/// # Ok::<(), tsci_optimize::lbfgsb::BoundsError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct LbfgsbConfig {
    bounds: Bounds,
    optimizer: LbfgsConfig,
}

impl LbfgsbConfig {
    /// Builds a bounded configuration from validated bounds and L-BFGS options.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::lbfgsb::{Bounds, LbfgsbConfig};
    /// use tsci_optimize::lbfgs::LbfgsConfig;
    ///
    /// let bounds = Bounds::new(vec![(Some(0.0), Some(1.0))])?;
    /// let cfg = LbfgsbConfig::new(bounds, LbfgsConfig::scipy_default());
    /// assert_eq!(cfg.bounds().len(), 1);
    /// # Ok::<(), tsci_optimize::lbfgsb::BoundsError>(())
    /// ```
    pub fn new(bounds: Bounds, optimizer: LbfgsConfig) -> Self {
        Self { bounds, optimizer }
    }

    /// SciPy 1.16.3 defaults with the provided bounds.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::lbfgsb::{Bounds, LbfgsbConfig};
    ///
    /// let cfg = LbfgsbConfig::scipy_default(Bounds::unbounded(2));
    /// assert_eq!(cfg.bounds().len(), 2);
    /// assert_eq!(cfg.optimizer().maxiter(), 15000);
    /// ```
    pub fn scipy_default(bounds: Bounds) -> Self {
        Self::new(bounds, LbfgsConfig::scipy_default())
    }

    /// The validated coordinatewise bounds.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::lbfgsb::{Bounds, LbfgsbConfig};
    ///
    /// let bounds = Bounds::new(vec![(Some(0.0), Some(1.0))])?;
    /// let cfg = LbfgsbConfig::scipy_default(bounds);
    /// assert_eq!(cfg.bounds().get(0), Some((Some(0.0), Some(1.0))));
    /// # Ok::<(), tsci_optimize::lbfgsb::BoundsError>(())
    /// ```
    pub fn bounds(&self) -> &Bounds {
        &self.bounds
    }

    /// The L-BFGS stopping, memory, and initial-Hessian options used by the bounded optimizer.
    ///
    /// # Examples
    ///
    /// ```
    /// use tsci_optimize::lbfgsb::{Bounds, LbfgsbConfig};
    ///
    /// let cfg = LbfgsbConfig::scipy_default(Bounds::unbounded(1));
    /// assert_eq!(cfg.optimizer().maxiter(), 15000);
    /// assert_eq!(cfg.optimizer().maxls(), 20);
    /// ```
    pub fn optimizer(&self) -> &LbfgsConfig {
        &self.optimizer
    }
}
