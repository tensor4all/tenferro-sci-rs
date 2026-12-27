use crate::LinalgError;

/// An error of [`ChebyshevSeries`](crate::ChebyshevSeries) or
/// [`chebyshev_lobatto_points`](crate::chebyshev_lobatto_points).
///
/// ```
/// use tsci_interpolate::{ChebyshevError, ChebyshevSeries};
///
/// let error = ChebyshevSeries::interpolate(f64::exp, 1.0, 1.0, 5).unwrap_err();
/// assert_eq!(error, ChebyshevError::InvalidInterval { a: 1.0, b: 1.0 });
/// ```
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum ChebyshevError {
    /// The interval ends are not finite, or `a >= b`.
    #[error("the interval [{a}, {b}] must have finite ends with a < b")]
    InvalidInterval {
        /// Left end supplied.
        a: f64,
        /// Right end supplied.
        b: f64,
    },
    /// The interval is so short for its position that some of the points of this degree are equal in `f64`.
    #[error("the {} Chebyshev points on [{a}, {b}] are not distinct in f64; shift the variable so that the interval is near zero", degree + 1)]
    NodesNotDistinct {
        /// Left end.
        a: f64,
        /// Right end.
        b: f64,
        /// Degree of the grid.
        degree: usize,
    },
    /// The degree is above [`ChebyshevConfig::DEGREE_LIMIT`](crate::ChebyshevConfig::DEGREE_LIMIT).
    #[error("degree {degree} exceeds the limit {limit} of the transform between values and coefficients")]
    DegreeTooLarge {
        /// Degree requested.
        degree: usize,
        /// Largest degree accepted.
        limit: usize,
    },
    /// The tolerance is not strictly between 0 and 1.
    #[error("the tolerance must lie strictly between 0 and 1, got {0}")]
    InvalidTolerance(f64),
    /// The first grid of an adaptive fit is finer than `max_degree` allows. That grid has degree 16, or the power of two
    /// that `min_degree` rounds up to.
    #[error("the first grid has degree {first} but max_degree is {max_degree}")]
    InvalidDegreeRange {
        /// Degree of the first grid.
        first: usize,
        /// `max_degree` of the configuration.
        max_degree: usize,
    },
    /// The batch shape has a zero dimension, or its size does not fit in the host index type.
    #[error("batch shape {0:?} is empty or too large")]
    InvalidBatchShape(Vec<usize>),
    /// The array is empty or not a whole number of rows of the batch shape.
    #[error("length {actual} is not a positive multiple of the batch size {batch_len}")]
    Length {
        /// Number of entries supplied.
        actual: usize,
        /// Number of batch entries per row.
        batch_len: usize,
    },
    /// A supplied value or coefficient is NaN or infinite.
    #[error("entry {index} of the supplied array is not finite")]
    NonFiniteInput {
        /// Flattened position of the first such entry.
        index: usize,
    },
    /// The function returned NaN or infinity.
    #[error("the function is not finite at x = {x} (component {component})")]
    NonFiniteSample {
        /// Where the function was evaluated.
        x: f64,
        /// Flattened batch entry.
        component: usize,
    },
    /// The result does not fit in the `f64` range.
    #[error("the {operation} is not representable in f64")]
    NonFiniteResult {
        /// What was being computed.
        operation: &'static str,
    },
    /// An evaluation point is NaN or outside the interval.
    #[error("x = {x} is outside the interval [{a}, {b}]")]
    OutsideInterval {
        /// The first offending point.
        x: f64,
        /// Left end.
        a: f64,
        /// Right end.
        b: f64,
    },
    /// The coefficients did not decay to the tolerance on the finest grid allowed.
    /// [`ChebyshevSeries::fit_best_effort`](crate::ChebyshevSeries::fit_best_effort) returns the series instead.
    #[error("the Chebyshev coefficients did not decay to the tolerance {tolerance:e} on the grid of degree {grid_degree} (max_degree {max_degree})")]
    NotConverged {
        /// Degree of the last grid.
        grid_degree: usize,
        /// `max_degree` of the configuration.
        max_degree: usize,
        /// Tolerance of the configuration.
        tolerance: f64,
    },
    /// Every point of the interval is a root of the zero function.
    #[error("the series is identically zero, so every point is a root")]
    ZeroFunction,
    /// Roots are defined for one component; select it with
    /// [`ChebyshevSeries::component`](crate::ChebyshevSeries::component).
    #[error("roots of a series with batch shape {0:?}; select one component first")]
    BatchedRoots(Vec<usize>),
    /// There is no such component.
    #[error("component {component} of a series with {batch_len} components")]
    ComponentOutOfRange {
        /// Flattened batch entry requested.
        component: usize,
        /// Number of batch entries.
        batch_len: usize,
    },
    /// The eigenvalue solve for the roots failed.
    #[error(transparent)]
    Linalg(#[from] LinalgError),
}
