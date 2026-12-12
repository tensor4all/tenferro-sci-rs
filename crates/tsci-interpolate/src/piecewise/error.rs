use crate::LinalgError;

/// A validation or numerical error while constructing a piecewise polynomial.
///
/// The variants are non-exhaustive so later interpolation methods can report
/// their own input failures without changing this API contract.
///
/// ```
/// use tsci_interpolate::{Extrapolate, PPoly, PiecewiseError};
///
/// let error = PPoly::<f64>::new(vec![1.0], 0, vec![0.0, 1.0], &[2], Extrapolate::Enabled)
///     .unwrap_err();
/// assert!(matches!(error, PiecewiseError::CoefficientLength { .. }));
/// ```
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum PiecewiseError {
    /// A piecewise polynomial needs at least two breakpoints.
    #[error("a piecewise polynomial needs at least two knots, got {len}")]
    TooFewKnots {
        /// Number of knots supplied.
        len: usize,
    },
    /// A knot is NaN or infinite.
    #[error("knot x[{index}] is not finite: {value}")]
    NonFiniteKnot {
        /// Position of the invalid knot.
        index: usize,
        /// Invalid knot value.
        value: f64,
    },
    /// PPoly's knot sequence changes direction.
    #[error("knots are not monotone at x[{index}]: {previous} then {current}")]
    NonMonotoneKnots {
        /// Index of the later knot.
        index: usize,
        /// Previous knot.
        previous: f64,
        /// Current knot.
        current: f64,
    },
    /// An interpolator requires strictly increasing knots.
    #[error(
        "interpolation knots must be strictly increasing at x[{index}]: {previous} then {current}"
    )]
    NotStrictlyIncreasing {
        /// Index of the later knot.
        index: usize,
        /// Previous knot.
        previous: f64,
        /// Current knot.
        current: f64,
    },
    /// The flattened coefficient array does not match the declared degree, knots and batch shape.
    #[error(
        "coefficient length is {actual}, expected {expected} for the degree, knots and batch shape"
    )]
    CoefficientLength {
        /// Number of coefficients supplied.
        actual: usize,
        /// Number of coefficients required by the declared shape.
        expected: usize,
    },
    /// A flattened sample or derivative array has the wrong length.
    #[error("{what} length is {actual}, expected {expected} for the knots and batch shape")]
    SampleLength {
        /// Name of the input array.
        what: &'static str,
        /// Number of values supplied.
        actual: usize,
        /// Number of values required by the knots and batch shape.
        expected: usize,
    },
    /// A declared batch shape does not fit in the host index type.
    #[error("batch shape {0:?} is too large")]
    BatchShapeTooLarge(Vec<usize>),
    /// The requested operation would overflow a coefficient or companion-matrix size.
    #[error("{0} size overflows usize")]
    SizeOverflow(&'static str),
    /// Computing the power coefficients for finite Hermite data produced a nonfinite value.
    #[error("power coefficients cannot be represented for Hermite interval {interval}, component {component}")]
    UnrepresentableCoefficients {
        /// Interval index in traversal order.
        interval: usize,
        /// Flattened trailing component index.
        component: usize,
    },
    /// Roots are currently available only for scalar-valued polynomials.
    #[error("roots are defined for scalar-valued polynomials only; batch shape is {0:?}")]
    BatchedRootsUnsupported(Vec<usize>),
    /// The companion eigenvalue calculation did not converge.
    #[error(transparent)]
    Linalg(#[from] LinalgError),
}
