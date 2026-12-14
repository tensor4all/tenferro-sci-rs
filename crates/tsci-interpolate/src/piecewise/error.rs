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
    /// A sample value is NaN or infinite (`CubicSpline` requires finite ordinates, as SciPy does).
    #[error("{what}[{index}] is not finite")]
    NonFiniteValue {
        /// Name of the input array.
        what: &'static str,
        /// Flattened `[sample, batch...]` position of the first invalid value.
        index: usize,
    },
    /// Periodic boundary conditions need the first and last ordinate to agree to `1e-15` absolute plus `1e-15` relative.
    #[error("the first and last y must be identical (within machine precision) for periodic boundary conditions; they differ at batch entry {component}")]
    PeriodicEndpointMismatch {
        /// Flattened batch entry of the first mismatch.
        component: usize,
    },
    /// A prescribed derivative at a spline end does not have one value per batch entry.
    #[error("the {side} boundary condition holds {actual} derivative values, expected {expected} (one per batch entry)")]
    BoundaryValueLength {
        /// `"start"` or `"end"`.
        side: &'static str,
        /// Number of values supplied.
        actual: usize,
        /// Number of batch entries.
        expected: usize,
    },
    /// The spacing `x[interval + 1] - x[interval]` overflows `f64`, so the spline system cannot be formed.
    #[error("the knot spacing x[{}] - x[{interval}] overflows f64", interval + 1)]
    KnotSpacingOverflow {
        /// Interval index.
        interval: usize,
    },
    /// The tridiagonal spline system has a zero pivot (colmat's partially pivoted LU) or its periodic correction is singular.
    #[error("the spline system is singular (zero pivot at row {index})")]
    SingularSystem {
        /// Zero-based elimination step of the zero pivot.
        index: usize,
    },
    /// Roots are currently available only for scalar-valued polynomials.
    #[error("roots are defined for scalar-valued polynomials only; batch shape is {0:?}")]
    BatchedRootsUnsupported(Vec<usize>),
    /// The companion eigenvalue calculation did not converge.
    #[error(transparent)]
    Linalg(#[from] LinalgError),
}
