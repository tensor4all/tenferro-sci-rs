/// A validation or numerical error of [`BSpline`](crate::BSpline), [`DesignMatrix`](crate::DesignMatrix),
/// [`make_interp_spline`](crate::make_interp_spline), [`make_lsq_spline`](crate::make_lsq_spline) or
/// [`make_smoothing_spline`](crate::make_smoothing_spline).
///
/// Most variants correspond to a `ValueError` SciPy 1.16.3 raises for the same input (the message is quoted in
/// the variant's documentation); the rest are conditions where SciPy returns NaN, reads out of bounds or
/// silently discards data. The variants are non-exhaustive so later spline constructors can add their own
/// failures.
///
/// ```
/// use tsci_interpolate::{BSpline, BSplineError, Extrapolate};
///
/// // degree 3 needs at least 2 * 3 + 2 = 8 knots
/// let error = BSpline::<f64>::new(&[0.0, 0.0, 1.0, 1.0], &[1.0], &[], 3, Extrapolate::Enabled).unwrap_err();
/// assert!(matches!(error, BSplineError::TooFewKnots { len: 4, degree: 3 }));
/// ```
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum BSplineError {
    /// A spline of degree `k` needs `2 k + 2` knots (SciPy: "Need at least 2k+2 knots for degree k").
    #[error("need at least {} knots for degree {degree}, got {len}", 2 * degree + 2)]
    TooFewKnots {
        /// Number of knots supplied.
        len: usize,
        /// Spline degree.
        degree: usize,
    },
    /// The knots decrease at `index` (SciPy: "Knots must be in a non-decreasing order.").
    #[error("knots must be in a non-decreasing order: t[{index}] < t[{}]", index - 1)]
    KnotsNotSorted {
        /// Index of the first knot smaller than its predecessor.
        index: usize,
    },
    /// The base interval has no length (SciPy: "Need at least two internal knots.").
    #[error("need at least two distinct knots on the base interval t[k]..t[n]")]
    TooFewInternalKnots,
    /// A knot is NaN or infinite (SciPy: "Knots should not have nans or infs.").
    #[error("knot t[{index}] is not finite")]
    NonFiniteKnot {
        /// Position of the first non-finite knot.
        index: usize,
    },
    /// Fewer than `n = len(t) - k - 1` coefficient rows (SciPy: "Knots, coefficients and degree are inconsistent.").
    #[error("{rows} coefficient rows, but the knots and degree need at least {needed}")]
    CoefficientsTooShort {
        /// Coefficient rows supplied.
        rows: usize,
        /// Rows needed, `len(t) - k - 1`.
        needed: usize,
    },
    /// The coefficient array is not a whole number of rows of the batch shape.
    #[error("coefficient length {actual} is not a multiple of the batch size {batch_len}")]
    CoefficientLength {
        /// Number of coefficients supplied.
        actual: usize,
        /// Number of batch entries per coefficient row.
        batch_len: usize,
    },
    /// A declared batch shape does not fit in the host index type.
    #[error("batch shape {0:?} is too large")]
    BatchShapeTooLarge(Vec<usize>),
    /// A derivative of order above the degree (SciPy: "Order of derivative (n = ..) must be <= order of spline (k = ..)").
    #[error("order of derivative (n = {order}) must be <= order of spline (k = {degree})")]
    DerivativeOrder {
        /// Requested order.
        order: usize,
        /// Spline degree.
        degree: usize,
    },
    /// The spline has an internal knot of multiplicity too high for the derivative (SciPy: "The spline has internal
    /// repeated knots and is not differentiable n times").
    #[error("the spline has internal repeated knots and is not differentiable {order} times")]
    NotDifferentiable {
        /// Requested order.
        order: usize,
    },
    /// A point outside the base interval where no extrapolation is allowed (SciPy: "Out of bounds w/ x = ...").
    #[error("out of bounds: x = {value} is outside the base interval")]
    OutOfBounds {
        /// The first offending point.
        value: f64,
    },
    /// An input array holds NaN or infinity (SciPy: "Array must not contain infs or nans.").
    #[error("{what}[{index}] is not finite")]
    NonFiniteInput {
        /// Name of the input array.
        what: &'static str,
        /// Flattened position of the first non-finite value.
        index: usize,
    },
    /// A flattened array has the wrong length for the knots and batch shape (SciPy: "Shapes of x .. and y .. are incompatible").
    #[error("{what} length is {actual}, expected {expected}")]
    SampleLength {
        /// Name of the input array.
        what: &'static str,
        /// Length supplied.
        actual: usize,
        /// Length expected.
        expected: usize,
    },
    /// Two consecutive abscissae are equal (SciPy: "Expect x to not have duplicates").
    #[error("x must not have duplicates: x[{}] == x[{index}]", index - 1)]
    DuplicateX {
        /// Index of the second of the equal abscissae.
        index: usize,
    },
    /// The abscissae are not increasing (SciPy: "Expect x to be a 1D strictly increasing sequence.").
    #[error("x must be strictly increasing: x[{index}] < x[{}]", index - 1)]
    XNotIncreasing {
        /// Index of the first abscissa smaller than its predecessor.
        index: usize,
    },
    /// The abscissae of a least-squares fit by QR decrease (SciPy: "Expect x to be a 1D non-decreasing sequence.").
    #[error("x must be non-decreasing: x[{index}] < x[{}]", index - 1)]
    XDecreasing {
        /// Index of the first abscissa smaller than its predecessor.
        index: usize,
    },
    /// An interpolating spline needs at least two points.
    #[error("an interpolating spline needs at least two points, got {len}")]
    TooFewPoints {
        /// Number of points supplied.
        len: usize,
    },
    /// Knots or boundary conditions together with degree 0, or boundary conditions with degree 1 and default knots
    /// (SciPy: "Too much info for k=0: t and bc_type can only be None." and "Too much info for k=1: bc_type can only be None.").
    #[error("too much information for degree {degree}: boundary conditions (and, for degree 0, knots) cannot be given")]
    TooMuchInfo {
        /// Spline degree (0 or 1).
        degree: usize,
    },
    /// Periodic splines build their own knots (SciPy raises `NotImplementedError`).
    #[error("for the periodic case the knots are constructed automatically and cannot be passed")]
    PeriodicKnotsGiven,
    /// The first and last ordinate of a periodic spline differ (SciPy: "First and last points does not match while periodic
    /// case expected"; its test is `numpy.allclose(y[0], y[-1], atol=1e-15)`, so `rtol = 1e-5`).
    #[error("the first and last y must agree for periodic boundary conditions (rtol 1e-5, atol 1e-15); they differ at batch entry {component}")]
    PeriodicEndpointMismatch {
        /// Flattened batch entry of the first mismatch.
        component: usize,
    },
    /// Fewer than `len(x) + k + 1` knots (SciPy: "Got .. knots, need at least ..").
    #[error("got {actual} knots, need at least {needed}")]
    KnotsTooFew {
        /// Knots supplied.
        actual: usize,
        /// Knots needed.
        needed: usize,
    },
    /// A boundary condition of order above the degree (SciPy: "Bad boundary conditions at ..").
    #[error("bad boundary condition at the {side} end: derivative order {order} exceeds the degree {degree}")]
    BadBoundaryOrder {
        /// `"left"` or `"right"`.
        side: &'static str,
        /// The offending order.
        order: usize,
        /// Spline degree.
        degree: usize,
    },
    /// The number of boundary conditions does not match the knots (SciPy: "The number of derivatives at boundaries does not
    /// match: expected .., got ..+..").
    #[error("the number of derivatives at boundaries does not match: expected {expected}, got {left}+{right}")]
    DerivativeCount {
        /// `len(t) - k - 1 - len(x)`.
        expected: usize,
        /// Conditions at the left end.
        left: usize,
        /// Conditions at the right end.
        right: usize,
    },
    /// A prescribed derivative does not have one value per batch entry.
    #[error("the {side} boundary condition of order {order} holds {actual} values, expected {expected} (one per batch entry)")]
    BoundaryValueLength {
        /// `"left"` or `"right"`.
        side: &'static str,
        /// Derivative order.
        order: usize,
        /// Number of values supplied.
        actual: usize,
        /// Number of batch entries.
        expected: usize,
    },
    /// Fewer points than `k + 1` for a least-squares spline of degree `k` (SciPy: "Need more x points.").
    #[error("need at least {needed} points for a least-squares spline of this degree, got {len}")]
    TooFewLsqPoints {
        /// Number of points supplied.
        len: usize,
        /// Points needed, `k + 1`.
        needed: usize,
    },
    /// The normal equations of a least-squares fit are not positive definite: the knots and weighted data violate the
    /// Schoenberg-Whitney conditions (SciPy: `LinAlgError`, "leading minor not positive definite").
    #[error("the normal equations are not positive definite (non-positive pivot at row {index}); the knots and the data violate the Schoenberg-Whitney conditions")]
    NotPositiveDefinite {
        /// Zero-based elimination step of the first non-positive pivot.
        index: usize,
    },
    /// The matrix `W A` of a least-squares fit by QR is rank deficient: the knots and weighted data violate the
    /// Schoenberg-Whitney conditions, exactly or to the extent that the solve leaves the `f64` range. SciPy does not
    /// report this: it returns NaN, infinities or arbitrary coefficients (and raises `ValueError` only for fewer points
    /// than coefficients).
    #[error("the least-squares problem is rank deficient at coefficient {column}; the knots and the data violate the Schoenberg-Whitney conditions, or the solve left the f64 range")]
    RankDeficient {
        /// Zero-based coefficient (column of the collocation matrix) at which the failure was found.
        column: usize,
    },
    /// A smoothing-spline weight is not positive (SciPy: "Invalid vector of weights").
    #[error("weights must be positive: w[{index}] <= 0")]
    InvalidWeight {
        /// Index of the first weight that is not positive.
        index: usize,
    },
    /// A negative regularization parameter (SciPy: "Regularization parameter should be non-negative").
    #[error("the regularization parameter must be non-negative, got {value}")]
    NegativeLambda {
        /// The value supplied.
        value: f64,
    },
    /// A smoothing spline needs at least five points (SciPy: "``x`` and ``y`` length must be at least 5").
    #[error("a smoothing spline needs at least 5 points, got {len}")]
    TooFewSmoothingPoints {
        /// Number of points supplied.
        len: usize,
    },
    /// The bounded scalar minimizer did not converge on the generalized cross-validation criterion, or the criterion was
    /// not finite (SciPy: "Unable to find minimum of the GCV function").
    #[error("unable to find the minimum of the generalized cross-validation function")]
    GcvNotConverged,
    /// The linear system of an interpolating or smoothing spline is singular: a zero pivot, or a row that the Schoenberg-Whitney conditions place outside
    /// the band (SciPy: `LinAlgError`, "Colocation matrix is singular.").
    #[error("the linear system is singular (zero pivot or entry outside the band at row {index})")]
    SingularSystem {
        /// Zero-based row or elimination step.
        index: usize,
    },
}
