//! Errors of the integration routines.

/// Errors returned by sample-based integration routines in `tsci-integrate`.
///
/// The enum is marked `#[non_exhaustive]` so future integration routines can
/// report additional validation or numerical errors without breaking callers.
///
/// ```
/// use tsci_integrate::{romb, IntegrateError};
///
/// let err = romb(&[1.0, 2.0, 3.0, 4.0], 1.0).unwrap_err();
/// assert_eq!(err, IntegrateError::InvalidRombergSampleCount { len: 4 });
/// ```
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum IntegrateError {
    /// At least one sample is required for this integration rule.
    #[error("at least one sample is required")]
    EmptyInput,

    /// Explicit sample points `x` do not have the same length as `y`.
    #[error("length of x ({x_len}) must match length of y ({y_len})")]
    LengthMismatch {
        /// Length of the sample values slice `y`.
        y_len: usize,
        /// Length of the sample coordinate slice `x`.
        x_len: usize,
    },

    /// `cumulative_trapezoid` only accepts `initial = None` or `initial = Some(0.0)`.
    #[error("`initial` for cumulative_trapezoid must be None or 0.0, got {value}")]
    InvalidInitial {
        /// Invalid initial value supplied by the caller.
        value: f64,
    },

    /// `cumulative_simpson` with at least 3 samples requires strictly increasing `x`.
    #[error("sample coordinates x must be strictly increasing at index {index}: {previous} then {current}")]
    NotStrictlyIncreasing {
        /// Index of the non-increasing coordinate `x[index]`.
        index: usize,
        /// Preceding coordinate `x[index - 1]`.
        previous: f64,
        /// Violating coordinate `x[index]`.
        current: f64,
    },

    /// `romb` requires `2^k + 1` samples for some `k >= 0` (at least 2 samples).
    #[error("romb requires 2^k + 1 samples (for k >= 0), got {len}")]
    InvalidRombergSampleCount {
        /// Number of samples supplied.
        len: usize,
    },
}

/// Errors returned by [`quad`](crate::quad), [`fixed_quad`](crate::fixed_quad) and
/// [`newton_cotes`](crate::newton_cotes) for invalid arguments.
///
/// These correspond to the `ValueError`s SciPy 1.16.3 raises. Numerical difficulties that
/// QUADPACK reports with a positive `ier` (SciPy warns) are not errors: they are returned in
/// [`QuadResult::ier`](crate::QuadResult::ier).
///
/// ```
/// use tsci_integrate::{fixed_quad, pointwise, QuadratureError};
///
/// let err = fixed_quad(&mut pointwise(|x| x), 0.0, f64::INFINITY, 5).unwrap_err();
/// assert_eq!(err, QuadratureError::InfiniteLimits);
/// ```
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum QuadratureError {
    /// `limit` (the maximum number of subintervals) must be at least 1.
    #[error("invalid limit {limit}: there must be at least one subinterval")]
    InvalidLimit {
        /// The rejected limit.
        limit: usize,
    },

    /// `epsabs <= 0` and `epsrel < max(50 * machine epsilon, 5e-29)`; QUADPACK's `ier = 6`.
    #[error(
        "if epsabs <= 0, epsrel must be greater than both 5e-29 and 50 * machine epsilon (epsabs = {epsabs}, epsrel = {epsrel})"
    )]
    InvalidTolerance {
        /// The rejected absolute tolerance.
        epsabs: f64,
        /// The rejected relative tolerance.
        epsrel: f64,
    },

    /// An integration limit or break point is NaN, or both limits are the same infinity.
    #[error("invalid integration limits a = {a}, b = {b}")]
    InvalidLimits {
        /// Lower limit as passed.
        a: f64,
        /// Upper limit as passed.
        b: f64,
    },

    /// Break points cannot be combined with an infinite integration limit.
    #[error("infinity inputs cannot be used with break points")]
    PointsWithInfiniteLimit,

    /// QUADPACK's QAGP needs `limit > number of break points`.
    #[error("number of break points ({points}) must be less than the subinterval limit ({limit})")]
    TooManyPoints {
        /// Number of break points inside `(a, b)` after sorting and de-duplication.
        points: usize,
        /// The subinterval limit.
        limit: usize,
    },

    /// A break point is NaN.
    #[error("break points must not be NaN")]
    NanPoint,

    /// The integrand callback returned fewer or more values than requested.
    #[error("the integrand must fill exactly as many values as nodes it is given")]
    IntegrandLength,

    /// `fixed_quad` is defined for finite limits only.
    #[error("Gaussian quadrature is only available for finite limits")]
    InfiniteLimits,

    /// The order `n` of `fixed_quad` must be between 1 and [`MAX_GAUSS_ORDER`](crate::MAX_GAUSS_ORDER).
    #[error("Gauss-Legendre order must be in 1..={max}, got {n}")]
    InvalidOrder {
        /// The rejected order.
        n: usize,
        /// The largest supported order.
        max: usize,
    },

    /// `newton_cotes`: sample positions must start at 0 and end at `N`, with `N + 1` positions.
    #[error("the sample positions must start at 0 and end at N")]
    InvalidPositions,

    /// `newton_cotes`: the moment matrix is numerically singular (repeated positions).
    #[error("the Newton-Cotes moment matrix is singular (repeated sample positions)")]
    SingularMoments,

    /// `newton_cotes` was given order 0.
    #[error("the Newton-Cotes order must be at least 1")]
    InvalidNewtonCotesOrder,

    /// Placeholder while the routines are being implemented.
    #[error("not implemented yet")]
    NotImplemented,
}
