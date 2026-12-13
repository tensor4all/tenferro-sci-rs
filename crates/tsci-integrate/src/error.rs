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
