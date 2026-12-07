//! Error types for `tsci-integrate`.

use thiserror::Error;

/// Configuration validation error returned when constructing a quadrature or
/// summation state or running a driver.
///
/// # Examples
///
/// ```
/// use tsci_integrate::{tanhsinh, ConfigError, TanhSinhConfig};
///
/// let cfg = TanhSinhConfig::default().with_rtol(-1.0);
/// let err = tanhsinh(|x: f64| x, 0.0, 1.0, &cfg).unwrap_err();
/// assert!(matches!(err, ConfigError::InvalidTolerance { name: "rtol", .. }));
/// ```
#[derive(Clone, Debug, PartialEq, Error)]
pub enum ConfigError {
    /// An `atol` or `rtol` tolerance did not satisfy the mode's domain rules
    /// (non-negative and finite for linear mode; not `+inf` or `NaN` for log mode).
    #[error("invalid {name} tolerance {value} (log={log})")]
    InvalidTolerance {
        /// Tolerance parameter name (`"atol"` or `"rtol"`).
        name: &'static str,
        /// Rejected tolerance value.
        value: f64,
        /// Whether log-space mode was active.
        log: bool,
    },
    /// `maxlevel` exceeded the supported upper bound.
    #[error("maxlevel {maxlevel} exceeds maximum supported level {limit}")]
    MaxLevelTooLarge {
        /// Requested `maxlevel`.
        maxlevel: usize,
        /// Maximum supported level.
        limit: usize,
    },
    /// Real log-integration cannot represent a negative integral from reversed limits (`b < a`).
    #[error("real log-integration requires a <= b (got a={a}, b={b}); use Complex<f64> for signed log integrals")]
    ReversedLimitsForRealLog {
        /// Lower limit.
        a: f64,
        /// Upper limit.
        b: f64,
    },
}

/// Error returned by [`crate::TanhSinhState::tell`] or [`crate::NSumState::tell`].
///
/// # Examples
///
/// ```
/// use tsci_integrate::{TanhSinhConfig, TanhSinhState, TellError};
///
/// let mut state = TanhSinhState::<f64>::new(0.0, 1.0, &TanhSinhConfig::default())?;
/// let err = state.tell(&[]).unwrap_err();
/// assert_eq!(err, TellError::LengthMismatch { expected: 1, actual: 0 });
/// # Ok::<(), tsci_integrate::ConfigError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum TellError {
    /// `tell` was called after the state machine had already reached `Done`.
    #[error("state machine has already finished")]
    AlreadyFinished,
    /// The caller supplied a slice whose length did not match the requested batch.
    #[error("expected {expected} function values, got {actual}")]
    LengthMismatch {
        /// Number of abscissae in the active `Evaluate` batch.
        expected: usize,
        /// Length of the slice passed to `tell`.
        actual: usize,
    },
}
