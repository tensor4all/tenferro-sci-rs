//! Hager–Zhang CG_DESCENT with a caller-owned vector context.
//!
//! The direction update is an independent implementation of Hager and Zhang (2005),
//! equations (1.3), (1.5)–(1.6), and Hager and Zhang (2006), equations (7)–(9). The scalar
//! line search follows the 2006 paper's T1/T2, U0–U3, B1–B3, S1–S4, and L2 rules. No source
//! implementation was used. This module has no SciPy counterpart; SciPy's existing `cg` and
//! other optimizer defaults remain unchanged.
//!
//! # Example
//!
//! ```
//! use tsci_optimize::cg_descent::{CgDescentConfig, CgDescentTermination};
//! let f = |_: &mut (), x: &Vec<f64>, g: &mut Vec<f64>| {
//!     g[0] = x[0] - 2.0;
//!     0.5 * (x[0] - 2.0).powi(2)
//! };
//! let report = tsci_optimize::cg_descent::minimize(f, vec![0.0], &CgDescentConfig::default(), &mut ());
//! assert_eq!(report.termination, CgDescentTermination::GradientTolerance);
//! assert!((report.x[0] - 2.0).abs() < 1e-6);
//! ```
//!
//! # References
//!
//! - W. W. Hager and H. Zhang, “A New Conjugate Gradient Method with Guaranteed Descent and an
//!   Efficient Line Search,” *SIAM Journal on Optimization* 16(1), 170–192 (2005),
//!   [doi:10.1137/030601880](https://doi.org/10.1137/030601880).
//! - W. W. Hager and H. Zhang, “Algorithm 851: CG_DESCENT, a Conjugate Gradient Method with
//!   Guaranteed Descent,” *ACM Transactions on Mathematical Software* 32(1), 113–137 (2006),
//!   [doi:10.1145/1132973.1132979](https://doi.org/10.1145/1132973.1132979).

mod config;
mod direction;
mod driver;
mod state;

pub use config::{CgDescentConfig, CgDescentConfigError, CgDescentMode};
pub use driver::minimize;
pub use state::{CgDescentReport, CgDescentState, CgDescentStep};

/// Why the Hager–Zhang direction update could not continue.
///
/// # Examples
///
/// ```
/// use tsci_optimize::cg_descent::DirectionFailure;
/// assert_eq!(DirectionFailure::NonDescent, DirectionFailure::NonDescent);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirectionFailure {
    /// `dᵀy` was non-positive, zero, or could not be represented.
    NonPositiveCurvature,
    /// A required scalar or vector result was not finite.
    NonFiniteArithmetic,
    /// The rounded new direction did not have a strictly negative slope.
    NonDescent,
}

/// A failure from one of the line-search implementations.
///
/// # Examples
///
/// ```
/// use tsci_optimize::cg_descent::CgDescentLineSearchFailure;
/// use tsci_optimize::linesearch::HagerZhangReason;
/// assert_eq!(
///     CgDescentLineSearchFailure::HagerZhang(HagerZhangReason::Stagnation),
///     CgDescentLineSearchFailure::HagerZhang(HagerZhangReason::Stagnation),
/// );
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CgDescentLineSearchFailure {
    /// The approximate-Wolfe Hager–Zhang search failed.
    HagerZhang(crate::linesearch::HagerZhangReason),
    /// The strong-Wolfe Moré–Thuente search failed to converge.
    MoreThuente(crate::linesearch::Reason),
    /// Moré–Thuente refused its initial step.
    MoreThuenteStart(crate::linesearch::StartError),
}

/// Why the CG_DESCENT optimizer stopped.
///
/// # Examples
///
/// ```
/// use tsci_optimize::cg_descent::CgDescentTermination;
/// assert_eq!(CgDescentTermination::GradientTolerance, CgDescentTermination::GradientTolerance);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CgDescentTermination {
    /// `||g||∞ <= max(atol, rtol * ||g0||∞)`.
    GradientTolerance,
    /// The configured outer iteration limit was reached.
    MaxIterations,
    /// The initial objective or gradient was non-finite.
    NonFiniteInitialValue,
    /// A finite input produced non-finite optimizer arithmetic.
    NonFiniteArithmetic,
    /// The active line search did not return an accepted point.
    LineSearchFailed {
        /// Search-specific failure reason.
        failure: CgDescentLineSearchFailure,
        /// Distinct line-search trial evaluations, including an I1 probe.
        evaluations: usize,
    },
    /// The direction update failed after the last accepted iterate.
    DirectionUpdateFailed(DirectionFailure),
}
