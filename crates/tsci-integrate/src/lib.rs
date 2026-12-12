//! Numerical quadrature (`tanhsinh`) and series summation (`nsum`) in pure Rust.
//!
//! This crate is an independent core with no `tenferro-*` or native build
//! dependencies. It implements SciPy's double-exponential (tanh-sinh)
//! quadrature ([`tanhsinh`], [`tanhsinh_batch`], [`TanhSinhState`]) and series
//! summation with an integral tail bound ([`nsum`], [`nsum_batch`],
//! [`NSumState`]).
//!
//! Both algorithms are driven by ask/tell state machines that request batches
//! of real abscissae (`&[f64]`) and accept evaluated slices back, so callers
//! can vectorize, batch, or inspect level-by-level progress without storing
//! callbacks inside the solver state.
//!
//! # Example
//!
//! ```
//! use tsci_integrate::{nsum, tanhsinh, NSumConfig, TanhSinhConfig};
//!
//! // Gaussian integral over (-inf, inf): exact value is sqrt(pi).
//! let q = tanhsinh(|x: f64| (-x * x).exp(), f64::NEG_INFINITY, f64::INFINITY, &TanhSinhConfig::default())?;
//! assert!(q.success);
//! assert!((q.integral - std::f64::consts::PI.sqrt()).abs() < 1e-12);
//!
//! // Basel series sum_{k=1}^inf 1/k^2 = pi^2 / 6.
//! let s = nsum(|k| 1.0 / (k * k), 1.0, f64::INFINITY, &NSumConfig::default())?;
//! assert!(s.success);
//! assert!((s.sum - std::f64::consts::PI.powi(2) / 6.0).abs() < 1e-10);
//! # Ok::<(), tsci_integrate::ConfigError>(())
//! ```
//!
//! # SciPy mapping
//!
//! The reference is SciPy v1.16.3 (commit
//! `b9105ccc2237f57acb1060202cd77f6dd264fb34`), `scipy/integrate/_tanhsinh.py`.
//! Fixtures and provenance live in `tests/data/tanhsinh/`.
//!
//! | `scipy.integrate` | `tsci-integrate` | Checked agreement |
//! |---|---|---|
//! | `tanhsinh(f, a, b, log, maxlevel, minlevel, atol, rtol)` | [`tanhsinh`], [`tanhsinh_batch`], [`TanhSinhState`], [`TanhSinhConfig`] | Across all 70 recorded cases from `test_tanhsinh.py` (Bailey–Jeyabalan–Li `f1`–`f14`, improper transforms, real and complex log-integration, complex integrands including `gh-22681`, convergence/jumpstart/`minlevel`, and flags): `status`, `success`, `maxlevel`, and `nfev` match SciPy 1.16.3 exactly; integral values match SciPy within `1e-12` relative (scaled by `max(1, \|ref\|)`) and mpmath ground truth within the requested/achieved tolerance; error estimates match SciPy within `1e-9` relative (or `1e-14 * max(1, \|integral\|)` near machine epsilon). |
//! | `nsum(f, a, b, step, log, maxterms, tolerances)` | [`nsum`], [`nsum_batch`], [`NSumState`], [`NSumConfig`] | Across all 54 recorded cases from `test_tanhsinh.py` (`TestNSum`: finite and infinite `p`-series, linear and log modes, `maxterms`/`step` integral bounds, all five status codes, half- and doubly-infinite bounds, uphill-start decreasing check, non-divisible intervals, alternating harmonic series, and `gh-20648`): `status`, `success`, and `nfev` match SciPy 1.16.3 exactly; sum values match SciPy within `1e-12` relative (scaled by `max(1, \|ref\|)`) and mpmath within each case's error bound; error estimates match SciPy within `1e-9` relative. |
//!
//! # Deliberate differences
//!
//! - **Scalar / batch ask/tell instead of NumPy broadcasting**: SciPy's
//!   `tanhsinh` and `nsum` broadcast array-valued `a`, `b`, `step`, and `args`
//!   and expose `preserve_shape` and `callback`. Here each state integrates or
//!   sums one scalar problem while requesting batches of abscissae (`&[f64]`).
//!   Level-by-level inspection replaces `callback` via
//!   [`TanhSinhState::current_estimate`].
//! - **Typed `maxlevel` sentinel**: When `tanhsinh` terminates before level `0`
//!   (equal limits or `NaN` at the initial probe), [`TanhSinhResult::maxlevel`]
//!   is `None` instead of SciPy's `-1`.
//! - **Strict tolerance validation**: `NaN` in `atol` or `rtol` is rejected by
//!   [`ConfigError::InvalidTolerance`] in both linear and log modes (SciPy's
//!   `tanhsinh` validator does not explicitly reject `NaN`).
//! - **Real log-integration with reversed limits**: In `log = true` mode with
//!   `b < a`, SciPy promotes a real integrand's return dtype to complex to add
//!   `i * pi`. Because Rust's return type is static, calling [`tanhsinh`] or
//!   [`TanhSinhState::new`] with `T = f64`, `log = true`, and `b < a` returns
//!   [`ConfigError::ReversedLimitsForRealLog`]; use `T = Complex<f64>` (which
//!   handles signed log-integrals and reversed limits identically to SciPy).

mod error;
mod logsumexp;
mod nsum;
mod scalar;
mod tanhsinh;

pub use error::{ConfigError, TellError};
pub use nsum::{nsum, nsum_batch, NSumConfig, NSumResult, NSumState, NSumStatus, NSumStep};
pub use scalar::{c64, Complex, QuadratureValue};
pub use tanhsinh::{
    tanhsinh, tanhsinh_batch, TanhSinhConfig, TanhSinhResult, TanhSinhState, TanhSinhStatus,
    TanhSinhStep, MAX_SUPPORTED_LEVEL,
};
