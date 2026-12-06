//! Scalar root-finding algorithms from SciPy's `scipy.optimize`.
//!
//! The bracketing algorithms are `bisect`, `brentq`, `brenth`, `ridder`, and
//! `toms748`; open methods are Newton, secant, and Halley; `fixed_point`
//! implements ordinary iteration and Steffensen acceleration. Every solver is
//! available as an ask/tell state and as a closure driver. The state owns its
//! iteration data and never stores a callback, allowing a caller to pause,
//! serialize, or batch requests.
//!
//! # SciPy mapping
//!
//! The implementation follows SciPy v1.16.3 at commit
//! `b9105ccc2237f57acb1060202cd77f6dd264fb34`; the upstream BSD-3-Clause
//! notice is included in `LICENSE-BSD-3-Clause-scipy`.
//!
//! | SciPy entry point | Rust API | Checked agreement |
//! |---|---|---|
//! | `optimize.bisect`, `brentq`, `brenth`, `ridder` | [`bisect`], [`brentq`], [`brenth`], [`ridder`] and [`RootScalarState`] | On the committed Alefeld–Potra–Shi smooth collection, every requested point agrees within 1e-12 relative, callback counts and iterations match, and roots agree within 1e-12 relative. |
//! | `optimize.toms748` | [`toms748`] and [`RootScalarState`] | On the same collection, every requested point agrees within 1e-12 relative, callback counts and iterations match, and roots agree within 1e-12 relative. |
//! | `optimize.newton` (Newton, secant, Halley) | [`newton`], [`secant`], [`halley`] and [`RootScalarState`] | On three APS scalar cases and six `root_scalar` dispatch cases, callback kinds and points agree within 1e-12 relative, counts match, and roots agree within 1e-12 relative. |
//! | `optimize.root_scalar` | [`root_scalar`] | Dispatch requests are replayed for Newton, secant, Halley, and bracketed methods; this Rust API uses explicit typed configuration and does not provide SciPy's generic `args` tuple or `RootResults` flags. |
//! | `optimize.fixed_point` | [`fixed_point`] and [`FixedPointState`] | `iteration` and `del2` callbacks and roots agree with the recorded `sqrt` case within 1e-12 relative; the report represents max-iteration/non-finite outcomes instead of raising. |
//!
//! Numerical deviations and input differences:
//!
//! - Root methods return a [`RootReport`] with an explicit [`RootTermination`]
//!   for a sign error, zero derivative, non-finite value, or iteration limit.
//!   SciPy's convenience APIs raise in some of these cases when `disp=True`;
//!   the Rust closure drivers preserve the computation and return the status.
//! - The `root_scalar` driver approximates a missing Newton derivative using
//!   SciPy's signed two-point step and rounded displacement. The objective
//!   closure is called again at the current point and at the perturbed point;
//!   `RootReport::function_calls` counts solver-level function and derivative
//!   requests, as SciPy's `RootResults` does, rather than those internal calls.
//!   It accepts a scalar `f64`, does not support complex
//!   roots, array inputs, SciPy's tuple `args`, callbacks, or SciPy `RootResults`.
//! - Configuration rejects non-finite input points and invalid tolerances
//!   before iteration. SciPy's low-level wrappers have some method-specific
//!   differences in when they reject malformed values.
//! - Fixed-point `maxiter` exhaustion is represented in the report. SciPy's
//!   `fixed_point` raises `RuntimeError` on exhaustion.
//! - At a TOMS 748 inverse-interpolation endpoint that rounds onto the current
//!   bracket boundary, the state permits a repeated evaluation. SciPy's
//!   preceding floating-point arithmetic can leave the same candidate one ulp
//!   inside; the requests still agree within the replay tolerance.
//!
//! # Example
//!
//! ```
//! use tsci_optimize::root_scalar::{brentq, RootInput, RootMethod, RootScalarConfig};
//!
//! let config = RootScalarConfig::new(RootMethod::Brentq, RootInput::Bracket(0.0, 2.0));
//! let result = brentq(|x| x * x - 1.0, &config)?;
//! assert!((result.root - 1.0).abs() < 1e-10);
//! # Ok::<(), tsci_optimize::root_scalar::RootScalarError>(())
//! ```

mod bracketing;
mod config;
mod driver;
mod fixed_point;
mod state;

pub use config::{ConfigError, RootInput, RootMethod, RootScalarConfig};
pub use driver::{
    bisect, brenth, brentq, halley, newton, ridder, root_scalar, secant, toms748, RootScalarError,
};
pub use fixed_point::{
    fixed_point, FixedPointConfig, FixedPointError, FixedPointMethod, FixedPointReport,
    FixedPointState, FixedPointStep,
};
pub use state::{
    EvaluationKind, EvaluationValue, RootReport, RootRequest, RootScalarState, RootStep,
    RootTermination, TellError,
};
