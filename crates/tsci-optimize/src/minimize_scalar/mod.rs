//! Scalar minimization and downhill-bracket discovery in pure Rust.
//!
//! The ask/tell states and closure drivers reimplement SciPy 1.16.3's
//! `scipy.optimize` methods from `scipy/optimize/_optimize.py` at commit
//! `b9105ccc2237f57acb1060202cd77f6dd264fb34`. The Rust API uses explicit
//! [`ScalarMethod`] and [`ScalarInput`] selection; it does not infer a method
//! from whether callers supplied bounds or bracket points.
//! The SciPy BSD-3-Clause notice in the crate root applies to this
//! source-derived reimplementation (`LICENSE-BSD-3-Clause-scipy`).
//!
//! # SciPy mapping
//!
//! | SciPy | Rust API | Reference status |
//! |---|---|---|
//! | `bracket` | [`BracketState`], [`bracket`] | Request sequence and bracket result replay the committed SciPy cases. |
//! | `minimize_scalar(method="brent")` | [`MinimizeScalarState`], [`brent`], [`minimize_scalar`] | Recorded requests and counts match within the CSV tolerances. |
//! | `minimize_scalar(method="golden")` | [`MinimizeScalarState`], [`golden`], [`minimize_scalar`] | Recorded requests and counts match within the CSV tolerances. |
//! | `minimize_scalar(method="bounded")`, `fminbound` | [`MinimizeScalarState`], [`bounded`], [`fminbound`] | Recorded requests and counts match within the CSV tolerances. |
//!
//! [`MinimizeScalarConfig`] follows SciPy's default tolerances and iteration
//! limits. Its method-specific convenience drivers return a [`ScalarReport`]
//! with `x`, `fun`, `iterations`, `function_calls`, and [`ScalarTermination`].
//! `fminbound` returns this report instead of SciPy's default scalar-only
//! return, so status and evaluation counts remain available.
//!
//! # Known parity boundaries
//!
//! - Method selection is explicit. SciPy's default `minimize_scalar` dispatch
//!   from `bounds` or `bracket` is not inferred by this Rust API.
//! - Invalid brackets and non-finite objective values return typed reports.
//!   SciPy generally raises for invalid brackets and its non-finite objective
//!   handling can continue iterating; exact statuses/counts therefore differ
//!   on those error paths.
//! - The fixture replay compares requested coordinates and result coordinates
//!   within a documented relative tolerance; it compares call and iteration
//!   counts and discrete statuses exactly.
//!
//! # Example
//!
//! ```
//! use tsci_optimize::minimize_scalar::{brent, MinimizeScalarConfig, ScalarInput, ScalarMethod};
//!
//! let config = MinimizeScalarConfig::new(ScalarMethod::Brent, ScalarInput::Bracket(-1.0, 1.0));
//! let result = brent(|x| (x - 0.25).powi(2), &config)?;
//! assert!((result.x - 0.25).abs() < 1e-7);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod bracket;
mod config;
mod driver;
mod state;

pub use bracket::{
    BracketConfig, BracketReport, BracketState, BracketStep, BracketTellError, BracketTermination,
};
pub use config::{ConfigError, MinimizeScalarConfig, ScalarInput, ScalarMethod};
pub use driver::{bounded, bracket, brent, fminbound, golden, minimize_scalar, DriverError};
pub use state::{
    MinimizeScalarState, ScalarReport, ScalarRequest, ScalarStep, ScalarTellError,
    ScalarTermination,
};
