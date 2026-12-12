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
//! # Tolerances in the caller's coordinate
//!
//! Each method stops on a test in `x` itself, as SciPy does, so the tolerance
//! has the units of `x` and, except for bounded's `xatol`, scales with `|x|`.
//! None of the methods knows the width over which the objective changes.
//!
//! | Method | Stops when | Width it can stop at |
//! |---|---|---|
//! | Brent | `\|x - m\| < 2·tol1 - (b - a)/2`, with `tol1 = xtol·\|x\| + 1e-11` and `m` the midpoint of the bracket `[a, b]` | half-width about `2·(xtol·\|x\| + 1e-11)`: relative to `\|x\|`, with an absolute `1e-11` near zero |
//! | Golden | `\|x3 - x0\| <= xtol·(\|x1\| + \|x2\|)` for the outer points `x0, x3` and inner points `x1, x2` | width about `2·xtol·\|x\|`, relative, with no absolute floor |
//! | Bounded | `\|x - m\| <= 2·tol1 - (b - a)/2`, with `tol1 = sqrt(eps)·\|x\| + xatol/3` | half-width about `2·(1.48e-8·\|x\| + xatol/3)`: `xatol` is absolute, but the floor `sqrt(eps)·\|x\|` grows with the coordinate and no option lowers it |
//!
//! Binary64 sets a limit below all of these: adjacent `f64` values near `x` are
//! about `2.2e-16·|x|` apart, so no tolerance locates a minimum more finely
//! than that spacing.
//!
//! When the minimum sits at a location `c` much larger than the scale `s` of
//! the problem, these coordinate-relative terms can exceed `s`. A method may
//! then stop on its first test and still report
//! [`ScalarTermination::Converged`]. With `c = 1e308`, `s = 1e294`, objective
//! `((x - c)/s)²` and `xtol = 1e-9`, Brent and golden from the bracket
//! `(c - 2s, c + 0.3s, c + 3s)` stop at `(x - c)/s ≈ 0.299`, and bounded on
//! `[c - 2s, c + 3s]` stops at `(x - c)/s ≈ -0.0998`. The `f64` spacing near
//! `c` is itself about `0.02·s`. The stopping tests are SciPy 1.16.3's, and
//! golden stops where SciPy does. SciPy's Brent and bounded overflow forming
//! the bracket midpoint near `1e308` and run to their iteration limits
//! instead; this module forms the midpoint without overflow and stops on the
//! same test (see `docs/upstream-issues.md`).
//!
//! Minimize instead in the dimensionless coordinate `t = (x - c)/s`, where `c`
//! estimates the location and `s` the scale, and map the result back with
//! `x = c + s·t`. The tolerances then apply to `t`. Mapping back rounds to the
//! `f64` spacing at `c`, so the returned `x` resolves the minimum only to about
//! half that spacing, `ulp(c)/(2s)` in units of `t`. Keep `t` when that is not
//! enough:
//!
//! ```
//! use tsci_optimize::minimize_scalar::{
//!     bounded, brent, golden, MinimizeScalarConfig, ScalarInput, ScalarMethod,
//! };
//!
//! let (c, s) = (1e308_f64, 1e294_f64);
//! // The minimum of ((x - c)/s)² is x = c, that is t = 0.
//! let in_t = |t: f64| t * t;
//! let bracket = ScalarInput::Bracket3(-2.0, 0.3, 3.0);
//! let reports = [
//!     brent(in_t, &MinimizeScalarConfig::new(ScalarMethod::Brent, bracket).with_xtol(1e-9))?,
//!     golden(in_t, &MinimizeScalarConfig::new(ScalarMethod::Golden, bracket).with_xtol(1e-9))?,
//!     bounded(
//!         in_t,
//!         &MinimizeScalarConfig::new(ScalarMethod::Bounded, ScalarInput::Bounds(-2.0, 3.0))
//!             .with_xtol(1e-9),
//!     )?,
//! ];
//! let spacing = c.next_up() - c; // about 2e292, that is 0.02·s
//! for report in reports {
//!     // In t the minimum is found to the tolerance.
//!     assert!(report.x.abs() <= 1e-8, "t = {}", report.x);
//!     // Back in x it is exact to the f64 spacing at c.
//!     let x = c + s * report.x;
//!     assert!((x - c).abs() <= spacing);
//! }
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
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
