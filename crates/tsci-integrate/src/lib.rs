//! Pure Rust numerical integration: 1-D sampled data (`trapezoid`, `simpson`, `romb`, ...),
//! adaptive quadrature `quad` (QUADPACK QAGS, QAGI, QAGP), `fixed_quad` and `newton_cotes`.
//!
//! This crate is an independent core: it has no tenferro dependency and no native
//! build dependency, and operates directly on `f64` slices (`&[f64]`). Multi-axis
//! integration, batching, autodiff, and GPU execution belong to the planned
//! `tenferro-integrate` wrapper crate.
//!
//! ```
//! use tsci_integrate::{
//!     cumulative_simpson, cumulative_trapezoid, romb, simpson, trapezoid, SampleSpacing,
//! };
//!
//! let x = [0.0, 0.5, 1.0, 1.5, 2.0];
//! let y: Vec<f64> = x.iter().map(|&t| t * t).collect();
//!
//! let trap = trapezoid(&y, SampleSpacing::Points(&x)).unwrap();
//! let simp = simpson(&y, SampleSpacing::Points(&x)).unwrap();
//! let rom = romb(&y, 0.5).unwrap();
//! let cum_trap = cumulative_trapezoid(&y, SampleSpacing::Points(&x), Some(0.0)).unwrap();
//! let cum_simp = cumulative_simpson(&y, SampleSpacing::Points(&x), Some(0.0)).unwrap();
//!
//! assert!((trap - 2.75).abs() < 1e-14);
//! assert!((simp - 8.0 / 3.0).abs() < 1e-14);
//! assert!((rom - 8.0 / 3.0).abs() < 1e-14);
//! assert_eq!(cum_trap.len(), y.len());
//! assert!((cum_simp[4] - 8.0 / 3.0).abs() < 1e-14);
//! ```
//!
//! # SciPy mapping
//!
//! The reference is SciPy 1.16.3 (commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`,
//! `scipy/integrate/_quadrature.py`). The tolerances below summarize the 78 recorded
//! cases in `tests/data/samples/cases.csv`, generated and checked by
//! `scripts/gen_integrate_samples_reference.py`.
//!
//! | `scipy.integrate` | `tsci-integrate` | Agreement |
//! |---|---|---|
//! | `trapezoid(y, x=None, dx=1.0)` | [`trapezoid`] with [`SampleSpacing`] | Checked to `1e-14` absolute + `1e-13` relative against SciPy 1.16.3 across uniform, non-uniform, decreasing, parametric, empty, `N = 1`, `N = 2`, and Gaussian cases; exact linear cases agree with `mpmath` to `1e-13` (`1e-7` for the 200-point normal pdf) |
//! | `cumulative_trapezoid(y, x=None, dx=1.0, initial=None)` | [`cumulative_trapezoid`] | Checked to `1e-14` absolute + `1e-13` relative against SciPy 1.16.3 for `initial = None` and `Some(0.0)`, uniform, non-uniform, decreasing, non-monotone, `N = 1`, and `N = 2`; exact linear cases agree with `mpmath` to `1e-13` |
//! | `simpson(y, x=None, *, dx=1.0)` | [`simpson`] | Checked to `1e-14` absolute + `1e-13` relative against SciPy 1.16.3 for odd `N`, even `N` (Cartwright correction), uniform and non-uniform `x`, decreasing `x`, repeated `x`, `N = 1`, and `N = 2`; exact quadratic and odd-`N` uniform cubic cases agree with `mpmath` to `1e-13` |
//! | `cumulative_simpson(y, *, x=None, dx=1.0, initial=None)` | [`cumulative_simpson`] | Checked to `1e-14` absolute + `1e-13` relative against SciPy 1.16.3 for uniform and non-uniform `x`, arbitrary `initial`, `N = 1`, `N = 2` (trapezoidal fallback), odd `N`, even `N`, and zero/negative `dx`; exact quadratic cases agree with `mpmath` to `1e-13` |
//! | `romb(y, dx=1.0)` | [`romb`] | Checked to `1e-14` absolute + `1e-13` relative against SciPy 1.16.3 for `N = 2, 3, 5, 9, 17, 33` and negative `dx`; exact polynomial cases agree with `mpmath` to `1e-12`, `cos(0.2 x)` to `1e-8`, and `exp(x)` on 33 points to `1e-12` |
//!
//! # Deliberate differences
//!
//! - **`x` and `dx` exclusivity**: SciPy takes both `x=None` and `dx=1.0` and ignores
//!   `dx` when `x` is given. Here [`SampleSpacing::Uniform`] and [`SampleSpacing::Points`]
//!   make the choice explicit.
//! - **`trapezoid` length validation**: When `x` is provided, [`trapezoid`] always
//!   requires `x.len() == y.len()` and returns [`IntegrateError::LengthMismatch`]
//!   otherwise. In SciPy 1.16.3, NumPy broadcasting silently returns `0.0` for
//!   `len(y) == 2, len(x) == 1` (and `len(y) == 0, len(x) == 1`).
//! - **`simpson` empty input**: SciPy raises `IndexError` on an empty slice;
//!   [`simpson`] returns [`IntegrateError::EmptyInput`].
//! - **`cumulative_simpson` non-finite coordinates**: For `y.len() >= 3`,
//!   [`cumulative_simpson`] checks `x[i + 1] - x[i] > 0.0`, so `NaN` or repeated
//!   infinite coordinates are rejected with [`IntegrateError::NotStrictlyIncreasing`]
//!   rather than propagating `NaN`.
//! - **`romb` `show` parameter**: SciPy's `show=True` prints the Richardson table to
//!   stdout; library code here does not perform console I/O, so `show` is omitted.
//! - **Axes and batching**: Only 1-D `&[f64]` slices are supported; `axis` belongs to
//!   `tenferro-integrate`.

mod error;
mod fixed;
mod newton_cotes;
mod quad;
mod samples;

pub use error::{IntegrateError, QuadratureError};
pub use fixed::{fixed_quad, MAX_GAUSS_ORDER};
pub use newton_cotes::{newton_cotes, NewtonCotes, NewtonCotesNodes};
pub use quad::{pointwise, quad, Integrand, QuadIer, QuadOptions, QuadResult};
pub use samples::{
    cumulative_simpson, cumulative_trapezoid, romb, simpson, trapezoid, SampleSpacing,
};
