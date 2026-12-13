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
//! # Adaptive quadrature
//!
//! ```
//! use tsci_integrate::{pointwise, quad, QuadIer, QuadOptions};
//!
//! // The integral of exp(-x) log(1/x) over (0, inf) is Euler's constant.
//! let r = quad(
//!     &mut pointwise(|x: f64| -(-x).exp() * x.ln()),
//!     0.0,
//!     f64::INFINITY,
//!     &QuadOptions::default(),
//! )
//! .unwrap();
//! assert!((r.value - 0.5772156649015329).abs() < 1e-8);
//! assert_eq!(r.ier, QuadIer::Success);
//! ```
//!
//! ## Batches instead of callbacks per point
//!
//! The integrand is an [`Integrand`]: it receives the nodes of one rule application as a slice
//! (21 nodes for the 21-point Gauss-Kronrod rule of QAGS and QAGP, 15 for QAGI, 30 when both limits are
//! infinite, `n` for [`fixed_quad`]) and fills the values, so a caller such as `tenferro-integrate`
//! can evaluate them as one tensor. The adaptive control flow stays inside [`quad`] and calls the
//! integrand once per rule application. A suspendable ask/tell state machine (the caller drives each
//! batch from outside) is not provided yet; the batch callback gives the same batch boundaries.
//!
//! # SciPy mapping
//!
//! The reference is SciPy 1.16.3 (commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`).
//!
//! - Sampled data (`scipy/integrate/_quadrature.py`): the 78 recorded cases in
//!   `tests/data/samples/cases.csv`, generated and checked by
//!   `scripts/gen_integrate_samples_reference.py`.
//! - Adaptive and fixed-order quadrature (`scipy/integrate/__quadpack.c`, `_quadrature.py`):
//!   `tests/data/quad/*.csv`, generated and checked by `scripts/gen_integrate_quad_reference.py`
//!   (SciPy 1.16.3, NumPy 2.3.5, mpmath 1.3.0), with the integrand values handed to SciPy rounded
//!   from 50-digit mpmath so the data does not depend on the platform's libm.
//!
//! | `scipy.integrate` | `tsci-integrate` | Agreement |
//! |---|---|---|
//! | `trapezoid(y, x=None, dx=1.0)` | [`trapezoid`] with [`SampleSpacing`] | Checked to `1e-14` absolute + `1e-13` relative against SciPy 1.16.3 across uniform, non-uniform, decreasing, parametric, empty, `N = 1`, `N = 2`, and Gaussian cases; exact linear cases agree with `mpmath` to `1e-13` (`1e-7` for the 200-point normal pdf) |
//! | `cumulative_trapezoid(y, x=None, dx=1.0, initial=None)` | [`cumulative_trapezoid`] | Checked to `1e-14` absolute + `1e-13` relative against SciPy 1.16.3 for `initial = None` and `Some(0.0)`, uniform, non-uniform, decreasing, non-monotone, `N = 1`, and `N = 2`; exact linear cases agree with `mpmath` to `1e-13` |
//! | `simpson(y, x=None, *, dx=1.0)` | [`simpson`] | Checked to `1e-14` absolute + `1e-13` relative against SciPy 1.16.3 for odd `N`, even `N` (Cartwright correction), uniform and non-uniform `x`, decreasing `x`, repeated `x`, `N = 1`, and `N = 2`; exact quadratic and odd-`N` uniform cubic cases agree with `mpmath` to `1e-13` |
//! | `cumulative_simpson(y, *, x=None, dx=1.0, initial=None)` | [`cumulative_simpson`] | Checked to `1e-14` absolute + `1e-13` relative against SciPy 1.16.3 for uniform and non-uniform `x`, arbitrary `initial`, `N = 1`, `N = 2` (trapezoidal fallback), odd `N`, even `N`, and zero/negative `dx`; exact quadratic cases agree with `mpmath` to `1e-13` |
//! | `romb(y, dx=1.0)` | [`romb`] | Checked to `1e-14` absolute + `1e-13` relative against SciPy 1.16.3 for `N = 2, 3, 5, 9, 17, 33` and negative `dx`; exact polynomial cases agree with `mpmath` to `1e-12`, `cos(0.2 x)` to `1e-8`, and `exp(x)` on 33 points to `1e-12` |
//! | `quad(func, a, b)`, finite `a`, `b` (QUADPACK `dqagse`) | [`quad`] with empty [`QuadOptions::points`] | `neval`, `last` and `ier` equal to SciPy in all 32 recorded cases (SciPy's own tests, endpoint and interior singularities, oscillatory, sharp peak, step, tight tolerances, subdivision limit, divergent); `value` within `1e-12` (relative to `max(1, \|v\|)`), `abserr` within `1e-6` relative (`0.1` in the one case at `epsrel` of 50 epsilon); `\|value - exact\| <= abserr` against the mpmath closed form |
//! | `quad` with an infinite limit (`dqagie`) | [`quad`] | as above for 9 infinite-range cases, including `a > b` and both limits infinite |
//! | `quad(..., points=[...])` (`dqagpe`) | [`quad`] with non-empty [`QuadOptions::points`] | as above for 6 cases; points are sorted, de-duplicated and clipped to `(a, b)` as SciPy does |
//! | `quad(..., full_output=1)` `infodict` | [`QuadResult`] (`neval`, `last`, `alist`, `blist`, `rlist`, `elist`, `iord`) | `neval` and `last` equal to SciPy; the lists have `last` entries |
//! | `fixed_quad(func, a, b, n=5)` | [`fixed_quad`] | `1e-13` relative to SciPy for 9 cases; exact cases agree with mpmath to `1e-14` |
//! | (none in SciPy; QuadGK.jl `kronrod(n)`) | [`kronrod`], `n` in `1..=`[`MAX_KRONROD_ORDER`] | Kronrod and embedded Gauss rules of orders 1–20, 25 and 30 against 50-digit mpmath within `1e-13` absolute (nodes) and `2e-12` relative (weights); orders 31, 64, 128, 256 and 512 against 80-digit mpmath within `5e-14` and `max(2e-12, n² ε)`; exact through degree `3n + 1` within `2e-13` for monomials (orders 1–30) and `4e-15` for Legendre polynomials (orders 31–512); QUADPACK's 15- to 61-point Kronrod and Gauss tables and tensor4all-rs' 15- to 61-point Kronrod tables within `5e-14` and `2e-12`. The mpmath tables are checked at two precisions and for exactness at high precision; CI compares the binary64 output of Ubuntu and macOS hosts within `5e-14` and `2e-12` |
//! | `newton_cotes(rn, equal=0)` | [`newton_cotes`] | orders 1 to 14 equal to SciPy's table (exact); the general path to `1e-11` of `max \|w\|` (orders 15 and 20: `6e-13`, `1e-11`) of SciPy and mpmath; `B` to mpmath within `1e-4` relative at order 20 |
//!
//! # Deliberate differences
//!
//! ## Sampled data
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
//!
//! ## Adaptive and fixed-order quadrature
//!
//! # Deliberate differences
//!
//! - **Batches**: see above; values are requested in the same order as SciPy requests them, in
//!   batches.
//! - **Invalid arguments**: SciPy's `ValueError` cases (`limit < 1`, `epsabs <= 0` with a tiny `epsrel`,
//!   break points with an infinite limit, `limit <=` number of break points) are [`QuadratureError`]s.
//!   QUADPACK's `ier = 6` is never returned as a status.
//! - **`points=[]`**: SciPy routes an empty list to QAGP with no break points; here an empty
//!   [`QuadOptions::points`] means no break points (QAGS or QAGI). A non-empty list whose points all
//!   lie outside `(a, b)` still runs QAGP, as in SciPy.
//! - **`fixed_quad` nodes**: computed by Newton's iteration on the Legendre recurrence instead of
//!   `scipy.special.roots_legendre`; the order is limited to [`MAX_GAUSS_ORDER`]. SciPy's `n` may be
//!   a non-integer or exceed this only by accident of the eigensolver.
//! - **`newton_cotes` error coefficient**: for general (untabulated) rules SciPy's `B` loses digits to
//!   cancellation (`7e-6` relative error at `N = 15`, `8e-2` at `N = 20` against mpmath;
//!   `docs/upstream-issues.md`). This crate's value is closer to mpmath, so it differs from SciPy's
//!   there. SciPy's list `rn` that is not an array raises a `TypeError` for untabulated orders; the
//!   slice here has no such restriction.
//! - **Weighted routines** (`dqawoe`, `dqawfe`, `dqawse`, `dqawce`), `dblquad`, `tplquad`, `nquad`
//!   and complex integrands are not provided.

#![deny(missing_docs)]

mod error;
mod fixed;
mod kronrod;
mod newton_cotes;
mod quad;
mod quadpack;
mod samples;

pub use error::{IntegrateError, QuadratureError};
pub use fixed::{fixed_quad, MAX_GAUSS_ORDER};
pub use kronrod::{kronrod, GaussKronrodRule, KronrodError, MAX_KRONROD_ORDER};
pub use newton_cotes::{newton_cotes, NewtonCotes, NewtonCotesNodes};
pub use quad::{pointwise, quad, Integrand, QuadIer, QuadOptions, QuadResult};
pub use samples::{
    cumulative_simpson, cumulative_trapezoid, romb, simpson, trapezoid, SampleSpacing,
};
