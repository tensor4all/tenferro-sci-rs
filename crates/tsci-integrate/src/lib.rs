//! Pure Rust sampled-data integration, adaptive and tanh-sinh quadrature,
//! quadrature rules, and series summation.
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
//! # Tanh-sinh and summation SciPy mapping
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
//! # Tanh-sinh and summation differences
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
//!
//! # Sampled data and other quadrature routines
//!
//! The sampled-data routines below operate on `f64` slices (`&[f64]`). Multi-axis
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
//! | `quad_vec(f, a, b, epsabs, epsrel, norm, limit, points, quadrature, full_output)` | [`QuadVecState`] (`new`, `ask`, `tell`, `report`), [`QuadVecOptions`], [`QuadVecNorm`], [`QuadVecQuadrature`], [`QuadVecReport`], [`QuadVecStatus`] | All 9 committed reference cases in `tests/data/quad_vec.json` (`tests/quad_vec_reference.py`, SciPy 1.16.3; `gk21`, `gk15`, `trapezoid` × `norm="2"`, `"max"`, semi-infinite, double-infinite, interior breakpoint): `neval` and `status` equal SciPy exactly; `integral` within `2e-13` abs + `2e-13` rel of SciPy and within `1e-5` (`trapezoid`) / `2e-9` (GK) of analytic values; `error` within `2e-14` abs + `2e-7` rel of SciPy |
//! | `nquad(func, ranges, opts, full_output)` | [`nquad`] with [`NQuadLevel`]s (fixed or dependent ranges and [`QuadOptions`]), [`NQuadIntegrand`]; [`NQuadResult`] with [`NQuadLevelReport`] per level | `neval`, and per level the number of `quad` calls, their total `neval` and the count of each `ier` code, equal to SciPy in all 8 recorded cases (SciPy's `TestNQuad`: fixed and variable limits in 4 dimensions with dependent break points, `matching_quad`, `matching_dblquad`, `dict_as_opts`; an infinite inner range; break points that clipping removes for part of the outer range; an inner subdivision limit, `ier = 1` in every inner call); `value` within `1e-12` (relative to `max(1, \|v\|)`), `abserr` within `1e-6` relative; `\|value - exact\| <= abserr + 1e-14` against mpmath closed forms (`tests/data/quad/nquad.csv`, `scripts/gen_integrate_nquad_reference.py`) |
//! | `dblquad(func, a, b, gfun, hfun, epsabs, epsrel)` | [`dblquad`] with [`LimitOfX`] limits and [`NQuadTolerance`] | as for `nquad`, in 10 cases (SciPy's `test_double_integral*`, the docstring example, `matching_dblquad`, reversed outer limits, four improper Gaussians) |
//! | `tplquad(func, a, b, gfun, hfun, qfun, rfun, epsabs, epsrel)` | [`tplquad`] with [`LimitOfX`], [`LimitOfXY`] limits | as for `nquad`, in 3 cases (SciPy's `test_triple_integral`, `matching_tplquad`, an improper Gaussian octant) |
//! | `fixed_quad(func, a, b, n=5)` | [`fixed_quad`] | `1e-13` relative to SciPy for 9 cases; exact cases agree with mpmath to `1e-14` |
//! | (none in SciPy; QuadGK.jl `kronrod(n)`) | [`kronrod`], `n` in `1..=`[`MAX_KRONROD_ORDER`] | Kronrod and embedded Gauss rules of orders 1–20, 25 and 30 against 50-digit mpmath within `1e-13` absolute (nodes) and `2e-12` relative (weights); orders 31, 64, 128, 256 and 512 against 80-digit mpmath within `5e-14` and `max(2e-12, n² ε)`; exact through degree `3n + 1` within `2e-13` for monomials (orders 1–30) and `4e-15` for Legendre polynomials (orders 31–512); QUADPACK's 15- to 61-point Kronrod and Gauss tables and tensor4all-rs' 15- to 61-point Kronrod tables within `5e-14` and `2e-12`. The mpmath tables are checked at two precisions and for exactness at high precision; CI compares the binary64 output of Ubuntu and macOS hosts within `5e-14` and `2e-12` |
//! | `newton_cotes(rn, equal=0)` | [`newton_cotes`] | orders 1 to 14 equal to SciPy's table (exact); the general path to `1e-11` of `max \|w\|` (orders 15 and 20: `6e-13`, `1e-11`) of SciPy and mpmath; `B` to mpmath within `1e-4` relative at order 20 |
//!
//! # Deliberate differences
//!
//! ## Sampled data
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
//! - **Weighted routines** (`dqawoe`, `dqawfe`, `dqawse`, `dqawce`) and complex integrands are not
//!   provided by `quad`, nor by `nquad` (no `weight`, `wvar`, `wopts` options).
//!
//! ## Multiple integrals (`nquad`, `dblquad`, `tplquad`)
//!
//! - **Batches at fixed outer coordinates**: the integrand is an [`NQuadIntegrand`] that receives the
//!   innermost nodes of one rule application as a slice, with the outer coordinates (innermost
//!   first) that the whole batch shares; the result equals evaluating the nodes one at a time. Each
//!   node of an outer level runs one inner [`quad`] in turn, as SciPy does. A resumable ask/tell
//!   driver and scheduling across inner integrals are not provided.
//! - **Extra arguments**: SciPy's `args` (`t0, ..., tm`, appended to every call) are captured by the
//!   closures instead.
//! - **Status per level**: SciPy turns a nonzero `ier` of any inner `quad` into an
//!   `IntegrationWarning` and reports only the innermost `neval`. [`NQuadResult::levels`] keeps,
//!   per level, the number of calls, their `neval` and the count of each [`QuadIer`];
//!   [`NQuadResult::success`] is `true` when every call returned [`QuadIer::Success`].
//! - **Errors**: the first [`QuadratureError`] of any inner call (for example limits that become NaN
//!   for some outer coordinates) stops the integration and is returned; an empty list of levels is
//!   [`QuadratureError::NoLevels`].
//! - **`points=[]`**: a level whose options give break points passes them to `quad` after clipping to
//!   `[low, high]`, so QAGP runs even when none survive, as in SciPy (an infinite range with break
//!   points is an error even then). Empty [`QuadOptions::points`] means no break points; SciPy's
//!   explicit `opts={'points': []}` (QAGP with none) cannot be written.
//!
//! ## Adaptive vector quadrature (`QuadVecState`)
//!
//! - **Ask/tell batch interface**: instead of a Python callback with `workers` and `cache_size`,
//!   [`QuadVecState`] exposes `ask(&mut self) -> Option<(&[f64], usize)>` (one round of evaluation
//!   nodes in user coordinates together with the fixed output `width`), `tell(&mut self, values: &[f64])`
//!   (node-major flat buffer of length `nodes.len() * width`), and `report(&mut self) -> Option<QuadVecReport>`.
//!   `workers` and `cache_size` have no counterpart: the caller controls batch evaluation and all active
//!   subinterval integrals are retained in memory.
//! - **Built-in norms only**: [`QuadVecNorm::Two`] (`"2"`) and [`QuadVecNorm::Max`] (`"max"`) are
//!   supported; custom callable norms and complex integrands are not provided.
//! - **Strict argument validation**: `NaN` bounds, `NaN` breakpoints, zero `width`, and negative or
//!   `NaN` `epsabs`/`epsrel` return [`QuadratureError`].

#![deny(missing_docs)]

mod error;
mod fixed;
mod kronrod;
mod newton_cotes;
mod nquad;
mod quad;
mod quad_vec;
mod quadpack;
mod samples;

pub use error::{IntegrateError, QuadratureError};
pub use fixed::{fixed_quad, MAX_GAUSS_ORDER};
pub use kronrod::{kronrod, GaussKronrodRule, KronrodError, MAX_KRONROD_ORDER};
pub use newton_cotes::{newton_cotes, NewtonCotes, NewtonCotesNodes};
pub use nquad::{
    dblquad, nquad, tplquad, LimitOfX, LimitOfXY, NQuadIntegrand, NQuadLevel, NQuadLevelReport,
    NQuadResult, NQuadTolerance,
};
pub use quad::{pointwise, quad, Integrand, QuadIer, QuadOptions, QuadResult};
pub use quad_vec::{
    QuadVecNorm, QuadVecOptions, QuadVecQuadrature, QuadVecReport, QuadVecState, QuadVecStatus,
};
pub use samples::{
    cumulative_simpson, cumulative_trapezoid, romb, simpson, trapezoid, SampleSpacing,
};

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
