//! Pure Rust numerical integration: [`quad`] (QUADPACK QAGS, QAGI and QAGP), [`fixed_quad`],
//! [`newton_cotes`], double-exponential quadrature ([`tanhsinh`]) and series summation ([`nsum`]).
//!
//! This crate is an independent core: it has no tenferro dependency and no native build
//! dependency. The weighted QUADPACK routines (`weight = "cos"`, `"sin"`, `"alg"`, `"cauchy"`) are a
//! follow-up.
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
//! # Batches instead of callbacks per point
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
//! The reference is SciPy 1.16.3 (commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`). Data and
//! tolerances: `tests/data/quad/*.csv`, generated and checked by
//! `scripts/gen_integrate_quad_reference.py` (SciPy 1.16.3, NumPy 2.3.5, mpmath 1.3.0), with
//! the integrand values handed to SciPy rounded from 50-digit mpmath so the data does not depend
//! on the platform's libm.
//!
//! | `scipy.integrate` | `tsci-integrate` | Agreement |
//! |---|---|---|
//! | `quad(func, a, b)`, finite `a`, `b` (QUADPACK `dqagse`) | [`quad`] with empty [`QuadOptions::points`] | `neval`, `last` and `ier` equal to SciPy in all 32 recorded cases (SciPy's own tests, endpoint and interior singularities, oscillatory, sharp peak, step, tight tolerances, subdivision limit, divergent); `value` within `1e-12` (relative to `max(1, \|v\|)`), `abserr` within `1e-6` relative (`0.1` in the one case at `epsrel` of 50 epsilon); `\|value - exact\| <= abserr` against the mpmath closed form |
//! | `quad` with an infinite limit (`dqagie`) | [`quad`] | as above for 9 infinite-range cases, including `a > b` and both limits infinite |
//! | `quad(..., points=[...])` (`dqagpe`) | [`quad`] with non-empty [`QuadOptions::points`] | as above for 6 cases; points are sorted, de-duplicated and clipped to `(a, b)` as SciPy does |
//! | `quad(..., full_output=1)` `infodict` | [`QuadResult`] (`neval`, `last`, `alist`, `blist`, `rlist`, `elist`, `iord`) | `neval` and `last` equal to SciPy; the lists have `last` entries |
//! | QUADPACK `ier` | [`QuadIer`] | codes 0 to 7 with SciPy's meanings; `ier` 1 to 5 equal to SciPy in the recorded cases |
//! | `fixed_quad(func, a, b, n=5)` | [`fixed_quad`] | `1e-13` relative to SciPy for 9 cases; exact cases agree with mpmath to `1e-14` |
//! | QuadGK.jl `kronrod(n)` | [`kronrod`] | Orders 1–20: nodes within `1e-13` absolute and weights within `2e-12` relative of 50-digit mpmath references; exact for monomials through degree `3n + 1` within `2e-13` absolute for orders 1–30; QUADPACK static rules at 15, 21, 31, 41, 51 and 61 points and tensor4all-rs static rules at 15, 31, 41, 51 and 61 points within `5e-14` absolute for nodes and `2e-12` relative for weights; CI compares host outputs on Ubuntu and macOS at the same limits for `n = 7, 10, 15, 20, 25, 30, 31, 64, 128, 256, 512` |
//! | `newton_cotes(rn, equal=0)` | [`newton_cotes`] | orders 1 to 14 equal to SciPy's table (exact); the general path to `1e-11` of `max \|w\|` (orders 15 and 20: `6e-13`, `1e-11`) of SciPy and mpmath; `B` to mpmath within `1e-4` relative at order 20 |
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
//!
//! [`tanhsinh`] and [`nsum`] are driven by ask/tell state machines ([`TanhSinhState`], [`NSumState`]) that
//! request batches of real abscissae (`&[f64]`) and accept evaluated slices back.
//!
//! # tanh-sinh and series summation example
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
//! # SciPy mapping (tanh-sinh and nsum)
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
//! # Deliberate differences (tanh-sinh and nsum)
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

#![deny(missing_docs)]

mod error;
mod fixed;
mod kronrod;
mod logsumexp;
mod newton_cotes;
mod nsum;
mod quad;
mod quadpack;
mod scalar;
mod tanhsinh;

pub use error::{ConfigError, QuadratureError, TellError};
pub use fixed::{fixed_quad, MAX_GAUSS_ORDER};
pub use kronrod::{kronrod, GaussKronrodRule, KronrodError};
pub use newton_cotes::{newton_cotes, NewtonCotes, NewtonCotesNodes};
pub use nsum::{nsum, nsum_batch, NSumConfig, NSumResult, NSumState, NSumStatus, NSumStep};
pub use quad::{pointwise, quad, Integrand, QuadIer, QuadOptions, QuadResult};
pub use scalar::{c64, Complex, QuadratureValue};
pub use tanhsinh::{
    tanhsinh, tanhsinh_batch, TanhSinhConfig, TanhSinhResult, TanhSinhState, TanhSinhStatus,
    TanhSinhStep, MAX_SUPPORTED_LEVEL,
};
