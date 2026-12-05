//! Interpolation and rational approximation in pure Rust: [`Aaa`], the
//! [`FloaterHormannInterpolator`] rational interpolant, and polynomial
//! [`BarycentricInterpolator`] with [`barycentric_interpolate`]. The rational
//! interpolants share [`BarycentricRational`].
//!
//! The crate is an independent core: it depends on no tenferro crate, takes plain slices (`&[f64]` or `&[Complex<f64>]`) and
//! returns `Vec`s. The tensor, autodiff and batching layer is `tenferro-interpolate`'s job. The linear algebra (the SVD that
//! gives the weights, the generalized eigenvalue problem for poles and roots, the Cauchy-matrix products) is
//! [colmat](https://crates.io/crates/colmat)'s; nothing else is used besides `num-complex` (the public complex type) and
//! `thiserror`.
//!
//! ```
//! use tsci_interpolate::{c64, Aaa, AaaConfig};
//!
//! // A Green's function G(iw) = sum_j a_j / (iw - e_j) sampled on fermionic Matsubara frequencies: AAA recovers its poles
//! // e_j and residues a_j.
//! let beta = 20.0;
//! let iw: Vec<c64> = (0..40).map(|n| c64::new(0.0, (2 * n + 1) as f64 * std::f64::consts::PI / beta)).collect();
//! let (e, a) = ([-1.0, 0.2, 0.9], [0.3, 0.5, 0.2]);
//! let g: Vec<c64> = iw.iter().map(|&z| (0..3).map(|j| c64::new(a[j], 0.0) / (z - e[j])).sum()).collect();
//!
//! let fit = Aaa::fit(&iw, &g, &AaaConfig::default()).unwrap();
//! assert!(fit.report().converged);
//! let (poles, residues) = (fit.poles().unwrap(), fit.residues().unwrap());
//! assert_eq!(poles.len(), 3);
//! for (ej, aj) in e.iter().zip(a) {
//!     let i = (0..3).min_by(|&p, &q| (poles[p].re - ej).abs().total_cmp(&(poles[q].re - ej).abs())).unwrap();
//!     assert!((poles[i] - c64::new(*ej, 0.0)).norm() < 1e-10);
//!     assert!((residues[i] - c64::new(aj, 0.0)).norm() < 1e-10);
//! }
//! ```
//!
//! # SciPy mapping
//!
//! The references are SciPy 1.16.3 (commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`),
//! `scipy/interpolate/_bary_rational.py` and `_polyint.py`. The goal is
//! mathematical parity, not bit-for-bit agreement. Reference tolerances and
//! case qualifications are recorded in `tests/data/aaa/README.md` and
//! `tests/data/barycentric/README.md`.
//!
//! | `scipy.interpolate` | `tsci-interpolate` | Agreement |
//! |---|---|---|
//! | `AAA(x, y, rtol=None, max_terms=100, clean_up=True, clean_up_tol=1e-13)` | [`Aaa::fit`], [`Aaa::fit_best_effort`], [`AaaConfig`] (`Default` is SciPy's defaults) | The same support points and values, number of iterations and outcome on every recorded run except the four rounding-level fits (`rtol = 0` past the resolution of the function, where SciPy's own weights are noise: a prefix of the support points); the function at finite points to `1e-8`, the poles, residues and roots near the data to `1e-5`; the weights only to `1e-2` (see below) |
//! | `AAA.support_points`, `AAA.support_values` | [`Aaa::support_points`], [`Aaa::support_values`] | Equal (they are samples) |
//! | `AAA.weights` | [`Aaa::weights`] | Up to a scalar factor and the conditioning of the SVD |
//! | `AAA.errors` | [`Aaa::errors`] | Within `3e-2` of `max(error, 1e-13 max\|f\|)`, the rest is rounding |
//! | `AAA.__call__` | [`Aaa::eval`], [`Aaa::eval_one`] | `1e-11` at finite points, `1e-12` at infinity, SciPy's weights in |
//! | `AAA.poles()`, `.residues()`, `.roots()` | [`Aaa::poles`], [`Aaa::residues`], [`Aaa::roots`] | `1e-6`, `1e-5`, `1e-5`, SciPy's weights in |
//! | `AAA.clean_up(cleanup_tol)` | [`Aaa::clean_up`] | The same doublets and support points; the new weights are optimal for the least-squares problem |
//! | `FloaterHormannInterpolator(x, f, d=3)` | [`FloaterHormannInterpolator::new`], [`FloaterHormannInterpolator::with_degree`] | Values and weights agree for finite real nodes after dropping non-finite value rows, sorting and retaining the first surviving duplicate; weights are compared up to scale |
//! | `FloaterHormannInterpolator.__call__` | [`FloaterHormannInterpolator::eval`] | `2e-13` relative or `2e-14` absolute for the recorded SciPy values |
//! | `_BarycentricRational.__call__`, `.poles`, `.residues`, `.roots` | [`BarycentricRational`] | As above; evaluation also for a batch shape, see below |
//! | `BarycentricInterpolator(xi, yi=None)` | [`BarycentricInterpolator::new`], [`BarycentricInterpolator::with_weights`] | Finite distinct nodes; supplied weights are normalized by a common scale |
//! | `BarycentricInterpolator.xi`, `.yi`, `.wi` | [`BarycentricInterpolator::points`], [`BarycentricInterpolator::values`], [`BarycentricInterpolator::weights`] | The node, sample-value, and normalized-weight slices |
//! | `BarycentricInterpolator.set_yi(yi)` | [`BarycentricInterpolator::set_yi`] | Same values and atomic validation |
//! | `BarycentricInterpolator.add_xi(xi, yi)` | [`BarycentricInterpolator::add_xi`] | Recomputes weights from all nodes; SciPy 1.16.3's incremental update has a sign defect (recorded below and in `docs/upstream-issues.md`) |
//! | `BarycentricInterpolator.__call__` | [`BarycentricInterpolator::eval`] | `2e-13` relative or `2e-14` absolute for the recorded values |
//! | `BarycentricInterpolator.derivative(x, der)` | [`BarycentricInterpolator::derivative`], [`BarycentricInterpolator::derivatives`] | Checked on nodes and away from nodes through degree plus one |
//! | `barycentric_interpolate(xi, yi, x, der=0)` | [`barycentric_interpolate`] | Evaluates the requested derivative from computed polynomial weights |
//! | the `RuntimeWarning` "failed to converge" | [`Aaa::fit`] returns [`AaaError::NotConverged`]; [`Aaa::fit_best_effort`] returns the fit and [`AaaReport::converged`]` == false` | Deliberate: see below |
//!
//! Not provided: `pade` and the multivariate case (AAA approximates a function of one variable).
//!
//! # How a caller learns that the fit did not converge
//!
//! SciPy emits a `RuntimeWarning` and returns the fit. Here [`Aaa::fit`] returns [`AaaError::NotConverged`] (carrying
//! `max_terms`, the last `max |f - r|` and the tolerance); [`Aaa::fit_best_effort`] returns the fit, and
//! [`Aaa::report`]`().converged` is `false`. [`AaaReport`] also holds the number of iterations, the last error, the
//! tolerance and the number of Froissart doublets removed (SciPy: "N Froissart doublets detected"). Every other warning-free
//! failure SciPy has is an [`AaaError`] too.
//!
//! # Deliberate differences
//!
//! Each is recorded where it is implemented and, where it concerns SciPy's behavior, in `docs/upstream-issues.md`.
//!
//! - The non-convergence warning becomes an error or a report field (above). SciPy also warns when the tolerance is met at
//!   exactly iteration `max_terms`; `converged` is `true` there.
//! - Inputs that SciPy accepts silently and then fails on with an obscure numpy `ValueError` (a NaN or negative `rtol`, no
//!   finite sample) are [`AaaError`] values with a message that says what is wrong.
//! - An eigenvalue at infinity (the pencil of poles and roots has `B = diag(0, 1, ..., 1)`) is dropped when it is exactly
//!   infinite or NaN, as in SciPy; one that the solver returns as a huge finite number is kept, as in SciPy. Which of the two
//!   happens depends on the LAPACK or colmat rounding, so a root or pole of magnitude `1e14` or more is such an eigenvalue.
//! - [`Scalar`] is sealed (`f64` and `Complex<f64>`), where the cores that need only vector operations are generic over a
//!   caller-defined scalar: AAA is built on colmat's SVD, generalized eigenvalue solver and product, which exist for those two
//!   types only (see [`Scalar`]).
//! - Real data are real: `f64` input runs in real arithmetic like SciPy's `float64` path. SciPy's `x` and `y` may differ in
//!   dtype (real `x`, complex `y`); here they are one type, so convert `x` to `Complex<f64>`.
//! - SciPy's `y` must be one-dimensional for `AAA`. The Floater-Hormann and polynomial interpolators accept trailing batch
//!   axes; Floater-Hormann evaluation gives each batch entry its own limit at infinity (SciPy 1.16.3 sums over the batch axis).
//! - Polynomial `add_xi` recomputes all weights after validation. SciPy 1.16.3 updates prior weights with the wrong sign,
//!   producing incorrect values and derivatives after an append; see `docs/upstream-issues.md`.
//! - This crate uses one scalar type for nodes and values (`f64` or `Complex<f64>`), and stores values in sample-major order
//!   with trailing batch entries, `values[node * batch_len + batch]`.

#[cfg(test)]
extern crate self as tsci_interpolate;

mod aaa;
mod barycentric;
mod floater_hormann;
mod interpolation;
mod linalg;
mod polynomial;
mod scalar;

pub use aaa::{Aaa, AaaConfig, AaaError, AaaReport};
pub use barycentric::{BarycentricError, BarycentricRational};
pub use floater_hormann::FloaterHormannInterpolator;
pub use interpolation::InterpolationError;
pub use linalg::LinalgError;
pub use polynomial::{barycentric_interpolate, BarycentricInterpolator};
pub use scalar::{c64, Complex, Scalar};
