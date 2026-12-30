//! Interpolation and rational approximation in pure Rust: [`Aaa`], the
//! [`FloaterHormannInterpolator`] rational interpolant, and polynomial
//! [`BarycentricInterpolator`] with [`barycentric_interpolate`]. The rational
//! interpolants share [`BarycentricRational`].
//! Local piecewise-polynomial interpolation uses [`PPoly`], [`CubicHermiteSpline`], [`CubicSpline`], [`PchipInterpolator`] and
//! [`Akima1DInterpolator`]. Rectilinear-grid interpolation uses [`RegularGridInterpolator`] and [`interpn`].
//! [`ChebyshevSeries`] approximates a function that can be evaluated anywhere on an interval, at a degree chosen from its samples;
//! [`ChebyshevSeriesNd`] provides fixed-degree tensor-product Chebyshev interpolation on a box with values and gradients.
//!
//! The crate is an independent core: it depends on no tenferro crate, takes plain slices (`&[f64]` or `&[Complex<f64>]`) and
//! returns `Vec`s. The planned `tenferro-interpolate` layer adds tensor, autodiff and device integration. The linear algebra (the SVD that
//! gives the weights, the generalized eigenvalue problem for poles and roots, the Cauchy-matrix products) is
//! [colmat](https://crates.io/crates/colmat)'s. Real-node polynomial interpolation uses
//! `xprec` double-double arithmetic for extrapolation and ill-conditioned nodes.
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
//! The reference is SciPy 1.16.3 (commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`). The mapping below summarizes
//! tolerances for the recorded cases. The fixture data and its provenance are in `tests/data`.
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
//! | `PPoly` (`__call__`, `derivative`, `antiderivative`, `integrate`, `roots`) | [`PPoly`] | Values and derivatives checked to `2e-13` absolute + `2e-12` relative; direct roots through degree two to `2e-12` absolute + relative, with a cubic companion-root residual checked separately |
//! | `CubicHermiteSpline` | [`CubicHermiteSpline`] | Coefficients to `2e-14` absolute + `2e-13` relative; values, derivatives, antiderivative and integration to `2e-13` absolute + `2e-12` relative, including complex batch values |
//! | `PchipInterpolator`, `pchip_interpolate` | [`PchipInterpolator`], [`pchip_interpolate`], [`pchip_interpolate_batched`] | Coefficients to `2e-14` absolute + `2e-13` relative; values, derivatives, antiderivative and integration to `2e-13` absolute + `2e-12` relative; monotonicity checked on monotone samples |
//! | `Akima1DInterpolator` (`method="akima"` or `method="makima"`) | [`Akima1DInterpolator`], [`AkimaMethod`] | Coefficients to `2e-14` absolute + `2e-13` relative; values, derivatives, antiderivative and integration to `2e-13` absolute + `2e-12` relative, including two-point data and disabled extrapolation |
//! | `CubicSpline(x, y, axis, bc_type, extrapolate)` | [`CubicSpline::new`], [`CubicSpline::with_options`], [`BcType`], [`BoundaryCondition`] | Checked on 83 recorded SciPy runs and 10 recorded SciPy errors (`tests/data/cubic_spline`): every `bc_type` (not-a-knot, clamped, natural, periodic, `(1, v)` and `(2, v)` on either side, mixed) at `n = 2`, `n = 3`, `n = 4`, `n = 5`, `n = 40` and `n = 300`, nonuniform and ratio-1000 spacing, batch shapes with `axis` 0, 1, 2 and -1, complex ordinates and derivative values, `extrapolate` true, false and periodic, and the error cases. Coefficients, values, three derivatives, the antiderivative and an integral agree to `16 eps` times a bound derived from the problem (the slope scale `max abs(y) / h_min`, the boundary values and the polynomial's own term magnitudes); the worst recorded error is about 2 of those units. The `axis` argument is the caller's layout (move it to the front); `'periodic'` mixed with another condition, an unknown string and a derivative order other than 1 or 2 cannot be written with [`BcType`] |
//! | `RegularGridInterpolator(points, values, method, bounds_error, fill_value)` | [`RegularGridInterpolator::new`], [`GridInterpolationOptions`], [`GridInterpolationMethod`] | Linear and slinear agree with SciPy and independent mpmath references within `2e-13` relative to `max(1, abs(reference))`; nearest agrees exactly on the recorded grid and midpoint cases |
//! | `RegularGridInterpolator.__call__(xi)` | [`RegularGridInterpolator::evaluate`] | Same values and boundary behavior on the 13 recorded 1-D to 4-D cases; this API returns a flat point-major row-major buffer |
//! | `interpn(points, values, xi, method, bounds_error, fill_value)` | [`interpn`] | Same contract and case-specific tolerances as `RegularGridInterpolator::evaluate` |
//! | `RegularGridInterpolator(..., method="cubic")`, `"quintic"` | [`GridInterpolationMethod::Cubic`], [`GridInterpolationMethod::Quintic`] | SciPy solves the collocation system with `gcrotmk` (`atol=1e-6`, default `rtol=1e-5`); here it is solved exactly, one axis at a time, so results differ from SciPy's **default** by its solver error, up to `\|A^-T w\|_2 max(1e-6, 1e-5 \|values\|_2)` per value. Against mpmath within the componentwise backward-error bound `B = 16 eps N sum \|c\| prod_d (\|A_d\|^T \|A_d^-T w_d\|)`, and against SciPy with `solver=spsolve` within `2 B` (1-D to 4-D, uneven and ratio-100 spacing, descending axes, complex and batched values, extrapolation) |
//! | `method="cubic_legacy"`, `"quintic_legacy"` | [`GridInterpolationMethod::CubicLegacy`], [`GridInterpolationMethod::QuinticLegacy`] | Axis by axis as in SciPy; within `B` of mpmath, `2 B` of SciPy and `2 B` of `cubic` / `quintic` |
//! | `method="pchip"` | [`GridInterpolationMethod::Pchip`] | Axis by axis as in SciPy, real values only; within `16 eps G max\|y\|` of mpmath, `G` the growth of the Hermite pieces at the query, and twice that of SciPy |
//! | `RegularGridInterpolator.__call__(xi, nu=nu)` | [`RegularGridInterpolator::evaluate_derivative`] | `slinear`, `cubic` and `quintic`, orders through `k + 1`, within the bounds above with the derivative basis |
//! | `BSpline(t, c, k, extrapolate)`, `BSpline.construct_fast` | [`BSpline::new`] | Validation and error kinds equal on the 6 recorded failures; knots and coefficients stored bit for bit (extra coefficient rows are dropped) |
//! | `BSpline.__call__(x, nu, extrapolate)` | [`BSpline::eval`], [`BSpline::eval_derivative`], [`BSpline::eval_with`] | Bitwise equal to SciPy on every recorded row (values and derivatives through `nu = k`, the three extrapolation modes, real, complex and batched); the bound is `16 eps` times the absolute-value de Boor sum |
//! | `BSpline.derivative(nu)`, `.antiderivative(nu)` | [`BSpline::derivative`], [`BSpline::antiderivative`] | Knots and coefficients bitwise equal on the recorded rows (219 rows), the 13 non-differentiable cases rejected with [`BSplineError::NotDifferentiable`] |
//! | `BSpline.integrate(a, b, extrapolate)` | [`BSpline::integrate`] | Within `16 eps` times the absolute integrand mass on 1320 recorded rows (worst measured: 0.0125 of the bound), including periodic spans of many periods |
//! | `BSpline.design_matrix(x, t, k, extrapolate)` | [`DesignMatrix::new`], [`DesignMatrix::to_csr`], [`DesignMatrix::to_dense`] | The CSR arrays equal SciPy's on 107 recorded rows; the packed form is the primary representation |
//! | `BSpline.basis_element(t, extrapolate)` | [`BSpline::basis_element`] | Knots and coefficients bitwise equal on 18 recorded rows |
//! | `make_interp_spline(x, y, k, t, bc_type, axis, check_finite)` | [`make_interp_spline`], [`InterpBc`], [`SplineEnd`] | Not-a-knot, user knots, clamped, natural, prescribed derivatives and periodic, degrees 0 to 5, real or complex batched `y`: coefficients within `16 eps cond_1(A) \|c\|_1`, values within the same times the absolute basis sum, knots bitwise equal, on 167 recorded runs (worst measured: 0.028 of the bound) |
//! | `make_lsq_spline(x, y, t, k, w, axis, check_finite, method)` | [`make_lsq_spline`], [`LsqMethod`] | `method="norm-eq"` (the default here) and `method="qr"` (SciPy's default). `norm-eq`: coefficients and values within `16 eps (cond_1(N) \|c\|_1 + \|N^-1\|_1 \|A^T W^2 \|y\| \|_1)` of the banded normal equations `N = A^T W^2 A`, degrees 0 to 5, weighted, real or complex batched `y`, `cond_1(N)` up to `5e12`, on 42 recorded fits (worst measured: 0.018 of the bound); the 17 recorded error cases give the same error kind. `qr`: coefficients within `16 eps (cond_2(A) \|c\|_2 + (\|b\|_2 + cond_2(A) \|r\|_2) / sigma_min(A))` of 80-digit mpmath solutions (`A = W B` with `B` the collocation matrix, `b = W y`, `r = b - A c`), and within twice that of SciPy (values: times the basis sum), degrees 0 to 5, weighted, repeated `x`, real or complex batched `y`, `cond_2(A)` up to `8.3e9`, on 66 recorded fits (worst measured: 0.064 of the bound); the 23 recorded error cases include 8 rank-deficient problems that are errors here |
//! | `make_smoothing_spline(x, y, w, lam, axis)` | [`make_smoothing_spline`], [`smoothing_spline_gcv_lambda`] | Fixed `lam`: coefficients within `64 (n eps + s)`, relative to the largest one, of high-precision solutions on 118 recorded cases, with `s` the recorded change under an input change of one unit in the last place (largest relative error `2.2e-12`), for any size of `lam`; agreement with SciPy within the rounding error of SciPy's system, `16 eps cond_1(M) \|c\|_1` times the norm of the map to the B-spline basis, `M = X + lam W^-1 E`. GCV `lam`: 15 fits against the minimizer of the exact criterion, and 11 recorded SciPy fits (5 of them batched) within Brent's tolerance plus the width where SciPy's own criterion varies by less than its rounding noise. Real `y` only; 10 recorded error cases give the same error kind, and 3 fits on which SciPy's GCV search fails succeed |
//! | no counterpart in SciPy | [`ChebyshevSeries`], [`ChebyshevSeriesNd`], [`ChebyshevConfig`], [`ChebyshevReport`], [`chebyshev_lobatto_points`], [`chebyshev_lobatto_weights`] | See below |
//!
//! # Chebyshev approximation
//!
//! SciPy has the Chebyshev polynomials and quadrature rules but no Chebyshev approximation of a function. [`ChebyshevSeries`]
//! follows chebfun instead: the stopping rule, the points, the derivative and integral, and the colleague matrix. [`ChebyshevSeriesNd`]
//! extends fixed-degree interpolation to boxes `[a_1, b_1] x ... x [a_d, b_d]` with a combined value-and-gradient pass
//! ported from `FastChebInterp.jl` (`Jevaluate`). NumPy has some of the operations at a fixed degree:
//!
//! | `numpy.polynomial.chebyshev` | `tsci-interpolate` | Agreement |
//! |---|---|---|
//! | `chebval` | [`ChebyshevSeries::eval`] | Within `8 eps sum (k + 1) \|c_k\|`; a point outside the interval is an error here |
//! | `chebder`, `chebint(lbnd=a)` | [`ChebyshevSeries::derivative`], [`ChebyshevSeries::antiderivative`] | Coefficients within `16 eps sum (k + 1) \|c_k\|` (first derivative) and `8 eps sum \|c_k\|` (integral) |
//! | `chebinterpolate(f, n)` | [`ChebyshevSeries::interpolate`] | Up to aliasing: NumPy samples at the points of the first kind, this crate at those of the second kind |
//! | `chebroots` | [`ChebyshevSeries::complex_roots`], [`ChebyshevSeries::real_roots`] | Not compared; checked against mpmath roots |
//! | `chebval2d`, `chebval3d`, `chebder(..., axis=...)` | [`ChebyshevSeriesNd::eval`], [`ChebyshevSeriesNd::eval_with_gradient`] | Values within `64 eps sum \|c\|` and gradients within `128 eps n_i^2 sum \|c\| / h_i` on recorded 2-D/3-D boxes; a point outside the box is an error |
//!
//! Values, derivatives, integrals, gradients and coefficients are checked against mpmath within bounds computed from
//! the degrees, the size of the coefficients and the rounding of the samples (`tests/data/chebyshev/README.md`).
//!
//! # How a caller learns that the fit did not converge
//!
//! SciPy emits a `RuntimeWarning` and returns the fit. Here [`Aaa::fit`] returns [`AaaError::NotConverged`] (carrying
//! `max_terms`, the last `max |f - r|` and the tolerance); [`Aaa::fit_best_effort`] returns the fit, and
//! [`Aaa::report`]`().converged` is `false`. [`AaaReport`] also holds the number of iterations, the last error, the
//! tolerance and the number of Froissart doublets removed (SciPy: "N Froissart doublets detected"). [`ChebyshevSeries::fit`]
//! and [`ChebyshevSeries::fit_best_effort`] split the same way. Every other warning-free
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
//! - [`RegularGridInterpolator`] and [`interpn`] take f64 axes and f64 or complex values. `values_shape` is explicit and the
//!   values buffer and returned components use row-major order. Query batches have one leading point dimension and are passed
//!   as one coordinate slice per point; SciPy also accepts arbitrary-rank `xi` leading dimensions.
//! - Degree-one `slinear` is computed by the same multilinear corner blend as `linear`, without a spline solve. It requires
//!   at least two finite knots on each axis. `linear` and `nearest` also accept singleton axes and strictly monotone axes
//!   containing infinities; NaN knots are rejected.
//! - `cubic` and `quintic` are solved exactly (above), so `solver` and `solver_args` do not exist, and the method is fixed
//!   at construction (SciPy can also change it per call). `slinear_legacy` and `splinef2d` are not provided.
//! - A NaN coordinate gives NaN with every spline method, and so does an infinite one that `fill_value` does not replace.
//!   SciPy 1.16.3 raises `ValueError` for `pchip` and the legacy methods in two or more dimensions, and its `cubic` and
//!   `quintic` values at an infinite coordinate depend on the data. An overflowing intermediate value of an axis-by-axis
//!   method is [`GridInterpolationError::NonFiniteIntermediate`] (SciPy: `ValueError`), and derivative orders from `k + 2`
//!   give zero (SciPy aborts the process).
//! - AAA and the barycentric interpolators use one scalar type for nodes and values. Use `Complex<f64>` for both when
//!   values are complex.
//! - SciPy's `y` must be one-dimensional for `AAA`. The Floater-Hormann and polynomial interpolators accept trailing batch
//!   axes; Floater-Hormann evaluation gives each batch entry its own limit at infinity (SciPy 1.16.3 sums over the batch axis).
//! - Polynomial `add_xi` recomputes all weights after validation. SciPy 1.16.3 updates prior weights with the wrong sign,
//!   producing incorrect values and derivatives after an append; see `docs/upstream-issues.md`.
//! - [`CubicSpline`] solves SciPy's tridiagonal systems with colmat's partially pivoted tridiagonal LU. A complex right-hand side is
//!   solved as separate real and imaginary columns (the matrix is real). A zero pivot is [`PiecewiseError::SingularSystem`] and an
//!   overflowing knot spacing is [`PiecewiseError::KnotSpacingOverflow`], where SciPy returns NaN or infinity. The
//!   Hermite coefficients come from [`CubicHermiteSpline`], which retains the secant's rounding error on the first and last piece.
//! - Barycentric sample values use the layout `values[node * batch_len + batch]`.
//! - [`BSpline`] and [`make_interp_spline`]: samples are the leading axis and trailing `batch_shape` axes follow, row-major
//!   (`[x, batch...]`, coefficients `[coefficient, batch...]`); there is no `axis` argument and no `check_finite` (non-finite
//!   input is always an error). Collocation systems and the periodic corrections are solved with `colmat`'s banded and dense
//!   LU, not LAPACK `gbsv`, so coefficients agree to the rounding bound above, not bitwise.
//! - The knot interval is found by binary search, as in SciPy's `_find_interval` (the same intervals, including the
//!   treatment of `x == t[n]`). Evaluation with `nu > k` is exactly zero; SciPy is undefined for `nu >= k + 2` (it can abort
//!   the process, `docs/upstream-issues.md`).
//! - `make_interp_spline` requires the last abscissa to lie in the base interval `t[k] ..= t[n]` of user knots (SciPy's test
//!   `x[-1] > t[-k]` is too weak and then writes out of bounds). Fewer than two points are rejected.
//! - Complex periodic interpolation keeps the imaginary part, where SciPy 1.16.3 discards it; the reference is two real SciPy
//!   runs combined. `integrate` accepts complex coefficients (SciPy raises) and returns zero for an interval wholly outside
//!   the base interval with extrapolation disabled, whatever the batch shape.
//! - SciPy's `c` may carry extra trailing rows (FITPACK padding); [`BSpline::new`] keeps only the first `n`. `BSpline.tck`,
//!   `.extrapolate` as a bare bool or `"periodic"` string, `.axis`, `.insert_knot`, `.from_power_basis` and
//!   `.integrate_antiderivative` are not provided.
//! - [`make_lsq_spline`] takes the method as an argument, and [`LsqMethod::default`] is the normal equations, where SciPy's
//!   default is `"qr"`. The normal equations are assembled one knot interval at a time with colmat products (SciPy adds one
//!   point at a time) and factored by colmat's banded Cholesky; `qr` uses colmat's banded QR (adapted from SciPy's
//!   `qr_reduce` and `fpback`). Coefficients agree to the rounding bounds above and not bitwise. A rank-deficient `qr`
//!   problem is [`BSplineError::RankDeficient`], where SciPy returns NaN, infinities or arbitrary coefficients without an
//!   error. Every point must lie in `t[k] ..= t[n]` for every `k`: SciPy tests `x[-1] > t[-k]` (and nothing for `k = 0`),
//!   and its `norm-eq` code then corrupts the heap; fewer than `2 k + 2` knots are an error.
//! - [`make_smoothing_spline`] takes real ordinates (SciPy discards an imaginary part with a `ComplexWarning`) and a scalar
//!   `lam` (SciPy also accepts one per batch entry; the GCV choice is per batch entry here too and available as
//!   [`smoothing_spline_gcv_lambda`]). The fit and the GCV criterion do not use SciPy's pentadiagonal system, which loses
//!   about `eps lam / (w h^3)` of the result, and more on a strongly nonuniform `x`, without an error: the optimality
//!   conditions are solved as a first-order banded system by colmat's banded LU, and the trace comes from a forward and a
//!   backward recursion. Results therefore differ from SciPy's where SciPy's are inaccurate: a large `lam` gives the
//!   least-squares line (SciPy's result tends to zero), and the GCV search can find the minimizer where SciPy's stops at
//!   rounding noise or raises `ValueError` or `LinAlgError` (`docs/upstream-issues.md`). The minimizer is `tsci-optimize`'s
//!   bounded Brent method, SciPy's `_minimize_scalar_bounded` with the same interval `(0, n)`, `xatol = 1e-5` and
//!   `maxiter = 500`; a non-finite criterion value ends the search with [`BSplineError::GcvNotConverged`] (SciPy's minimizer
//!   continues). `lam` must be finite, and a weight vector of the wrong length is an error (SciPy fails with a
//!   broadcasting error).
//! - [`DesignMatrix`] is held packed (`k + 1` values per row and a first-column offset), which is SciPy's `data_matrix`;
//!   `to_csr` and `to_dense` produce the other layouts. There is no SciPy sparse type here.

#[cfg(test)]
extern crate self as tsci_interpolate;

mod aaa;
mod barycentric;
mod bspline;
mod chebyshev;
mod extrapolation;
mod floater_hormann;
mod interpolation;
mod linalg;
mod piecewise;
mod polynomial;
mod regular_grid;
mod scalar;

pub use aaa::{Aaa, AaaConfig, AaaError, AaaReport};
pub use barycentric::{BarycentricError, BarycentricRational};
pub use bspline::{
    make_interp_spline, make_lsq_spline, make_smoothing_spline, smoothing_spline_gcv_lambda,
    BSpline, BSplineError, DesignMatrix, InterpBc, LsqMethod, SplineEnd,
};
pub use chebyshev::{
    chebyshev_lobatto_points, chebyshev_lobatto_weights, ChebyshevConfig, ChebyshevError,
    ChebyshevReport, ChebyshevSeries, ChebyshevSeriesNd,
};
pub use floater_hormann::FloaterHormannInterpolator;
pub use interpolation::InterpolationError;
pub use linalg::LinalgError;
pub use piecewise::{
    pchip_interpolate, pchip_interpolate_batched, Akima1DInterpolator, AkimaMethod, BcType,
    BoundaryCondition, CubicHermiteSpline, CubicSpline, Extrapolate, PPoly, PchipInterpolator,
    PiecewiseError,
};
pub use polynomial::{barycentric_interpolate, BarycentricInterpolator};
pub use regular_grid::{
    interpn, GridInterpolationError, GridInterpolationMethod, GridInterpolationOptions,
    RegularGridInterpolator,
};
pub use scalar::{c64, Complex, Scalar};
