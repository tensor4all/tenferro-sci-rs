# tsci-interpolate

Pure Rust interpolation and rational approximation for `f64` and
`Complex<f64>` data. The crate provides AAA rational approximation with support
selection, evaluation, poles, residues, roots and cleanup operations; the
Floater-Hormann rational interpolator; and polynomial barycentric interpolation
with reusable weights, derivatives, and append or value-update methods.
`colmat` provides its matrix products and linear algebra.

Floater-Hormann samples are filtered for non-finite value rows, sorted by node
(real part, then imaginary part for complex nodes), and deduplicated while
retaining the first surviving sample. Polynomial nodes must be finite and
distinct; custom weights must correspond to those nodes. Values use sample-major
storage with trailing batch entries, `values[node * batch_len + batch]`.
These barycentric APIs use one scalar type for nodes and values.

Cubic Hermite, `CubicSpline` (SciPy's `bc_type` options, with the tridiagonal
solves done by `colmat`), shape-preserving PCHIP, Akima and Makima
interpolators share `PPoly`. PCHIP and Akima follow SciPy's real-ordinate
contract. Cubic Hermite, `CubicSpline` and `PPoly` also support complex values.

`PPoly` stores local power coefficients in row-major `[power, interval,
batch...]` order. Its evaluation, derivatives, continuous antiderivative,
integration and real roots are shared by all local cubic interpolators. General
polynomial roots use the `colmat` eigenvalue backend.

`BSpline` evaluates splines in the B-spline basis by de Boor's recursion (values and derivatives, per-call or
periodic extrapolation) and provides `derivative`, `antiderivative`, `integrate`, `basis_element` and a packed
`DesignMatrix`. `make_interp_spline` builds the interpolating spline of any degree for real or complex batched
ordinates, with not-a-knot, user knots, clamped, natural or prescribed derivative conditions at either end, or periodic
conditions; its banded collocation systems are solved by `colmat`'s banded LU. `make_lsq_spline` fits a weighted
least-squares spline on given knots, by the banded normal equations (`colmat`'s banded Cholesky) or by SciPy's `qr`
method (`colmat`'s banded QR), which keeps about twice as many digits on an ill-conditioned fit and accepts repeated
abscissae; the default is the normal equations, unlike SciPy's. `make_smoothing_spline` builds the penalized cubic
smoothing spline, with the
generalized cross-validation choice of the penalty from `tsci-optimize`'s bounded minimizer. Coefficients are stored
`[coefficient, batch...]` and values `[x, batch...]`, row-major.

Rectilinear-grid interpolation uses `RegularGridInterpolator` and `interpn`
with `linear`, `nearest`, degree-one `slinear`, the tensor-product `cubic` and
`quintic` splines, and the axis-by-axis `pchip`, `cubic_legacy` and
`quintic_legacy` methods; `evaluate_derivative` gives partial derivatives of
`slinear`, `cubic` and `quintic`. AAA uses `colmat` for its linear algebra.
Linear interpolation blends sparse grid corners directly; spline coefficients
come from `colmat`'s banded LU, one axis at a time.

`ChebyshevSeries` approximates a smooth function on an interval `[a, b]`, for real, complex or batched values. `fit` doubles
the grid of Chebyshev points until the coefficients have decayed (chebfun's rule) and cuts the tail; `interpolate` and
`from_values` use a fixed degree. The series gives values, derivatives, the antiderivative, the integral and, for real
series, the roots in the interval. `ChebyshevSeriesNd` provides fixed-degree tensor-product Chebyshev interpolation on a
box `[a_1, b_1] x ... x [a_d, b_d]` with values and gradients in one pass (row-major `[n_1 + 1, ..., n_d + 1, batch...]`).
Three limits to know: the tolerance of `ChebyshevSeries::fit` is not an error bound, a peak narrower than the grid
can be missed (raise `min_degree`), and `real_roots` may return a double root as nothing or as two close roots, depending on
rounding (`complex_roots` always shows both). SciPy has no counterpart.

See the [SciPy mapping table](https://docs.rs/tsci-interpolate/latest/tsci_interpolate/#scipy-mapping)
for the function mapping and documented accuracy bounds. The piecewise fixtures
are checked against SciPy 1.16.3 by `scripts/gen_interpolate_piecewise_reference.py`.

## Grid layout and accuracy

Grid axes use `f64`. The full `values_shape` is supplied explicitly, and the
flat values buffer is row-major (C-order): the leading dimensions match the
grid axes and trailing dimensions hold value components. Evaluation accepts a
slice of coordinate slices, one point per slice, and returns a flat
point-major result whose trailing shape is available from
`RegularGridInterpolator::component_shape`.

Reference tests replay 13 SciPy 1.16.3 cases of the linear, nearest and slinear
methods on 1-D through 4-D grids. Linear
and slinear outputs are checked against SciPy and independent mpmath references
within `2e-13` relative to `max(1, |reference|)`; nearest outputs match exactly
on the recorded grid and midpoint cases. NaN classification is checked
separately. A further 83 cases cover the spline methods and derivatives, with a
bound per output derived from the problem (see
`tests/data/regular_grid/README.md`). SciPy's `cubic` and `quintic` use an
iterative solver and are only approximate; here the collocation system is solved
exactly, so results differ from SciPy's defaults by SciPy's solver error. These
bounds describe the recorded cases, not a uniform guarantee for every input.

## AAA accuracy

Reference tests replay recorded SciPy 1.16.3 runs and check mathematical
properties against closed-form poles and residues. The mapping table states
the tolerances by quantity: for example, finite-point evaluation is checked to
`1e-11`, poles to `1e-6`, and residues and roots to `1e-5`. These bounds apply
to the documented test cases and are not a uniform guarantee for every input.

Coding agents choosing or calling this crate should load the repository's
[downstream-usage skill](../../.agents/skills/tenferro-sci-rs-usage/SKILL.md).
