# Reference data for `ChebyshevSeries`

SciPy has no Chebyshev approximation of a function, so the references are mpmath values and, for the operations NumPy
has, recorded `numpy.polynomial.chebyshev` results. `uv run scripts/gen_interpolate_chebyshev_reference.py` writes the
files; with `--check` it regenerates and compares them (mpmath cells exactly, NumPy cells to `1e-14` of the largest entry
of the vector). The inline metadata pins Python 3.12, NumPy 2.3.5 and mpmath 1.3.0, and each file records its date.

- `functions.csv`: ten functions with closed-form derivatives and antiderivatives, on `[-1, 1]` and on shifted, very long
  (`[-1e300, 1e300]`) and very short (`[0, 2^-1000]`, `[1, 1 + 2^-30]`) intervals. `grid_coef` holds the coefficients of the
  interpolant of degree `grid_degree`, aliasing included; `coef` those of the function, down to `1e-22` of the largest.
  `f`, `df` and `int` are the function, its derivative and its integral from `a` at the points `x`.
- `roots.csv`: every root of three functions on an interval.
- `numpy.csv`: `chebval`, `chebder`, `chebint` and `chebinterpolate`.
- `nd_functions.csv`: seven 2-D and 3-D separable and non-separable functions (real, complex, degree 0/1 axes, and mixed
  extreme intervals such as `[-1e300, 1e300] x [0, 2^-1000]` and `[1, 1 + 2^-30] x [100, 110]`), with exact Lobatto
  interpolant coefficients (`grid_coef`), fine-grid truncation/aliasing tail sums (`tail_val`, `tail_grad`), and values and
  gradients at corners, faces and interior points.
- `nd_numpy.csv`: `numpy.polynomial.chebyshev` `chebval2d`, `chebval3d`, and `chebder` along each axis.

Every mpmath value is computed with 50 and with 75 digits, and the two must agree to `1e-35`.

## Tolerances

`tests/chebyshev_reference.rs` computes each bound from the problem. With `eps = 2^-52`, `V` and `D` the largest `|f|` and
`|f'|` at the reference points, `M = max(|a|, |b|)`, `h = (b - a)/2`, and `n` the degree of the grid:

- **A sample** is off by `s = eps (2 V + 5 D M)`: rounding in `f`, and in its argument and the node.
- **A coefficient** is off by `C = (2 sqrt(n + 1) + 2) eps V + 2 s`: rounding errors in the product grow like the square root
  of its length (a probabilistic bound), and `|c_k| <= 2 max |v|`.
- **A value** of a series of degree `d` is off by twice the sum of the `|c_k|` above `d` (truncation and aliasing), plus
  `2 sqrt(d + 1) C`, plus Clenshaw's rounding `4 eps sum |c_k| min(k + 1, 1/sqrt(1 - t^2))`, plus the rounding of the scaled
  variable, `4 eps max(M/h, 1) sum |c_k| |T_k'(t)|`.
- **The derivative** has the same terms with `|T_k'| <= min(k^2, k/sqrt(1 - t^2))` and `|T_k''|`, divided by `h`; **the
  antiderivative and the integral** have them integrated, times `2 h`.

These are bounds and not estimates of the typical error: on the recorded cases the largest error of an adaptive fit is
about 1% of its bound. `D M` makes the error large on a short interval far from zero. On `[1, 1 + 2^-30]` it is about
`1e-6`, because neighbouring `f64` numbers are `2^-22` of the interval apart; that case is fitted with tolerance `1e-8`.

For `ChebyshevSeriesNd` (`tests/chebyshev_nd_reference.rs`), with axis half-widths `h_i = (b_i - a_i) / 2`, scales
`M_i = max(|a_i|, |b_i|)`, and `D_i = max |df/dx_i|`:

- **A sample** is off by `s = eps (2 V + 5 sum_i D_i M_i)`.
- **A multi-dimensional coefficient** transforms axis `0..d` in sequence, each step with `|W|_inf <= 2` and scale
  `V_next <= 2 V_cur`, giving `C_d` recursively from `C_0 = s` via
  `C_{i+1} = (2 sqrt(n_i + 1) + 2) eps 2^i V + 2 C_i`.
- **A value** is off by `2 tail_val` (truncation and aliasing) plus `2 prod_i sqrt(n_i + 1) C_d` plus multi-axis Clenshaw
  rounding `4 eps sum_i (n_i + 1) sum |c_k|` plus coordinate rounding `4 eps sum_i max(M_i / h_i, 1) sum |c_k| k_i^2`.
- **The gradient component along axis `i`** has `2 tail_grad[i] / h_i` plus coefficient propagation
  `(2 prod_j sqrt(n_j + 1)) n_i^2 C_d / h_i` plus Clenshaw derivative rounding and coordinate rounding divided by `h_i`.

A root is compared within the error of a value divided by the slope there. NumPy's results are compared within the rounding
of both sides; `chebinterpolate` uses the points of the first kind, so there the aliasing of both grids is added.
`wrong_results_are_rejected` (1D) and `wrong_nd_results_are_rejected` (ND) apply the same checks to wrong weights, shifted
nodes, exchanged axes/components, unscaled gradients, swapped coefficients, and truncated tails, and require each to fail.
