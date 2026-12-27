# Regular-grid interpolation reference data

## Linear, nearest and slinear: `cases.csv`

`cases.csv` contains 13 deterministic cases for `RegularGridInterpolator` and
`interpn`, generated with SciPy 1.16.3 (`scipy/interpolate/_rgi.py` and
`_rgi_cython.pyx`, commit
`b9105ccc2237f57acb1060202cd77f6dd264fb34`) and NumPy 2.3.5. The generator is
[`scripts/gen_interpolate_regular_grid_reference.py`](../../../../../scripts/gen_interpolate_regular_grid_reference.py);
run `uv run scripts/gen_interpolate_regular_grid_reference.py --check` from the
repository root to verify the committed rows.

Each row stores the input axes, full values shape, flat C-order values, a batch
of query points, SciPy outputs and an independent mathematical reference. The
mathematical reference uses mpmath 1.3.0 at 192 and 384 bits and generation
fails unless both precisions round to the same binary64 output. The cases cover
one through four interpolation dimensions, ascending and descending axes,
trailing value components, grid lines, linear extrapolation, explicit NaN fill,
nearest midpoint ties, singleton axes, and mixed finite, infinite and NaN
queries. The generation date and library versions are in the CSV header.

The SciPy comparisons use relative error against `max(1, |reference|)` with a
`2e-13` bound. The mpmath comparisons use the same bound after correctly rounded
conversion to binary64. NaNs are checked by classification.

## Spline methods and derivatives: `spline.csv`

`spline.csv` holds 83 cases of `cubic`, `quintic`, `pchip`, `cubic_legacy`,
`quintic_legacy` and of the derivatives of `slinear`, `cubic` and `quintic`,
written by the same script (SciPy 1.16.3, NumPy 2.3.5, mpmath 1.3.0; date in the
header). Several are modelled on `scipy/interpolate/tests/test_rgi.py`. The data
cover 1-D to 4-D grids, uneven and ratio-100 spacing, descending axes,
extrapolation, `fill_value`, NaN queries, batched and complex values, and
derivative orders through `k + 1`. Data are explicit constants or come from
`random.Random` with fixed seeds.

Complex outputs are interleaved real and imaginary parts.

**SciPy's default `cubic` and `quintic` are not exact.** SciPy 1.16.3 computes
their coefficients with `scipy.sparse.linalg.gcrotmk`. `make_ndbspl` passes
`atol=1e-6` and leaves gcrotmk's default `rtol=1e-5`, so each right-hand side
`b` (the values of one component) is solved only to
`||b - A c||_2 <= max(1e-6, 1e-5 ||b||_2)`. A difference from those results is
SciPy's solver error, not a bias of this crate.

| Column | Source | Used for | Bound per output |
|---|---|---|---|
| `mpmath` | exact tensor-product spline, or recursive PCHIP, at 192 and 384 bits (both must round to the same binary64) | every case | `rounding` |
| `scipy` | `cubic`, `quintic`, `slinear`: SciPy with `solver=scipy.sparse.linalg.spsolve`; `pchip` and `*_legacy`: SciPy as is (they solve directly) | every case | `2 * rounding` (two computed values) |
| `scipy_default` | SciPy's default solver, `gcrotmk` | `cubic`, `quintic`, `slinear` cases | `default_bound` |

`cubic` against `cubic_legacy`, and `quintic` against `quintic_legacy`, are
compared within `2 * rounding`.

The bounds are computed by the generator from the problem, before and without
any result of the Rust code:

- `rounding`: with the value written as `w^T c`, `A c = y`, a componentwise
  backward error of `A` changes it by at most `g eps |A^-T w|^T |A| |c|`
  (B-spline collocation matrices are totally positive, so elimination without or
  with little pivoting is componentwise backward stable). On a tensor grid there
  is one such error per axis, giving
  `16 eps N sum |c| prod_d (|A_d|^T |A_d^-T w_d|)`. For `pchip`, which solves
  nothing, it is `16 eps max|y| prod_d 8 max(1, |s_d|)^3 h_d / h_min,d`, with `s_d` the
  local coordinate of the query in its interval of width `h_d`: every term of the
  power-basis piece is below the product.
- `default_bound`: `|w^T (c - c_gcrotmk)| = |(A^-T w)^T r|`, which is at most
  `prod_d ||A_d^-T w_d||_2 * max(1e-6, 1e-5 ||b||_2)` for the residual `r` that
  gcrotmk accepts, plus `2 * rounding`.

A zero bound (fill values, NaN, derivatives that vanish identically) means exact
equality. The generator also verifies that SciPy's own values satisfy these
bounds. The largest fractions used at generation time are 0.07 (direct solve)
and 0.57 (gcrotmk).

`--check` requires every column to match exactly, except SciPy's two, which may
differ between hosts by at most twice their own bound.
