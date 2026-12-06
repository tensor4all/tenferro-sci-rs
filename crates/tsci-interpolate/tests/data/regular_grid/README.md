# Regular-grid interpolation reference data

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
