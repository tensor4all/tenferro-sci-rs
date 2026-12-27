### Added

- `tsci-specials` adds the complex zeros of `Y_0`, `Y_1` and `Y_1'`: `y0_complex_zeros`,
  `y1_complex_zeros` and `y1p_complex_zeros`, in `f64` (SciPy's `y0_zeros`, `y1_zeros` and
  `y1p_zeros` with `complex=True`), each with the values at the zeros. SciPy 1.16.3 returns
  `Y_0'` with the wrong sign; here it is right.
