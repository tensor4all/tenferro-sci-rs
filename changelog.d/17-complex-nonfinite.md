### Fixed

- `tsci-specials`: complex error-function family at inputs with an infinite or
  NaN component now returns SciPy 1.16.3's values for `f64` and `Df64`, signs
  of zero included. `f64` returned `(NaN, NaN)` in `erfcx(x, +-inf)` for `x < 0`,
  `wofz(+-inf, y)` for `y < 0`, and `dawsn` with one infinite component and the
  other finite and nonzero, because its complex exponential did not follow
  `std::exp` there. `Df64` now uses the `f64` special values for non-finite
  input. Finite `Df64` results are unchanged. (#17)
