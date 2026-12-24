### Fixed

- `tsci-specials`: complex error-function family at inputs with an infinite or
  NaN component now returns SciPy 1.16.3's values for `f64` and `Df64`, signs
  of zero included. `f64` returned `(NaN, NaN)` in `erfcx(x, +-inf)` for `x < 0`,
  `wofz(+-inf, y)` for `y < 0`, and `dawsn` with one infinite component and the
  other finite and nonzero, because its complex exponential did not follow
  `std::exp` there. `Df64` now uses the `f64` special values for non-finite
  input. Finite `Df64` results are unchanged. Some `f64` inputs with a
  component near `f64::MAX`, where `-z^2` overflows, return a value instead of
  `(NaN, NaN)`; other finite `f64` results are unchanged.
- `tsci-specials`: `Df64` complex `expm1` (and the complex exponential behind
  it) no longer returns an infinite component for `800 < Re(z) <= 1500` where
  the true component is finite, as in `expm1(1420, -5e-324)`. (#17)
