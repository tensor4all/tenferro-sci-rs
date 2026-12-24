### Added

- `tsci-specials`: the integrals of the Struve functions of order 0,
  `itstruve0` (`∫_0^x H_0`), `it2struve0` (`∫_x^∞ H_0(t)/t`) and `itmodstruve0`
  (`∫_0^x L_0`), for real arguments in `f64` and `Df64`, accurate for every `x`.
  SciPy 1.16.3's `itstruve0` is wrong for `|x| > 30`, and its `it2struve0`
  keeps about 7 digits for `x > 24`.
