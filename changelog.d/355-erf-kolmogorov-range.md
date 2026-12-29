### Fixed

- `tsci-specials`: the complex `erf`, `erfc`, `erfi`, `erfcx`, `wofz` and `dawsn` return a finite
  component wherever its value is finite. Next to the overflow boundary it was infinite when the
  exponential alone, or the other component, overflowed (`erf(26.65i)` in `f64`; `dawsn(2+26.75i)`
  also in `Df64`). `erf` and `erfi` in `f64` no longer return NaN next to the imaginary (real) axis
  for `|z| >= 1e154`. `wofz`, `erfcx` and `dawsn` keep their digits next to that axis where the
  distance to it is subnormal (#355).
- `tsci-specials`: the same functions are right for any phase `2 x y`. In `f64` a component was off by
  `2 x y ε` of the other, so from about `1e16` it was arbitrary (`wofz(10000000001-10000000001i)`), and in both types
  the result was NaN where `2 x y` overflows. `wofz`, `erfcx` and `dawsn` in `Df64` no longer lose the
  smaller component for `|z| > 1e150` (#355).
- `tsci-specials`: `kolmogp`, `kolmogc`, `kolmogorov` and `smirnovp` return subnormal results
  instead of 0 in `f64`, to a few units of `2^-1074` (#355).
