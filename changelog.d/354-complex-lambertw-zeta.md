### Fixed

- `tsci-specials`: `complex::lambertw` is accurate next to the branch point `-1/e` in `f64` and
  `Df64`. It returned NaN at the `f64` nearest `-1/e` for `k = 0` and `-1`, and was off by up to
  1e-8 (`f64`) around it (#354).
- `tsci-specials`: `complex::riemann_zeta` is accurate for `34 < |Im z| <= 50` (it was off by up to
  2e-8), next to `z = 1 + 2πik/ln 2` and the points `2πik/ln 2` (wrong in every digit, for example
  at `1+9.064720283654388i`), and next to the pole `z = 1`. `Df64` uses the same kernel (#354).
- `tsci-specials`: `complex::riemann_zeta` returns NaN for an infinite imaginary part and where
  `Im z ln n` overflows. For `Re z < 50` it could run forever (#354).
