### Added

- `tsci-specials`: the Riccati–Bessel functions `riccati_jn` and `riccati_yn` with their
  derivatives for all orders `0..=n`, in `f64` and `Df64`. Unlike SciPy, `riccati_yn` is defined
  for `x < 0`, and overflow gives infinities instead of `±1e300`. (#102)
