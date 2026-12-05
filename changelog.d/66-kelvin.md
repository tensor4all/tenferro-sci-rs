### Added

- `tsci-specials`: the real Kelvin functions `ber`, `bei`, `ker`, `kei` and their
  derivatives `berp`, `beip`, `kerp`, `keip`, for `f64` (xsf's `klvna`) and
  `Df64` (series, trapezoidal integrals and Hankel expansions from the DLMF,
  within `8 ε (1 + |x|)` of the modulus of each pair, `ε = 2^-106`, outside
  the underflow-limited range; subnormal results and subnormal low words lose
  relative precision). For the first kind, `f64` preserves finite values after
  the exponential overflows at `|x| ≈ 1003.78`, until each function overflows
  around `|x| ≈ 1010`. Above `f64::MAX / (2 pi)` it returns `±inf`, not xsf's
  NaN. It also avoids rounding in `log(x/2)` for subnormal `x`, and `keip`
  keeps the term `x/4` that xsf loses once `x^2/4` is subnormal (`x < 2.98e-154`);
  the second kind is `0` at `+inf` (xsf: NaN). (#66)
