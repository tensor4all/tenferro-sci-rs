### Added

- `tsci-specials`: complex zeros of the error function and of the Fresnel integrals, `erf_zeros`,
  `fresnel_zeros`, `fresnelc_zeros` and `fresnels_zeros`, in `f64`. SciPy 1.16.3 returns NaN from the
  77th zero of `erf` and the 332nd of `C` and `S` on; these are checked up to the 100000th.
