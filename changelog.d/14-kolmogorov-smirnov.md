### Added

- `tsci-specials`: Kolmogorov's limiting distribution `kolmogorov(x)`, its
  complement `kolmogc`, derivative `kolmogp` and inverses `kolmogi`,
  `kolmogci`, and the one-sided Smirnov distribution `smirnov(n, d)` with
  `smirnovc`, `smirnovp`, `smirnovi` and `smirnovci` (SciPy's public and
  private names), `f64` only. Ported from xsf's `cephes/kolmogorov.h`
  (with the qd double-double code it uses, BSD-3-Clause-LBNL). The sample size
  `n` is an `i64`, where SciPy returns NaN above `2^31 - 1`; the port includes
  two xsf fixes that SciPy 1.16.3 lacks (the `x > 0.82` Kolmogorov series and
  an `int` overflow in `smirnovp` for large `n`).
