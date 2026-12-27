### Added

- `tsci-specials`: `Df64` versions of `kolmogorov`, `kolmogc`, `kolmogp`,
  `kolmogi`, `kolmogci`, `smirnov`, `smirnovc`, `smirnovp`, `smirnovi` and
  `smirnovci`, written from the mathematics in double-double arithmetic. The
  functions are now generic over `Real`; `f64` results are unchanged. `Df64`
  `smirnov` has no approximation above `n = 10^6`: long sums are taken by
  Gregory's formula and quadrature, and
  `smirnovc` at large `n` by an integral over a steepest-descent path.
