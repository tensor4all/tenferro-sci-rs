### Added

- `tsci-specials`: `modstruve(v, x)`, SciPy's name for `struve::struve_l`, `f64` only. (#102)

### Fixed

- `tsci-specials`: `struve::struve_h` and `struve::struve_l` no longer return NaN or a wrong
  infinity at large orders and at `x = 0` for orders below -1, and `struve_l` keeps its accuracy
  at large negative orders (`few_special_functions` 0.2.3). At `x = 0` and order -3/2, -5/2, ...
  they now return the limit 0. (#13)
