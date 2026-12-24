### Added

- `tsci-specials`: the integrals of the Bessel functions of order 0, `itj0y0`,
  `it2j0y0`, `iti0k0` and `it2i0k0`, and of the Airy functions, `itairy`, with
  SciPy's argument order and tuples, for real arguments in `f64` and `Df64`,
  accurate to `16 ε` for every finite `x`. SciPy 1.16.3 is much less accurate in
  places and returns NaN or sentinel values at infinity; see
  `docs/upstream-issues.md`.
