### Added

- `tsci-specials`: spherical Bessel functions `spherical_jn`, `spherical_yn`,
  `spherical_in`, `spherical_kn` of integer order and their derivatives
  `spherical_*_derivative` (SciPy's `derivative=True`) for real arguments of
  either sign, in `f64` and `Df64`. The work is bounded for every order: large
  orders use the crate's Debye and Airy-type expansions, where SciPy runs `n`
  recurrence steps.
