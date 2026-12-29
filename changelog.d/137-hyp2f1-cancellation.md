### Fixed

- `tsci-specials`: real `hyp2f1` in both types where every series, recurrence
  and transformation cancels (large parameters, most often `a` and `b` of
  opposite signs with `x > 0` or of the same sign with `x < 0`): the best form
  is now summed with as many extra bits as it cancels, instead of returning the
  `f64` kernel's value (`hyp2f1(111.5, 20.48, -352.5, -1.123)` was `2.4e55` for
  `22379`). `f64` for `x < -1`, and for a negative `a`, `b` or `c` up to 20, no
  longer uses the Cephes port, which lost up to 10 digits there. Such points
  take longer: tens of microseconds, and milliseconds where hundreds of bits
  cancel.
- `tsci-specials`: real `hyp2f1` in both types for a `c` next to a non-positive
  integer with `a` or `b` near 0, where `c - a` and `c - b` were rounded
  (`f64` `hyp2f1(-1.5e-10, -7e-10, -2.000000000000001, -408923)` was `0.98357`
  for `1.00135`), and for `a` or `b` below about `1e-271`.
- `tsci-specials`: real `hyp2f1` in both types at the ends of the range:
  subnormal `a`, `b` or `c`, `c` below about `1e-75`, parameters of `1e300` and
  overflowing polynomials, where products and quotients of the arguments left
  the range (`f64` `hyp2f1(-2, 1e-323, 3.0675, -1e300)` was 1 for `7.9e275`) or
  `ln Γ(1e300)` left no digits.
