### Fixed

- `tsci-specials`: `zeta(s, q)` for an odd `s` and a negative `q` at or near a
  half-integer, where the terms cancel: `zeta(31, -177.5)` was `1.39e-7` (true
  `1.0227e-69`) and `zeta(13, -53.5)` had the wrong sign. The terms are now
  summed in pairs about zero. `f64` and `Df64`. (#318)
- `tsci-specials`: `zeta(s, q)` for `q < 0` and a large integer `s` is no
  longer NaN, or infinite with the wrong sign (`Df64`), where the terms next to
  zero overflow: `zeta(2001, -1000.5)` is 0, `zeta(2001, -10.65)` is `+inf`.
  (#318)
- `tsci-specials`, `f64`: `zeta(inf, q)` for a negative `q` below about `-2^31`
  returns `+inf` instead of looping over `abs(q)` terms until an integer
  counter overflows. (#318)
