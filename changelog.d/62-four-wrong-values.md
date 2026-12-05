### Fixed

- `tsci-specials`: four xsf-port cases that returned `0`, `-0` or NaN where the
  true value is representable. `gamma`/`rgamma` dropped subnormal reciprocals
  at the overflow boundary (`rgamma(172) = 8.06e-310`, `gamma(-171.5) =
  1.93e-310`), and `beta` follows (`beta(-171.5, 1) = -5.83e-3`); `ellipj`
  uses the closed forms at `m = 1` for every finite `u` (`ellipj(400, 1)`:
  `cn = dn = 3.83e-174`) and the AGM for `m` close to 1 instead of the invalid
  `1 - m` expansion; `sindg`/`cosdg`/`tandg`/`cotdg` reduce every finite
  argument exactly modulo 360° instead of returning 0 past `1e14`
  (`cosdg(1e20) = 0.17364817766693036`). `f64` and `Df64`. (#62)
