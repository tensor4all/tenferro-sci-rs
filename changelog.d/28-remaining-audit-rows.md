### Changed

- `tsci-specials`: `ellipkinc(phi, 1)` is odd in `phi`: `-inf` for
  `phi <= -pi/2`, where xsf and SciPy give `+inf`. `f64` and `Df64`. (#28)
- `tsci-specials`: `digammainv(y)` below about `-1.34e154` returns the value,
  about `-1/y`, instead of NaN (xsf and SciPy: NaN). `f64` and `Df64`. (#28)

### Fixed

- `tsci-specials`, `Df64`: `ellipj` with a phase from `2^30` on (wrong sign at
  `u = 4e9`, a panic at `u = 1e15`); `gamma` and `digamma` of `abs(x) < 2^-1000`;
  `digamma`, `lbeta` and `poch` with arguments near `f64::MAX`; `poch` whose
  running product leaves the range; `zeta(s, q)` with a subnormal value;
  `stirling2` next to overflow; `gen_harmonic` next to overflow; `elliprc`,
  `elliprf` and `elliprd` with arguments near `f64::MAX` and widely spread. (#28)
- `tsci-specials`, `f64`: `ellipj` with `abs(m) < 1e-9` and a large `m u`;
  `digamma` next to the negative poles; `stirling2` next to overflow (`+inf`
  for `S(223, 73)`); `binom(n, k)` with `n - k + 1` next to a negative integer;
  `zeta` next to its trivial zeros; `gen_harmonic` sums of more than 128 terms
  (compensated); `ellipkinc` near an odd multiple of `pi/2` with `m` near 1;
  `elliprc(x, y)` with `y < 0` and `x / (x - y)` below the normal range. (#28)
- `tsci-specials`: `zeta(s, q)` with `q <= -1024` takes a bounded number of
  terms instead of a loop of length `abs(q)` (tens of seconds and an integer
  overflow at `q = -1e12`). `f64` and `Df64`. (#28)
- `tsci-specials` tests: a zero or subnormal reference is compared in units of
  `2^-1074` with its sign; before, any result up to the smallest normal number
  passed. (#28)
- `tsci-specials`: `Df64` `digamma` of tiny negative arguments, `beta`,
  `lbeta` and `binom` where a gamma value nears the underflow range, and `zeta`
  far below zero with overflowing powers (NaN for a large odd `s` at a
  half-integer); `f64` `lbeta` of two arguments above `1e10` and `ellipj` `dn`
  at amplitudes above 1000. (#28)
- `tsci-specials`, `Df64`: `zeta(s, q)` for an odd `s` and a small negative `q`
  whose first term overflows returns `-inf`, not `+inf` or NaN. (#28)
- `tsci-specials`, `Df64`: `beta(a, b)` returns 0, not NaN, where `a + b` is a
  pole of `gamma` and an argument is beyond 170 in magnitude. (#28)
- `tsci-specials`, `Df64`: `beta`, `lbeta` and `binom` for arguments up to 170
  in magnitude keep full accuracy where `a + b` is next to a pole of `gamma`
  and where the value nears the underflow range. (#28)
- `tsci-specials`, `Df64`: `zeta(s, q)` with an integer `s >= 1e9` and a
  negative non-integer `q` returns `+-inf` or 0 instead of NaN. (#28)
- `tsci-specials`, `Df64`: `poch`, and with it `binom`, keeps its digits where
  `a` or `a + m` is within `1e-20` of a pole of `gamma`; `lgamma`, `lbeta` and
  `beta` at negative arguments at a subnormal distance from an integer. (#28)

