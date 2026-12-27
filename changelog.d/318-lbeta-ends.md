### Fixed

- `tsci-specials`, `f64`: `lbeta` and `beta` with `a + b` beyond 171.62 lost
  digits to cancellation when one argument is much larger than the other
  (`lbeta(1e3, 9e8)` off by 1.1e-10, as SciPy), lost all digits for some large
  negative arguments or where `a + b` rounds next to a pole, and were `+inf`
  where only a gamma value left the range (`lbeta(1.65e-230, -171.5)` is
  529.09). (#318)
- `tsci-specials`, `f64`: `binom` changes where `beta` does (`binom(1e5, 60.5)`
  was off by 2e-10); there it now also corrects the rounding of `1 + n - k` and
  `1 + k`. (#318)
- `tsci-specials`, `f64`: `poch` where the product of its recurrence or its last
  factor leaves the range: `poch(1.09e-114, 177.5)` was `+inf` and is
  2.868e207; subnormal `a` lost digits. (#318)
- `tsci-specials`: `poch` at a pole of `Γ(a + m)` whose recurrence product
  leaves the range is `+inf` (`poch(-391.5, -391.5)` was 0 in `Df64`). (#318)
- `tsci-specials`: `elliprd` with arguments near `f64::MAX` or too far apart to
  be scaled together (`elliprd(1e308, 1e308, 0.5)` was `+inf`, now 4.24e-308),
  and `elliprg` with extreme arguments of a wide spread (`elliprg(0.5, 1e308,
  1e308)` was NaN, now 7.85e153). `f64` and `Df64`. (#318)
- `tsci-specials`, `f64`: `elliprd` with a value near the bottom of the range
  lost terms to overflow and was finite but wrong (2.03e-308 for 3.58e-308).
  (#318)
- `tsci-specials`, `Df64`: `beta` with a subnormal value returned 0. (#318)
