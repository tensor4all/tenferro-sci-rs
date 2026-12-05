### Fixed

- `tsci-specials`: six numerical defects. `diric` forms the phase product
  exactly and no longer overflows it (`diric(1e308, 8) = 0.12235581891988938`);
  `kl_div` no longer overflows `x ln(x/y)` before subtracting
  (`kl_div(1e308, 1e307) = 1.4025850929940457e308`); `pseudo_huber` no longer
  underflows its ratio (`pseudo_huber(1e308, 1e-100) = 5e-201`); signed
  `logsumexp_with_sign` keeps weights out of the rounded exponent and sums with
  an unbounded exponent, so `[1e16, 1e16]` with weights `[1, -2]` gives
  `(1e16, -1)` and a survivor of cancellation is kept; `polygamma` sums the
  reflected difference around a negative half-integer from its Taylor series
  (`5e-13` at `-0.5` and its neighbours); `roots_gegenbauer` keeps a small
  nonzero `alpha` in the first off-diagonal (`sqrt(1/(2(1+alpha)))`); for
  `k >= 2` the formula still drops `2 alpha` below the ulp of `k - 1`, which is
  harmless because the effect on the nodes is O(alpha) (`alpha = 1e-20`, `n = 6`
  agrees with `roots_chebyt(6)` to rounding).
