### Fixed

- `tsci-specials`: `hyp2f1(a, b, c, x)` with `c` a negative integer and a
  polynomial that ends at or before its pole (`a` or `b` a non-positive
  integer at or above `c`) is the terminated sum in both types. `f64` took
  xsf's Cephes value there, which is often not that sum and not symmetric in
  `a` and `b`: `hyp2f1(-10, 10, -10, -1)` was `2^-10`, it is `60172` (as with
  `a` and `b` swapped); `hyp2f1(-6, -6, -6, 0.95)` was NaN. `f64` now sums the
  polynomial in two words, `Df64` in `x` or `1 - x`, whichever cancels less
  (`Df64` `hyp2f1(-5, 1, -5, -1)` was `0.5`, it is `0`). On a grid of 7,200
  such points both types are within their a priori bounds (before: 1,102
  `f64` values off by more than `1e-12` relative, 41 of them NaN, and 154
  `Df64` values beyond the bound). (#158)
