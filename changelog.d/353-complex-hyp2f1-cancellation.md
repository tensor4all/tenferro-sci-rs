### Fixed

- `tsci-specials`: `complex::hyp2f1` with parameters above about 5 and `|z|`
  around 1, where every transformation cancels: it is now continued along a
  path in `z` with extended precision. `hyp2f1(9, 15.5, 39.25, 0.75-0.75i)` was
  `1.2e26+2.0e26i` for `-5.70+5.24i`. Where no method keeps the digits
  (some parameters above about 1,000), the result is NaN instead of the
  cancelled sum. Such points take milliseconds, with parameters in the
  thousands up to seconds.
- `tsci-specials`: `complex::hyp2f1` stopped a series before its largest terms
  where a parameter is below about -100, and took an underflowed factor for
  zero: `hyp2f1(-268.75, 17.4375, 2206.5, -3.75-0.625i)` was `2.4e62-2.6e62i`
  for `-14192.4+19834.6i`.
