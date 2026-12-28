### Fixed

- `tsci-specials`: `cotdg` next to 0 and to multiples of 180°, and `tandg` next to odd multiples of
  90°, are accurate in `f64`. They lost digits as the distance to the pole fell (relative error up
  to 0.4), and `cotdg(x)` was infinite for `0 < |x| < 1e-14` (#28).
