### Fixed

- `tsci-specials`: `complex::dawsn` no longer loses relative accuracy in the imaginary component next to the real axis. For `|x| >= 18`, the `f64` path evaluates the real-axis derivative with a Padé approximation to its asymptotic series instead of subtracting nearly equal values (`#380`).
