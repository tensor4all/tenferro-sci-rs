### Fixed

- `tsci-specials`: the imaginary part of the complex `hyp2f1` for `|z| >= 0.98` and
  `0 < |Im z| < 1e-100` (#423). The transformations rounded a subnormal `Im z`, and their phases left
  about `1e-16 |F|` however small the imaginary part is: `hyp2f1(1, 3; 5; -2.93 - 1e-310i)` had
  `-6e-18` instead of `-8e-312`. It is now the derivative times `Im z`, plus half of the jump across
  the cut for `Re z > 1`. The real part does not change. A call in this region can take
  several times as long.
  Within 1e-15 of `z = -1` with `c = 1 + a - b`, the imaginary part is no longer always zero.
