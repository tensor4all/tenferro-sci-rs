`tsci-specials`: fix `lqmn` in `f64` when `abs(x)` is near `1` (tensor4all/tenferro-sci-rs#372).
For finite `abs(x) >= 0.5`, `f64` `lqmn` delegates to `generic::legendre::lqmn`, eliminating
the forward-recurrence instability on `1 < abs(x) < 1.0001`, the short backward recurrence
on `1.0001 <= abs(x) <= 1.1`, and `1 - x * x` cancellation on both sides of `±1`.
The `0.5 <= abs(x) < 1` branch also uses the `Q_(k-1) - Q_k` difference recurrence in both
`f64` and `Df64`, removing `n^2` error growth near `±1` for large degrees.
