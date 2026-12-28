`tsci-specials`: fix `lqn` in `f64` for `abs(x) > 1`. Low degrees no longer become 0 or lose digits when `Q_n`
underflows (`lqn(600, 2.5)` gave `Q_0 = 0` instead of 0.42365), and large degrees with `1 < abs(x) <= 1.021` no longer
lose accuracy. An infinite argument gives the limit 0 instead of NaN. For `abs(x)` beyond about 1e150,
`lqn` (`Df64`) and `lqmn` (both types) return the values instead of NaN.
