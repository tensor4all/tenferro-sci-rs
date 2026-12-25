`tsci-optimize`: the MINPACK Levenberg-Marquardt solver (`least_squares` with `lm`, `leastsq`, `root` with `lm`,
and `curve_fit` with `lm`) now follows MINPACK in three places. A Jacobian column that becomes zero after the first
Jacobian no longer raises its variable scale to 1. Trial steps retried after a rejected first step can shrink the
initial trust radius. Such runs can take a different path and end with a different `x`, call count and status.
With an explicit `max_nfev`, status 6, 7 or 8 is now reported instead of 5 when both hold (only `leastsq` and
`root` accept the tolerances these need).
