Add `hyp2f1`, `hyp1f1` and `hyperu` (real arguments) for f64 and opt-in Df64.
`hyp1f1`, `hyperu`, and `hyp2f1` with a parameter above 20 in magnitude use
precision-adaptive algorithms in both types. The rest of f64 `hyp2f1` ports
xsf's kernel and routes the regions where it returns NaN, an infinity or a
grossly wrong value to those algorithms (`0.9 < x < 1`, a non-finite value, and
`c` next to 0 among them). The mapping table states the f64
tolerance of each inaccurate `hyp2f1` region, the large-parameter `hyp2f1`
points where no algorithm passes its check (0.25% of random points with
parameters up to 1e3 in f64, 0.18% in Df64), and every region where Df64 falls
back to the f64 kernel. `hyp0f1` is not provided yet. (#15)
