Add `hyp2f1`, `hyp1f1` and `hyperu` (real arguments) for f64 and opt-in Df64.
`hyp1f1`, `hyperu`, and `hyp2f1` with a parameter above 20 in magnitude use
precision-adaptive algorithms in both types. The rest of f64 `hyp2f1` ports
xsf's kernel and routes the regions where it returns NaN, an infinity or a
grossly wrong value to those algorithms. The mapping table states the f64
tolerance of each inaccurate `hyp2f1` region, the large-parameter `hyp2f1`
region that is still inaccurate, and every region where Df64 falls back to the
f64 kernel. `hyp0f1` is not provided yet. (#15)
