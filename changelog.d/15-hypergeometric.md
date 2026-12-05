Add `hyp2f1`, `hyp1f1` and `hyperu` (real arguments) for f64 and opt-in Df64.
f64 ports xsf's kernels and routes the regions where they return NaN, an
infinity or a grossly wrong value to new algorithms. The mapping table states
the f64 tolerance of each inaccurate region that keeps xsf, and every region
where Df64 falls back to the f64 kernel. `hyp0f1` is not provided yet. (#15)
