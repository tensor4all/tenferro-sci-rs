`tsci-optimize`: the damped solve of the Levenberg-Marquardt solver (`least_squares` with `lm`, `leastsq`, `root`
with `lm`, `curve_fit` with `lm`) no longer loses accuracy when the damping is much larger than `R`, as with a
small `factor`. Steps of other runs change in their last bits, so runs that end on a tolerance boundary or at
rounding noise can report a different call count or status. The noisy quadratic fit with a finite-difference Jacobian now also
accepts status 2 (`least_squares`), 29 calls and a `2e-6` relative error in `fun[2]` (`leastsq`), because SciPy
itself varies that much when the data change by one ulp.
