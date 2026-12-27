`tsci-optimize`: the damped solve of the Levenberg-Marquardt solver (`least_squares` with `lm`, `leastsq`, `root`
with `lm`, `curve_fit` with `lm`) no longer loses accuracy when the damping is much larger than `R`, as with a
small `factor`. Steps of other runs change in their last bits, so runs that end on a tolerance boundary or at
rounding noise can report a different call count or status.
A fit that stops on a tolerance boundary, such as the noisy quadratic fit, has no fixed status or call count: they
depend on the CPU's vector width and on the last bit of the data, as SciPy's do.
