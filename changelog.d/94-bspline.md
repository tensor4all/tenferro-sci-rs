Add `BSpline` (construction and validation, evaluation with derivative order and per-call extrapolation, `derivative`,
`antiderivative`, `integrate` including periodic, `basis_element`), `DesignMatrix` (SciPy's `BSpline.design_matrix`, packed or
CSR or dense) and `make_interp_spline` with `InterpBc` and `SplineEnd`: degrees 0 and 1, not-a-knot, user knots, clamped,
natural and prescribed derivative conditions at either end, and periodic, for real or complex batched ordinates. The
collocation systems are solved by `colmat`'s banded LU (and its dense LU for the periodic corrections), and validated against
recorded SciPy 1.16.3 runs.
