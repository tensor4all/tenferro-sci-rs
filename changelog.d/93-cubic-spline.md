Add `CubicSpline` with `BcType` and `BoundaryCondition`: SciPy's C2 cubic spline for
every `bc_type` (not-a-knot, clamped, natural, periodic and prescribed first or
second derivatives), real or complex batched ordinates and SciPy's small-`n`
special cases, validated against recorded SciPy 1.16.3 runs. The tridiagonal
systems are solved by `colmat`.
