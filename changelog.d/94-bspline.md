Add `BSpline` (construction and validation, evaluation with derivative order and per-call extrapolation, `derivative`,
`antiderivative`, `integrate` including periodic, `basis_element`), `DesignMatrix` (SciPy's `BSpline.design_matrix`, packed or
CSR or dense) and `make_interp_spline` with `InterpBc` and `SplineEnd`: degrees 0 and 1, not-a-knot, user knots, clamped,
natural and prescribed derivative conditions at either end, and periodic, for real or complex batched ordinates. The
collocation systems are solved by `colmat`'s banded LU (and its dense LU for the periodic corrections), and validated against
recorded SciPy 1.16.3 runs.

Add `make_lsq_spline` (weighted least squares on given knots, real or complex batched ordinates, by
`LsqMethod::NormalEquations`, the default, or by `LsqMethod::Qr`, SciPy's default, through `colmat`'s banded QR; `Qr` accepts
repeated abscissae and reports a rank-deficient fit as an error; the enum is non-exhaustive) and `make_smoothing_spline` with
`smoothing_spline_gcv_lambda` (the penalized cubic smoothing spline, for a given `lam` or the generalized cross-validation
choice by `tsci-optimize`'s bounded minimizer). `tsci-interpolate` now depends on `tsci-optimize`. Both are validated
against recorded SciPy 1.16.3 runs, and `make_smoothing_spline` also against high-precision solutions: it solves a different
system than SciPy and stays accurate for a large `lam` and for nearly coincident abscissae, where SciPy returns a wrong fit
without a warning. `make_lsq_spline` rejects points outside the base interval for every degree, where
SciPy's compiled code corrupts the heap.
