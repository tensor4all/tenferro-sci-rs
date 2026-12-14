Add `curve_fit` and `curve_fit_with_jacobian` to `tsci-optimize`: unconstrained
nonlinear curve fitting on top of `least_squares` (`method="lm"`) with
SVD-based parameter covariance `pcov = V Σ⁻² Vᵀ` (SciPy singular-value cut-off,
`absolute_sigma`, `+inf` for rank-deficient or zero-dof relative covariance, and
`0.0` for exact zero-residual fits), scalar/1-D/2-D Cholesky-whitened `sigma`,
and `NanPolicy::{Raise, Omit}`.
