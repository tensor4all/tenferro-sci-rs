# tsci-optimize

Pure Rust optimization algorithms on caller-defined vectors and scalar
functions. The crate provides bounded and unconstrained L-BFGS, BFGS,
Nelder–Mead, nonlinear conjugate gradient, strong-Wolfe line searches, MINPACK Levenberg–Marquardt least squares,
nonlinear systems, scalar root finding, fixed-point iteration, scalar
minimization, and finite-difference derivatives.

`finite_diff::approx_fprime` and `finite_diff::approx_derivative` return a typed Jacobian with
column-major storage. They support scalar and vector objectives, two-point and three-point
differences, complex-step differences, coordinatewise bounds and configurable signed steps.
`finite_diff::check_grad` compares an analytic gradient with forward differences and supports a
caller-supplied direction for reproducible directional checks.

See the [SciPy mapping table](https://docs.rs/tsci-optimize/latest/tsci_optimize/#scipy-mapping)
for the function mapping and documented accuracy bounds.

## Accuracy

Recorded SciPy 1.16.3 comparisons check evaluation counts, iterations,
termination outcomes and requested points. The bounded L-BFGS-B trajectories
check every request and accepted iterate, and the compact subspace projection
has a dedicated matrix regression. BFGS updates are also checked against exact
mpmath results. The mapping table and fixture READMEs state the tolerances for
each comparison.

The LM APIs, callback layout, SciPy evaluation-count conventions, and measured
status/rounding deviations are documented in the
[`least_squares` module](https://docs.rs/tsci-optimize/latest/tsci_optimize/least_squares/)
and `tests/data/minpack/README.md`. `LICENSE-NOTICE-minpack` contains the
MINPACK-1 notice required by the solver source lineage.

Scalar minimizers expose resumable ask/tell states and closure drivers through
`tsci_optimize::minimize_scalar`. Method selection is explicit through
`MinimizeScalarConfig`; Brent and golden accept a two-point downhill search or
three bracket points, while bounded minimization accepts finite bounds. Their
reports include the result, status, iterations, and objective-call count.
SciPy's `fminbound` scalar-only return is represented by the same richer report.

Nelder–Mead tests replay objective requests, accepted best points, final simplex
values, counts, and statuses against SciPy.
