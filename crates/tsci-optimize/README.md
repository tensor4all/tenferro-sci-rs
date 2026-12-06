# tsci-optimize

Pure Rust numerical optimization tools: finite-difference derivatives and gradient checks,
unconstrained L-BFGS, BFGS and strong-Wolfe line searches. The crate implements the
unconstrained `bounds=None` path of SciPy's L-BFGS-B and SciPy's BFGS method.

`finite_diff::approx_fprime` and `finite_diff::approx_derivative` return a typed Jacobian with
column-major storage. They support scalar and vector objectives, two-point and three-point
differences, complex-step differences, coordinatewise bounds and configurable signed steps.
`finite_diff::check_grad` compares an analytic gradient with forward differences and supports a
caller-supplied direction for reproducible directional checks.

See the [SciPy mapping table](https://docs.rs/tsci-optimize/latest/tsci_optimize/#scipy-mapping)
for the function mapping and documented accuracy bounds.

## Accuracy

Recorded SciPy 1.16.3 comparisons check evaluation counts, iterations,
termination outcomes and requested points. The mapping table and reference
data notes state which cases match exactly, the per-run tolerances, and the
fallback cases that diverge; BFGS updates are also checked against exact
mpmath results. These are case-specific comparisons, not a single global
error bound.
