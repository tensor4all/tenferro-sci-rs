# tsci-optimize

Pure Rust optimization algorithms on caller-defined vectors and scalar
functions: L-BFGS, BFGS, strong-Wolfe line searches, scalar root finding, and
scalar minimization.
The crate implements the unconstrained `bounds=None` path of SciPy's L-BFGS-B
and SciPy's BFGS method, alongside SciPy's scalar root algorithms and its
Brent, golden-section, and bounded scalar minimizers with downhill-bracket
discovery.

See the [SciPy mapping table](https://docs.rs/tsci-optimize/latest/tsci_optimize/#scipy-mapping)
for the function mapping and documented accuracy bounds.

## Accuracy

Recorded SciPy 1.16.3 comparisons check evaluation counts, iterations,
termination outcomes and requested points. The mapping table and reference
data notes state which cases match exactly, the per-run tolerances, and the
fallback cases that diverge; BFGS updates are also checked against exact
mpmath results. These are case-specific comparisons, not a single global
error bound.

Scalar minimizers expose resumable ask/tell states and closure drivers through
`tsci_optimize::minimize_scalar`. Method selection is explicit through
`MinimizeScalarConfig`; Brent and golden accept a two-point downhill search or
three bracket points, while bounded minimization accepts finite bounds. Their
reports include the result, status, iterations, and objective-call count.
SciPy's `fminbound` scalar-only return is represented by the same richer report.
