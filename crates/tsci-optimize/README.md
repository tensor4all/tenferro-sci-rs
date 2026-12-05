# tsci-optimize

Pure Rust unconstrained optimization algorithms on caller-defined vectors:
L-BFGS, BFGS and strong-Wolfe line searches. The crate implements the
unconstrained `bounds=None` path of SciPy's L-BFGS-B and SciPy's BFGS method.

See the [SciPy mapping table](https://docs.rs/tsci-optimize/latest/tsci_optimize/#scipy-mapping)
for the function mapping and documented accuracy bounds.

## Accuracy

Recorded SciPy 1.16.3 comparisons check evaluation counts, iterations,
termination outcomes and requested points. The mapping table and reference
data notes state which cases match exactly, the per-run tolerances, and the
fallback cases that diverge; BFGS updates are also checked against exact
mpmath results. These are case-specific comparisons, not a single global
error bound.
