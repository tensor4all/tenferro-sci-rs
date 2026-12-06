# tsci-optimize

Pure Rust unconstrained optimization algorithms on caller-defined vectors:
L-BFGS, BFGS, strong-Wolfe line searches, and MINPACK Levenberg–Marquardt
least-squares solvers. The crate implements the unconstrained `bounds=None`
path of SciPy's L-BFGS-B, SciPy's BFGS method, and `leastsq` plus
`least_squares(method="lm")`.

See the [SciPy mapping table](https://docs.rs/tsci-optimize/latest/tsci_optimize/#scipy-mapping)
for the function mapping and documented accuracy bounds.

## Accuracy

Recorded SciPy 1.16.3 comparisons check evaluation counts, iterations,
termination outcomes and requested points. The mapping table and reference
data notes state which cases match exactly, the per-run tolerances, and the
fallback cases that diverge; BFGS updates are also checked against exact
mpmath results. These are case-specific comparisons, not a single global
error bound.

The LM APIs, callback layout, SciPy evaluation-count conventions, and measured
status/rounding deviations are documented in the
[`least_squares` module](https://docs.rs/tsci-optimize/latest/tsci_optimize/least_squares/)
and `tests/data/minpack/README.md`. `LICENSE-NOTICE-minpack` contains the
MINPACK-1 notice required by the solver source lineage.
