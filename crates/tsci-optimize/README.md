# tsci-optimize

Pure Rust optimization algorithms on caller-defined vectors and scalar
functions. The crate provides bounded and unconstrained L-BFGS, BFGS,
strong-Wolfe line searches, MINPACK Levenberg–Marquardt least squares,
nonlinear systems, scalar root finding, and fixed-point iteration.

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
