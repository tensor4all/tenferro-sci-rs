# tsci-optimize

Pure Rust optimization algorithms on caller-defined vectors: bounded and
unconstrained L-BFGS, BFGS and strong-Wolfe line searches. `lbfgsb` provides
SciPy's L-BFGS-B bound handling; `lbfgs` keeps the generic bounds-free path.

See the [SciPy mapping table](https://docs.rs/tsci-optimize/latest/tsci_optimize/#scipy-mapping)
for the function mapping and documented accuracy bounds.

## Accuracy

Recorded SciPy 1.16.3 comparisons check evaluation counts, iterations,
termination outcomes and requested points. The bounded L-BFGS-B trajectories
check every request and accepted iterate, and the compact subspace projection
has a dedicated matrix regression. BFGS updates are also checked against exact
mpmath results. The mapping table and fixture READMEs state the tolerances for
each comparison.
