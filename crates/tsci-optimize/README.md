# tsci-optimize

Pure Rust optimization algorithms on caller-defined vectors: L-BFGS, BFGS,
Nelder–Mead and strong-Wolfe line searches. The crate implements the
unconstrained `bounds=None` path of SciPy's L-BFGS-B, SciPy's BFGS method, and
SciPy's derivative-free Nelder–Mead method.

See the [SciPy mapping table](https://docs.rs/tsci-optimize/latest/tsci_optimize/#scipy-mapping)
for the function mapping and documented accuracy bounds.

## Accuracy

Recorded SciPy 1.16.3 comparisons check evaluation counts, iterations,
termination outcomes and requested points. The mapping table and reference
data notes state which cases match exactly, the per-run tolerances, and the
fallback cases that diverge; BFGS updates are also checked against exact
mpmath results. Nelder–Mead replays objective requests, accepted best points,
final simplex values, counts and statuses with a stated `2e-10` scaled
tolerance. These are case-specific comparisons, not a single global error
bound.
