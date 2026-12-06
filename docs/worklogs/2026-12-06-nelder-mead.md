# Nelder–Mead ask/tell and drivers (#85)

## Approach

The core stores a host simplex and reuses work vectors. Initial simplex creation
and coordinate bounds need slice access; centroid, reflection, expansion,
contraction and shrink arithmetic use the existing `Vector` trait. The state
preserves SciPy's evaluation order and status priority. If `maxfev` interrupts
shrink, the final simplex contains the shrink vertices evaluated so far and
the original coordinates for vertices whose evaluations were skipped. `fmin` refuses bounds and adaptive coefficients,
which SciPy exposes only through `minimize(method="Nelder-Mead")`.

The behavior is derived from SciPy v1.16.3
`scipy/optimize/_optimize.py::_minimize_neldermead` and `fmin` at commit
`b9105ccc2237f57acb1060202cd77f6dd264fb34`. The crate retains SciPy's BSD-3-Clause
notice. The mathematical lineage is Nelder and Mead (1965); adaptive
coefficients follow Gao and Han (2012). The committed reference inputs and
provenance are documented in
[`tests/data/nelder_mead/README.md`](../../crates/tsci-optimize/tests/data/nelder_mead/README.md).

## Validation and constraints

Fourteen recorded SciPy runs cover Rosenbrock, a shifted quadratic, SciPy's
initial-simplex, adaptive, upper-bound and evaluation-limit cases, plus
`fmin`. Requested objective points, accepted best points, final simplex values,
statuses, iteration counts and evaluation counts match within the stated
`2e-10 * max(1, |a|, |b|)` replay tolerance; counts and status values match
exactly. The
[interrupted-shrink regression](../../crates/tsci-optimize/tests/nelder_mead_maxfev_coherence.rs)
covers a deliberate departure from SciPy's stale final-simplex pairs and
independently checks the objective at each returned vertex. The adaptive
15-dimensional case also preserves SciPy's differing
success outcomes for the classical and adaptive coefficients.

This remains a CPU core method over host vectors, with no tensor adapter or
automatic-differentiation behavior in this change.
