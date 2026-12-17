### Added

- `tsci-integrate`: `nquad`, `dblquad` and `tplquad`, nesting `quad` as SciPy 1.16.3 does, with
  ranges and options that may depend on the outer variables. The integrand receives a batch of
  innermost nodes at fixed outer coordinates. `NQuadResult` reports, per level, the `quad` calls,
  their evaluations and the count of each `ier` code; all of these equal SciPy's in the 21 recorded
  cases, and values are checked against mpmath closed forms (#199).
