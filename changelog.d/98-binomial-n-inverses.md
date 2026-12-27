### Added

- `tsci-specials`: `bdtrin(k, y, p)`, `nbdtrin(k, y, p)` and `fdtridfd(dfn, p, x)`
  (SciPy's names and argument order), `f64` only. Written independently on the
  crate's incomplete beta and F distribution functions. Unlike SciPy 1.16.3
  (CDFLIB), they have no search limits and return NaN where there is no solution
  or every value solves. `fdtridfd` returns the smallest root where there are two.
