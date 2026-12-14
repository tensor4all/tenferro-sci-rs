### Added

- `tsci-specials`: Student's t distribution `stdtr(df, t)`, its quantile
  `stdtrit(df, p)` and the degrees of freedom `stdtridf(p, t)` (SciPy's names
  and argument order), `f64` only. Written from the incomplete-beta relation
  (DLMF 8.17.1) on top of `betainc` and its inverses; the lower tail is
  evaluated directly, so it keeps its relative accuracy deep into the tail.
  Unlike SciPy 1.16.3 (CDFLIB), `stdtrit` returns `∓∞` at `p = 0, 1` and
  `stdtridf` returns NaN where no degrees of freedom solve the equation, rather
  than the search bounds `1e10` or `-1e100`.
