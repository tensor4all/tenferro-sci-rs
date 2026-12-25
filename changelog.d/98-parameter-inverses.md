### Added

- `tsci-specials`: the parameter inverses `pdtrik(p, m)`, `bdtrik(y, n, p)`,
  `nbdtrik(y, n, p)`, `btdtria(p, b, x)`, `btdtrib(a, p, x)`,
  `gdtria(p, b, x)`, `gdtrix(a, b, p)` and `chdtriv(p, x)` (SciPy's names and
  argument order), `f64` only. Written independently on the crate's incomplete
  gamma and beta functions. Unlike SciPy 1.16.3 (CDFLIB), they return the root
  where CDFLIB returns a search bound or a wrong number.
