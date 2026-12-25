### Added

- `tsci-specials`: the parameter inverses `pdtrik(p, m)`, `bdtrik(y, n, p)`,
  `nbdtrik(y, n, p)`, `btdtria(p, b, x)`, `btdtrib(a, p, x)`,
  `gdtria(p, b, x)`, `gdtrix(a, b, p)` and `chdtriv(p, x)` (SciPy's names and
  argument order), `f64` only. Written independently on the crate's incomplete
  gamma and beta functions. Unlike SciPy 1.16.3 (CDFLIB), they return the root
  where CDFLIB returns a search bound or a wrong number.

### Fixed

- `tsci-specials`: `betainc` and `betaincc`, and the functions built on them,
  keep their accuracy where one shape is huge (at least `2^80`) and the other
  at most 4096; they were off by several times the documented bound from shapes
  near `1e100` up. Where `a + b` overflows and `x` is next to an end, they
  return 0 or 1 instead of NaN.
