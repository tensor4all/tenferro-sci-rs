### Added

- `tsci-specials`: the inverses of the non-central distributions `chndtrix`,
  `chndtridf`, `chndtrinc`, `nctdtrit`, `nctdtridf`, `nctdtrinc`, `ncfdtri`,
  `ncfdtridfd`, `ncfdtridfn` and `ncfdtrinc` (SciPy's names and argument
  order), `f64` only. Written independently on the crate's non-central
  distribution functions. Unlike SciPy 1.16.3, they have no search limits and
  return NaN where there is no solution, where CDFLIB returns a search bound.
  The inverses in a degrees-of-freedom argument of the t and F distributions
  return the smallest root found; roots close to each other can be passed over.
  `chndtrix` at `df = 0` returns zero for `p` up to the mass `exp(-nc/2)` at
  zero (the quantile).
