### Added

- `tsci-specials`: regularized incomplete beta `betainc`, its complement `betaincc`,
  and inverses `betaincinv`/`betainccinv`, for f64 and optional Df64. Both
  precisions use adaptive series, continued fractions and a scaled defining
  integral, with direct tail evaluation and bracketed inverse refinement.
  Numerical references include both input words, transition neighbors,
  subnormal tails and roots, and current SciPy wrapper boundaries. (#14 slice)
