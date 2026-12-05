### Added

- `tsci-specials`: regularized incomplete gamma `gammainc`, `gammaincc`,
  `gammaincinv`, and `gammainccinv` for f64 and optional double-double Df64.
  The adaptive paths use independent DLMF algorithms and generated uniform
  expansion coefficients; forward and inverse oracle checks cover tails,
  transition boundaries, both input words, and subnormal results. (#14 slice)
- Recover large-shape f64 tails when the original series iteration cap is
  exhausted, and consistently reject zero/non-finite inverse shapes at
  interior probabilities. Preserve small-shape Df64 lower tails and their
  inverses by evaluating P directly. (#68 review follow-up)
