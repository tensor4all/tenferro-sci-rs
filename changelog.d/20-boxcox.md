Add `boxcox`, `boxcox1p`, `inv_boxcox` and `inv_boxcox1p` to `tsci-specials`,
for `f64` (ported from xsf `boxcox.h`) and `Df64` (written independently).
Where xsf loses accuracy the `f64` port deviates from SciPy 1.16.3:
tiny `lmbda` at an infinite logarithm, `lmbda y` next to -1 in the inverses,
and a subnormal `lmbda y` in `inv_boxcox`. SciPy 1.16.3 and mpmath 1.3.0
reference data with a generator check.
