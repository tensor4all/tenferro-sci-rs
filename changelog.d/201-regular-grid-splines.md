Add the `cubic`, `quintic`, `pchip`, `cubic_legacy` and `quintic_legacy` methods to `RegularGridInterpolator` and `interpn`,
and `RegularGridInterpolator::evaluate_derivative` (SciPy's `nu`) for `slinear`, `cubic` and `quintic`. `cubic` and `quintic`
are solved exactly, one axis at a time, where SciPy 1.16.3 uses an iterative solver by default. Validated against
high-precision solutions and recorded SciPy 1.16.3 runs. `GridInterpolationMethod` and `GridInterpolationError` have new
variants, which breaks exhaustive matches on them.
