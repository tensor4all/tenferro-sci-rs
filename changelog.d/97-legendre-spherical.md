Add SciPy-compatible Legendre and spherical harmonic all-degree APIs, first and
second derivatives, spherical harmonics with theta/phi partial derivatives,
and the `assoc_laguerre` convenience function. Endpoint derivatives at the
Legendre and spherical poles remain finite where the mathematical limits are
finite, and the all-degree recurrences now reuse their computed values.
