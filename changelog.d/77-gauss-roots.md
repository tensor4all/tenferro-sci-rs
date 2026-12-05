### Added

- `tsci-specials`: f64 Gauss quadrature rules for all 15 public `roots_*`
  families in SciPy 1.16.3, returning nodes, weights, and the weight integral
  `mu`. The Jacobi matrix eigensolve uses colmat; Hermite orders above 150 use
  the asymptotic path. References are checked against mpmath and SciPy.
