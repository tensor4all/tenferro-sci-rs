### Added

- `tsci-integrate`: `quad` (QUADPACK QAGS, QAGI and QAGP ported from SciPy 1.16.3, with `ier` as an
  enum and integrand values requested in batches of the rule's nodes), `fixed_quad` and
  `newton_cotes`. `neval`, `last` and `ier` equal SciPy's in all 32 recorded `quad` cases; values are
  checked against mpmath closed forms.
