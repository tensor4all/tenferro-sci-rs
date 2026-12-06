### Changed

- `tsci-specials`: the Gauss rule order limit is now per family. The six
  Chebyshev constructors (`roots_chebyt`, `roots_chebyu`, `roots_chebyc`,
  `roots_chebys`, `roots_sh_chebyt`, `roots_sh_chebyu`) no longer reject
  `n > 4096`; they accept any `n >= 1` whose output can be allocated, as
  SciPy does. The nine eigensolve-backed constructors keep `1..=4096`. The
  policy is documented in the module and crate docs and tested at the
  boundary (#132).
