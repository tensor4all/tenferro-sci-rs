### Added

- `tsci-integrate`: `kronrod(n)` returns the `(2n + 1)`-point Legendre Gauss-Kronrod rule and its
  embedded `n`-point Gauss rule for `n` in `1..=512`, translated from QuadGK.jl's `kronrod`
  (Laurie's algorithm). Nodes and weights are checked against 50- and 80-digit mpmath rules, which
  are themselves checked at a second precision and for exactness through degree `3n + 1`, and
  against the static rules of QUADPACK and tensor4all-rs.
