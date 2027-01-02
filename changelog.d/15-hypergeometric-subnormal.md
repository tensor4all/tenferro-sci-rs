### Fixed

- `tsci-specials`: the complex `hyp1f1` and `hyp2f1` returned half of the imaginary part at a
  subnormal imaginary part of `z`, and kept at most 32 bits of a subnormal component of the result,
  which could become zero. `BigFloat::from_f64` of `astro-float-num` halves subnormal numbers
  (`docs/upstream-issues.md`), and the conversion back scaled by an underflowing power of two.
