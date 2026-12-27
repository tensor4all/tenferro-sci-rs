### Added

- `tenferro-nn` now provides `silu` for concrete, eager and traced `f32` and
  `f64` tensors. Its reverse-mode rule saves only the input. Traced SiLU
  with a static shape lowers to StableHLO through `tenferro-xla`.
