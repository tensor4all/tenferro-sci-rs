### Added

- `tenferro-nn`: new crate for neural-network ops as out-of-tree tenferro extensions.
  `gelu_tanh` is its first op: one `ExtensionOp` node whose standalone kernel and
  `fusible_elementwise_body` come from one constructor (`gelu_tanh_body`), so the
  planner may splice it into an adjacent elementwise region with bit-identical results
  (tenferro-rs#3182, D4 of tenferro-rs#3181).
- `tenferro-nn`: `semantic_ad_rules()` registers one AD rule for `gelu_tanh` that
  saves only the primal input `x`. Trace, AD, untracked eager and tracked eager
  paths agree with tenferro's core `gelu_tanh` on fixed inputs (values and
  gradients).
