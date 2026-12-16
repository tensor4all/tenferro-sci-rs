### Added

- `tenferro-nn`: new crate for neural-network ops as out-of-tree tenferro extensions.
  `gelu_tanh` is its first op: one `ExtensionOp` node whose standalone kernel and
  `fusible_elementwise_body` come from one constructor (`gelu_tanh_body`), so the
  planner may splice it into an adjacent elementwise region with bit-identical results
  (tenferro-rs#3182, D4 of tenferro-rs#3181).
