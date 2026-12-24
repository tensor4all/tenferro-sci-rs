- `tenferro-special`: reverse rules now declare the saved primal output as a
  residual only for `I0e` and `I1e`. `Lgamma`, `Digamma` and `Polygamma` no
  longer keep their output alive until backward.
- The workspace now requires the tenferro 0.17.0 crates, which provide
  `residual_mask_for_op` (tensor4all/tenferro-rs#3281).
- `tenferro-ext-tropical`: removed the per-operation specialization copy, following
  the removal of `PreparedOperation::specialization` in tenferro 0.17.0.
