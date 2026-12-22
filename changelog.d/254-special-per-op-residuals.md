- `tenferro-special`: reverse rules now declare the saved primal output as a
  residual only for `I0e` and `I1e`. `Lgamma`, `Digamma` and `Polygamma` no
  longer keep their output alive until backward. Needs a tenferro release with
  `residual_mask_for_op` (tensor4all/tenferro-rs#3281).
