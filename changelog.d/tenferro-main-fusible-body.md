### Changed

- `tenferro-nn`: `gelu_tanh_body` now returns
  `Option<tenferro_tensor::fusible::FusibleBody>` built with the public
  `FusibleBody::builder`, following tenferro-rs `main`'s
  `ExtensionOp::fusible_elementwise_body` signature. The old
  `ElementwiseFusionPlan` return type was `#[doc(hidden)]`. This needs a
  tenferro release that includes the public fusible-body builder.
