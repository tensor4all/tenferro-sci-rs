### Changed

- `tenferro-nn` and `tenferro-special` support forward-only CPU builds with
  `default-features = false` and the matching `tenferro-cpu` dtype feature.
  Applications that already disable default features can enable `autodiff`
  to continue using the eager extension traits and `semantic_ad_rules`.
