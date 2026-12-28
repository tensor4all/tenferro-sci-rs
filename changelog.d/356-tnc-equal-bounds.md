### Fixed

- `tsci-optimize`: `tnc::minimize_numerical` and `tnc::fmin_tnc` without a gradient hold a
  coordinate with equal lower and upper bounds fixed and minimize over the others; they returned
  `StartError::Evaluation`. The gradient component of such a coordinate is reported as 0 (#356).
