---
name: tenferro-sci-rs-usage
description: Choose and call the independent Rust scientific-algorithm cores in tenferro-sci-rs.
---

# Use the tenferro-sci Rust cores

Use this skill when choosing or calling a core crate from `tenferro-sci-rs`.
For detailed package boundaries and numerical contracts, read
[`references/core-selection.md`](references/core-selection.md) and
[`references/accuracy.md`](references/accuracy.md).

## Choose a crate

- Use `tsci-specials` for scalar functions corresponding to `scipy.special`.
- Use `tsci-optimize` for the currently supported unconstrained optimizers and
  scalar line searches corresponding to `scipy.optimize`.
- Use `tsci-interpolate` for AAA rational approximation on one-dimensional
  real or complex samples, and for `RegularGridInterpolator` or `interpn` on
  rectilinear grids corresponding to `scipy.interpolate`.
- The tensor-facing `tenferro-*` wrappers are planned; the current crates are
  independent cores and do not accept tenferro tensors.

Cargo package names use hyphens; Rust crate identifiers use underscores:
`tsci-specials` becomes `tsci_specials`, `tsci-optimize` becomes
`tsci_optimize`, and `tsci-interpolate` becomes `tsci_interpolate`.

## Check the limits before calling

- `tsci-specials` uses `f64` by default. Add the `xprec` feature to use
  `xprec::Df64`; without it, `Df64` does not implement the crate's `Real`
  trait.
- `tsci-optimize` currently covers unconstrained L-BFGS and BFGS. It does not
  implement bounded L-BFGS-B. `Vec<f64>` implements its `Vector` trait.
- `tsci-interpolate` supports `f64` and `Complex<f64>` samples. `x` and `y`
  must use the same scalar type; convert real `x` values when fitting complex
  data. Its `Scalar` trait is sealed to those supported types.
- Grid interpolation uses `f64` axes and `f64` or `Complex<f64>` values. Pass
  the full `values_shape`; the leading dimensions match the axes and trailing
  dimensions are value components. Both the input buffer and returned values
  use flat row-major (C-order) layout. Queries are one coordinate slice per
  point, and `component_shape()` reports the trailing output dimensions.
- Grid methods are typed as `Linear`, `Nearest`, or `Slinear`. `Slinear`
  requires at least two finite knots per axis. `bounds_error = true` returns a
  typed error before using `fill_value`; `Some(NaN)` fills out-of-bounds
  points, while `None` extrapolates for linear methods and extends to the
  nearest endpoint for `Nearest`.
- `Aaa::fit` reports non-convergence as `AaaError::NotConverged`; use
  `Aaa::fit_best_effort` only when the caller can inspect and accept a
  non-converged report.

## Use the documented numerical contract

Each crate's rustdoc has a SciPy mapping table with its tested agreement and
tolerances. Treat those tolerances as case-specific evidence, not a uniform
error guarantee for every input. For special functions, mathematical accuracy
against reference values and SciPy parity are checked separately.

For repeated AAA queries, fit once and reuse `Aaa` or `BarycentricRational`.
For repeated grid queries, construct one `RegularGridInterpolator`; use
`interpn` for one-shot evaluation. For optimization loops that need
caller-controlled evaluation, use the ask/tell state APIs; `minimize` is the
convenience driver.
