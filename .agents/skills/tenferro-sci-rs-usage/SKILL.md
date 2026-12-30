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
- Use `tsci-optimize` for the currently supported optimizers and scalar line
  searches corresponding to `scipy.optimize`.
- Use `tsci-interpolate` for AAA rational approximation, one-dimensional
  polynomial, rational and piecewise interpolation, and interpolation on
  rectilinear grids corresponding to `scipy.interpolate`.
- Use `tsci-integrate` for sample-based 1-D numerical integration (`trapezoid`,
  `cumulative_trapezoid`, `simpson`, `cumulative_simpson`, `romb`) corresponding
  to `scipy.integrate`.
- For tenferro tensor extensions in this workspace, use `tenferro-fft` (FFTs,
  real FFTs, DCT/DST, DHT), `tenferro-einsum` (Einstein summation, contraction
  planning, slicing, AD), `tenferro-ext-tropical` (tropical semiring einsum and
  AD), `tenferro-special` (elementwise special functions with AD),
  `tenferro-krylov` (Lanczos/CG/GMRES), and `tenferro-nn` (`gelu_tanh` and the unreleased `silu`).
  The remaining SciPy-module wrappers (`tenferro-optimize`, `tenferro-integrate`,
  `tenferro-interpolate`) are planned.

Cargo package names use hyphens; Rust crate identifiers use underscores:
`tsci-specials` becomes `tsci_specials`, `tsci-optimize` becomes
`tsci_optimize`, `tsci-interpolate` becomes `tsci_interpolate`, and
`tsci-integrate` becomes `tsci_integrate`.

## Check the limits before calling

- `tsci-specials` uses `f64` by default. Add the `xprec` feature to use
  `xprec::Df64`; without it, `Df64` does not implement the crate's `Real`
  trait.
- `tsci-optimize` provides unconstrained L-BFGS (`lbfgs`), BFGS (`bfgs`),
  SciPy-style Polak–Ribière+ CG (`cg`), and independent Hager–Zhang CG_DESCENT
  (`cg_descent`, V2 approximate-Wolfe or V3 strong-Wolfe). Its scalar
  Hager–Zhang and Moré–Thuente (`wolfe1`) and zoom (`wolfe2`) line searches are
  under `linesearch`. Bounded L-BFGS-B (`lbfgsb`) uses host `f64` slices.
  `Vec<f64>` implements the optimizer `Vector` trait.
- AAA, `BarycentricInterpolator`, and `FloaterHormannInterpolator` use the
  same scalar type for nodes and values, either `f64` or `Complex<f64>`.
  Convert real nodes to complex when the values are complex. Use
  `barycentric_interpolate` for a one-shot value or derivative.
- `PPoly` and `CubicHermiteSpline` take real knots and real or complex
  coefficients or samples, respectively. Hermite requires sample slopes.
  `PchipInterpolator` and `Akima1DInterpolator` take real samples and
  estimate slopes. Use `AkimaMethod::Makima` for modified Akima. The
  spline wrappers expose the shared `PPoly` representation.
- `ChebyshevSeries` approximates a function you can call at any point of an
  interval, with values, derivatives, integral and roots. Use `fit` for an
  adaptive degree; its tolerance is not an error bound. `ChebyshevSeriesNd`
  provides fixed-degree tensor-product interpolation on a box with values and
  gradients (`eval_with_gradient`). For given samples at arbitrary points use
  one of the interpolators above.
- Grid interpolation uses `f64` axes and `f64` or `Complex<f64>` values. Pass
  the full `values_shape`; the leading dimensions match the axes and trailing
  dimensions are value components. Both the input buffer and returned values
  use flat row-major (C-order) layout. Queries are one coordinate slice per
  point, and `component_shape()` reports the trailing output dimensions.
- Grid methods are typed as `Linear`, `Nearest`, `Slinear`, `Cubic`,
  `Quintic`, `Pchip`, `CubicLegacy` or `QuinticLegacy`. `Slinear` requires at
  least two finite knots per axis, the cubic and PCHIP methods four, the quintic
  ones six; `Pchip` takes real values only. Prefer `Cubic`/`Quintic` over the
  legacy forms (same function, far cheaper to evaluate). `evaluate_derivative`
  exists for `Slinear`, `Cubic` and `Quintic`. `bounds_error = true` returns a
  typed error before using `fill_value`; `Some(NaN)` fills out-of-bounds
  points, while `None` extrapolates, or extends to the nearest endpoint for
  `Nearest`.
- `Aaa::fit` reports non-convergence as `AaaError::NotConverged`; use
  `Aaa::fit_best_effort` only when the caller can inspect and accept a
  non-converged report.

## Use the documented numerical contract

Each crate's rustdoc has a SciPy mapping table with its tested agreement and
tolerances. Treat those tolerances as case-specific evidence, not a uniform
error guarantee for every input. For special functions, mathematical accuracy
against reference values and SciPy parity are checked separately.

For repeated one-dimensional queries, construct the fit or interpolator
once and reuse it.
For repeated grid queries, construct one `RegularGridInterpolator`; use
`interpn` for one-shot evaluation. For optimization loops that need
caller-controlled evaluation, use the ask/tell state APIs; `minimize` is the
convenience driver.
