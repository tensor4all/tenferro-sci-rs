# tsci-integrate

Pure Rust numerical integration of 1-D sampled data (`f64` slices):

- `trapezoid`: composite trapezoidal rule on uniform (`dx`) or explicit (`x`) sample spacing.
- `cumulative_trapezoid`: cumulative composite trapezoidal integration with optional `initial = Some(0.0)`.
- `simpson`: composite Simpson's rule with Cartwright's even-`N` last-interval correction and non-uniform spacing support.
- `cumulative_simpson`: cumulative composite Simpson's 1/3 integration with arbitrary scalar `initial` offset and trapezoidal fallback for `N < 3`.
- `romb`: Romberg integration on `2^k + 1` equally spaced samples (`N >= 2`).

## Scalar types and scope

All functions operate on 1-D `&[f64]` slices; `f32` is not accepted directly (an `f32` caller converts to `f64`). Multi-axis integration, batching, autodiff, and GPU execution belong to the planned `tenferro-integrate` wrapper crate.

## Accuracy and validation

See the [SciPy mapping table](https://docs.rs/tsci-integrate/latest/tsci_integrate/#scipy-mapping) for the function mapping and tested agreement against SciPy 1.16.3 (`scipy/integrate/_quadrature.py`, commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`). Reference fixtures are generated and checked by `scripts/gen_integrate_samples_reference.py` against pinned SciPy 1.16.3 and two-precision `mpmath` 1.3.0 values. All 78 recorded cases agree with SciPy 1.16.3 within `1e-14` absolute + `1e-13` relative tolerance, and exact polynomial and smooth-function cases agree with independent `mpmath` integrals within their case-specific bounds. These bounds describe the documented test cases and are not a uniform guarantee for every input.

Coding agents choosing or calling this crate should load the repository's [downstream-usage skill](../../.agents/skills/tenferro-sci-rs-usage/SKILL.md).
