# tsci-integrate

Pure Rust numerical integration, an independent core (no tenferro dependency, no native build
dependency).

Sampled data (1-D `f64` slices):

- `trapezoid`: composite trapezoidal rule on uniform (`dx`) or explicit (`x`) sample spacing.
- `cumulative_trapezoid`: cumulative composite trapezoidal integration with optional `initial = Some(0.0)`.
- `simpson`: composite Simpson's rule with Cartwright's even-`N` last-interval correction and non-uniform spacing support.
- `cumulative_simpson`: cumulative composite Simpson's 1/3 integration with arbitrary scalar `initial` offset and trapezoidal fallback for `N < 3`.
- `romb`: Romberg integration on `2^k + 1` equally spaced samples (`N >= 2`).

Functions:

- `quad`: QUADPACK QAGS (finite interval), QAGI (infinite limits) and QAGP (`points`), ported from
  SciPy 1.16.3's `scipy/integrate/__quadpack.c`. Integrand values are requested in batches of the
  rule's nodes (21, 15 or 30), so a caller can evaluate them as one tensor.
- `fixed_quad`: Gauss-Legendre quadrature of a given order.
- `newton_cotes`: weights and error coefficient of Newton-Cotes rules.

The weighted QUADPACK routines (`weight="cos"`, `"sin"`, `"alg"`, `"cauchy"`) are a follow-up.

## Scalar types and scope

All functions operate on `f64`; `f32` is not accepted directly (an `f32` caller converts to `f64`). Multi-axis integration, batching, autodiff, and GPU execution belong to the planned `tenferro-integrate` wrapper crate.

## Accuracy and validation

See the [SciPy mapping table](https://docs.rs/tsci-integrate/latest/tsci_integrate/#scipy-mapping) for the function mapping and tested agreement against SciPy 1.16.3 (commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`).

- Sampled data: fixtures are generated and checked by `scripts/gen_integrate_samples_reference.py` against pinned SciPy 1.16.3 and two-precision `mpmath` 1.3.0 values. All 78 recorded cases agree with SciPy 1.16.3 within `1e-14` absolute + `1e-13` relative tolerance, and exact polynomial and smooth-function cases agree with independent `mpmath` integrals within their case-specific bounds.
- `quad`, `fixed_quad`, `newton_cotes`: the reference data in `tests/data/quad/` is generated and checked by `scripts/gen_integrate_quad_reference.py` (pinned SciPy 1.16.3, NumPy 2.3.5, mpmath 1.3.0).

These bounds describe the documented test cases and are not a uniform guarantee for every input.

## Licenses

`(MIT OR Apache-2.0) AND BSD-3-Clause`. Ported SciPy code keeps SciPy's BSD-3-Clause text
(`LICENSE-BSD-3-Clause-scipy`); the QUADPACK port also ships the QUADPACK notice
(`LICENSE-NOTICE-quadpack`).

Coding agents choosing or calling this crate should load the repository's [downstream-usage skill](../../.agents/skills/tenferro-sci-rs-usage/SKILL.md).
