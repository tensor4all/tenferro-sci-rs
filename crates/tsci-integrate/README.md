# tsci-integrate

## Tanh-sinh quadrature and summation

Pure Rust double-exponential (tanh-sinh) numerical quadrature (`tanhsinh`) and
series summation with an integral tail bound (`nsum`).

The crate is an independent core: it has no dependency on `tenferro-*` crates
and no native build dependencies. Both algorithms are exposed as ask/tell state
machines over batches of abscissae (`TanhSinhState`, `NSumState`) together with
closure (`tanhsinh`, `nsum`) and batch (`tanhsinh_batch`, `nsum_batch`) drivers.

- **`tanhsinh`** supports real (`f64`) and complex (`Complex<f64>`) integrands,
  endpoint singularities, finite and infinite limits (including reversed
  limits), and log-space integration (`log = true`), with SciPy's level-by-level
  error estimator and `minlevel`/`maxlevel`/`atol`/`rtol` contract.
- **`nsum`** evaluates finite and infinite series of smooth, non-negative,
  unimodal functions with arbitrary positive `step`, `log = true` mode, direct
  summation up to `maxterms`, and an integral tail bound via `tanhsinh`.

See the [SciPy mapping table](https://docs.rs/tsci-integrate/latest/tsci_integrate/#tanh-sinh-and-summation-scipy-mapping)
for the function mapping and checked accuracy bounds. Reference data in
`tests/data/tanhsinh/` is generated and checked against SciPy 1.16.3 and
mpmath 1.3.0 by `scripts/gen_integrate_tanhsinh_reference.py`.

## Sampled data and other quadrature routines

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
- `QuadVecState`: adaptive quadrature of vector-valued integrands (`quad_vec`), ported from SciPy
  1.16.3's `scipy/integrate/_quad_vec.py` with `gk21`, `gk15`, and `trapezoid` rules, `2` and `max`
  norms, breakpoints, and semi-/doubly-infinite transforms via an ask/tell/report state machine.
- `nquad`, `dblquad`, `tplquad`: iterated adaptive quadrature over several variables, nesting
  `quad` as SciPy does, with ranges and options that may depend on the outer variables. The
  integrand receives a batch of innermost nodes at fixed outer coordinates; the result reports the
  `quad` calls, evaluations and `ier` codes of each level.
- `fixed_quad`: Gauss-Legendre quadrature of a given order.
- `newton_cotes`: weights and error coefficient of Newton-Cotes rules.
- `kronrod`: Legendre Gauss-Kronrod rules with `2n + 1` points for `n = 1..=512`, by Laurie's
  algorithm as translated from QuadGK.jl's `kronrod`.

The weighted QUADPACK routines (`weight="cos"`, `"sin"`, `"alg"`, `"cauchy"`) are a follow-up.

## Scalar types and scope

The sampled-data and other quadrature routines in this section operate on `f64`; `tanhsinh` additionally supports complex integrands; `f32` is not accepted directly (an `f32` caller converts to `f64`). Multi-axis integration, batching, autodiff, and GPU execution belong to the planned `tenferro-integrate` wrapper crate.

## Accuracy and validation

See the [SciPy mapping table](https://docs.rs/tsci-integrate/latest/tsci_integrate/#scipy-mapping) for the function mapping and tested agreement against SciPy 1.16.3 (commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`).

- Sampled data: fixtures are generated and checked by `scripts/gen_integrate_samples_reference.py` against pinned SciPy 1.16.3 and two-precision `mpmath` 1.3.0 values. All 78 recorded cases agree with SciPy 1.16.3 within `1e-14` absolute + `1e-13` relative tolerance, and exact polynomial and smooth-function cases agree with independent `mpmath` integrals within their case-specific bounds.
- `quad`, `fixed_quad`, `newton_cotes`: the reference data in `tests/data/quad/` is generated and checked by `scripts/gen_integrate_quad_reference.py` (pinned SciPy 1.16.3, NumPy 2.3.5, mpmath 1.3.0).
- `QuadVecState` (`quad_vec`): the 9 reference cases in `tests/data/quad_vec.json` are generated and checked by `tests/quad_vec_reference.py` (pinned SciPy 1.16.3, mpmath 1.3.0).
- `nquad`, `dblquad`, `tplquad`: `tests/data/quad/nquad.csv` is generated and checked by `scripts/gen_integrate_nquad_reference.py` (same pins), which also records the per-level `quad` calls, evaluations and `ier` codes.
- `kronrod`: SciPy has no Gauss-Kronrod generator. The reference data in `tests/data/kronrod/` is generated and checked by `scripts/gen_integrate_kronrod_reference.py` (mpmath 1.3.0, two precisions, with an exactness check through degree `3n + 1` at high precision) and `scripts/gen_integrate_kronrod_static_reference.py` (the static rules of QUADPACK and tensor4all-rs, each compared with mpmath). `tests/data/kronrod/README.md` states the tolerances.

These bounds describe the documented test cases and are not a uniform guarantee for every input.

## Licenses

`(MIT OR Apache-2.0) AND BSD-3-Clause AND MIT`. Ported SciPy code keeps SciPy's BSD-3-Clause text
(`LICENSE-BSD-3-Clause-scipy`); the QUADPACK port also ships the QUADPACK notice
(`LICENSE-NOTICE-quadpack`). The Gauss-Kronrod generator is translated from QuadGK.jl and keeps
its MIT license (`LICENSE-MIT-QuadGK`).

Coding agents choosing or calling this crate should load the repository's [downstream-usage skill](../../.agents/skills/tenferro-sci-rs-usage/SKILL.md).
