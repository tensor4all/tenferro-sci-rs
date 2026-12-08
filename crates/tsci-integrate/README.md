# tsci-integrate

Pure Rust adaptive and fixed-order quadrature, an independent core (no tenferro dependency, no native
build dependency):

- `quad`: QUADPACK QAGS (finite interval), QAGI (infinite limits) and QAGP (`points`), ported from
  SciPy 1.16.3's `scipy/integrate/__quadpack.c`. Integrand values are requested in batches of the
  rule's nodes (21, 15 or 30), so a caller can evaluate them as one tensor.
- `fixed_quad`: Gauss-Legendre quadrature of a given order.
- `newton_cotes`: weights and error coefficient of Newton-Cotes rules.

The weighted QUADPACK routines (`weight="cos"`, `"sin"`, `"alg"`, `"cauchy"`) are a follow-up.

## Accuracy and validation

See the [SciPy mapping table](https://docs.rs/tsci-integrate/latest/tsci_integrate/#scipy-mapping) for
the tested agreement against SciPy 1.16.3 (commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`). The
reference data in `tests/data/quad/` is generated and checked by
`scripts/gen_integrate_quad_reference.py` (pinned SciPy 1.16.3, NumPy 2.3.5, mpmath 1.3.0).

## Double-exponential quadrature and series summation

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

See the [SciPy mapping table](https://docs.rs/tsci-integrate/latest/tsci_integrate/#scipy-mapping)
for the function mapping and checked accuracy bounds. Reference data in
`tests/data/tanhsinh/` is generated and checked against SciPy 1.16.3 and
mpmath 1.3.0 by `scripts/gen_integrate_tanhsinh_reference.py`.

## Licenses

`(MIT OR Apache-2.0) AND BSD-3-Clause`. The QUADPACK port keeps SciPy's BSD-3-Clause text
(`LICENSE-BSD-3-Clause-scipy`) and the QUADPACK notice (`LICENSE-NOTICE-quadpack`).
