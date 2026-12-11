# tsci-integrate

Pure Rust adaptive and fixed-order quadrature, an independent core (no tenferro dependency, no native
build dependency):

- `quad`: QUADPACK QAGS (finite interval), QAGI (infinite limits) and QAGP (`points`), ported from
  SciPy 1.16.3's `scipy/integrate/__quadpack.c`. Integrand values are requested in batches of the
  rule's nodes (21, 15 or 30), so a caller can evaluate them as one tensor.
- `fixed_quad`: Gauss-Legendre quadrature of a given order.
- `kronrod`: Laurie’s algorithm for an `(2n + 1)`-point Gauss-Kronrod rule embedding the
  `n`-point Gauss-Legendre rule. It returns the non-positive half of both rules and uses the
  eigenvalues-only tridiagonal solver in colmat, then recovers weights with the three-term
  recurrence.
- `newton_cotes`: weights and error coefficient of Newton-Cotes rules.

The weighted QUADPACK routines (`weight="cos"`, `"sin"`, `"alg"`, `"cauchy"`) are a follow-up.

## Accuracy and validation

See the [SciPy mapping table](https://docs.rs/tsci-integrate/latest/tsci_integrate/#scipy-mapping) for
the tested agreement against SciPy 1.16.3 (commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`). The
reference data in `tests/data/quad/` is generated and checked by
`scripts/gen_integrate_quad_reference.py` (pinned SciPy 1.16.3, NumPy 2.3.5, mpmath 1.3.0).
Gauss-Kronrod nodes and weights for orders 1 through 20 are checked against 50-digit mpmath data
(`1e-13` absolute node tolerance and `2e-12` relative weight tolerance), and exactness is checked
through degree `3n + 1`. Additional full mpmath references cover orders 31, 64, 128, 256, and 512;
their node tolerance is `5e-14` and relative weight tolerance is `max(2e-12, n² ε)`, where ε is
`f64::EPSILON`. The public function accepts orders 1 through 512; larger orders return
`KronrodError::UnsupportedOrder` until additional high-order reference coverage supports extending
the limit. Static parity checks cover QUADPACK point counts 15, 21, 31, 41, 51, and 61,
and tensor4all-rs point counts 15, 31, 41, 51, and 61. The pinned source revisions and imported CSV
generator are documented under `tests/data/kronrod/`. CI also compares generated binary64 values for
orders 7, 10, 15, 20, 25, 30, 31, 64, 128, 256, and 512 on Ubuntu and macOS; the measured spread must
stay within the same `5e-14` absolute node and `2e-12` relative weight limits.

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

`(MIT OR Apache-2.0) AND BSD-3-Clause AND MIT`. The QUADPACK port keeps SciPy's BSD-3-Clause text
(`LICENSE-BSD-3-Clause-scipy`) and the QUADPACK notice (`LICENSE-NOTICE-quadpack`). The
Gauss-Kronrod recurrence follows QuadGK.jl and keeps its MIT license
(`LICENSE-MIT-QuadGK`).
