# tsci-integrate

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
