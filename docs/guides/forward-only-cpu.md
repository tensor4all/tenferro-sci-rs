# Forward-only CPU consumers

`tenferro-nn` and `tenferro-special` enable `autodiff` and the full CPU kernel
set by default. To use the concrete or traced forward APIs independently of
`tenferro-ad`, set `default-features = false` on the adapter dependency. The
released CPU backend requires a dtype feature to build in this configuration.
Enable `dtype-f64` on `tenferro-cpu` for `F64` tensors.

The eager extension traits and `semantic_ad_rules` require `autodiff`. If
your application already disables the adapter's default features and uses
those APIs, add `features = ["autodiff"]` to the adapter dependency and select
the CPU dtype features your application needs.

Run the standalone checks from the repository root with Python 3.11 or newer.

```bash
python3 scripts/ci/check_forward_only.py
```

The script generates a separate Cargo workspace for each consumer using the
tenferro versions from the root manifest. It checks each normal dependency
tree and runs the same CPU f64 program with and without the adapter defaults.
The [NN consumer](../../crates/tenferro-nn/tests/fixtures/forward_only.rs)
checks the GELU tanh formula. The
[special-functions consumer](../../crates/tenferro-special/tests/fixtures/forward_only.rs)
checks `lgamma` against `ln Γ(1/2) = ln(π)/2` and `ln Γ(1) = 0`. Both
programs use an absolute tolerance of `1e-15`.

Run the adapter test suites in both configurations.

```bash
cargo test --profile ci --locked -p tenferro-nn -p tenferro-special
cargo test --profile ci --locked -p tenferro-nn -p tenferro-special \
  --no-default-features --features tenferro-cpu/dtype-f64
```
