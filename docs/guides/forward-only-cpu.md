# Forward-only CPU consumers

`tenferro-nn` and `tenferro-special` enable `autodiff` and the full CPU kernel
set by default. To use the concrete or traced forward APIs independently of
`tenferro-ad`, set `default-features = false` on the adapter dependency and
enable `dtype-f64` on `tenferro-cpu` for `F64` tensors. The eager extension
traits and `semantic_ad_rules` are available with `autodiff`.

The [NN consumer](../../crates/forward-only-nn/Cargo.toml) and the
[special-functions consumer](../../crates/forward-only-special/Cargo.toml)
have separate Cargo workspaces. Each explicitly enables only the
`dtype-f64` CPU feature. The consumer's default feature restores
the adapter's defaults. Both builds run the same assertions, with absolute
error below `1e-15` against the GELU tanh formula or the known values
`ln Γ(1/2) = ln(π)/2` and `ln Γ(1) = 0`.

Run from the repository root in Bash.

```bash
(
    set -eu
    for crate in nn special; do
        manifest="crates/forward-only-$crate/Cargo.toml"
        tree=$(cargo tree --manifest-path "$manifest" --no-default-features --edges normal --prefix none)
        if grep '^tenferro-ad ' <<< "$tree"; then
            echo "$crate: unexpected tenferro-ad dependency" >&2
            exit 1
        fi
        echo "$crate: tenferro-ad absent from the forward-only normal dependency tree"
        tree=$(cargo tree --manifest-path "$manifest" --edges normal --prefix none)
        grep '^tenferro-ad ' <<< "$tree"

        cargo run --manifest-path "$manifest" --no-default-features
        cargo run --manifest-path "$manifest"
    done
)
```

Run the existing adapter suites with their default features.

```bash
cargo test -p tenferro-nn -p tenferro-special
```
