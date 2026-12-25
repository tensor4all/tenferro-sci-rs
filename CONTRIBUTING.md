<!-- unified contribution policy: ../../docs/contributing/rust-repositories.md in tensor4all/tensor4all-meta -->
# Contributing to tenferro-sci-rs

The rules that apply to every Rust repository in `tensor4all` are in one place:
**[tensor4all-meta · docs/contributing/rust-repositories.md](https://github.com/tensor4all/tensor4all-meta/blob/main/docs/contributing/rust-repositories.md)**.
Read that first — it covers the issue-first workflow, what a pull request body has to contain, red-first tests, the
gates every repository runs, the review requirement, and the version policy.

This file only records what is specific to `tenferro-sci-rs`. The repository's own rules are in
[REPOSITORY_RULES.md](REPOSITORY_RULES.md).

## Local facts

- **MSRV**: the same `rust-version` as tenferro-rs (1.96 at the time of writing), set once in the root `Cargo.toml`.
- `tsci-specials` has no default features: `Df64` (double-double) is the opt-in `xprec` feature. The release CI workflow
  builds, lints, tests and documents the workspace with default features (no `xprec`), and runs clippy, the tests
  and doc of `tsci-specials` with `--features xprec` as extra steps of the same required job. See the
  [CI jobs](.github/workflows/checks.yml). GPU features are added with the first GPU path.
- **Platforms**: workspace tests run on Linux x86_64. CI compile-checks the
  independent cores `tsci-specials`, `tsci-optimize`, `tsci-interpolate` and
  `tsci-integrate` for `wasm32-unknown-unknown`, including `tsci-specials` with
  `--features xprec`; this does not claim that they run in a WebAssembly
  runtime. Other target platforms are not claimed yet.
- **Local gate**: `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`,
  `cargo test --profile ci --workspace`, `cargo clippy -p tsci-specials --features xprec --all-targets -- -D warnings`,
  `cargo test --profile ci -p tsci-specials --features xprec`, and `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`.

## CI

The release workflow checks formatting, clippy, tests and documentation for
the workspace. It also validates package-index metadata, packages each
independent core and records its file list and archive size. The
`upstream-main` workflow checks compatibility with tenferro-rs `main`; it does
not publish packages. The `macos-nightly` workflow compares the Gauss–Kronrod
rules computed on Linux and on macOS once a day; pull requests do not run on
macOS. Dispatch it on a branch to check one.
