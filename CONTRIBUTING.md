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
- **CI scripts**: the tests in `scripts/ci/tests` need Python 3.11 or newer
  (`python3 -m unittest discover -s scripts/ci/tests`).
- **Platforms**: workspace tests run on Linux x86_64. CI compile-checks the
  independent cores `tsci-specials`, `tsci-optimize`, `tsci-interpolate` and
  `tsci-integrate` for `wasm32-unknown-unknown`, including `tsci-specials` with
  `--features xprec`; this does not claim that they run in a WebAssembly
  runtime. Other target platforms are not claimed yet.
- **Local gate**: `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`,
  `cargo test --profile ci --workspace`, `cargo clippy -p tsci-specials --features xprec --all-targets -- -D warnings`,
  `cargo test --profile ci -p tsci-specials --features xprec`, and `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`.

## CI

| workflow | when | what runs |
| --- | --- | --- |
| [`ci.yml`](.github/workflows/ci.yml) | pull request, push to `main`, dispatch | [`checks.yml`](.github/workflows/checks.yml) in full, and the reference-data checks the change can affect (a dispatch runs all of them) |
| [`reference-nightly.yml`](.github/workflows/reference-nightly.yml) | daily at 16:23 UTC, dispatch | all reference-data checks |
| [`upstream-main.yml`](.github/workflows/upstream-main.yml) | daily, dispatch | `checks.yml` against tenferro-rs `main`; no reference-data checks |
| [`macos-nightly.yml`](.github/workflows/macos-nightly.yml) | daily, dispatch | the Gauss–Kronrod rules computed on Linux and on macOS; pull requests do not run on macOS |

`checks.yml` covers formatting, clippy, tests and documentation for the
workspace, the WebAssembly builds, default features, the MSRV, the pure-Rust
dependency trees and the CI scripts. It also validates package-index metadata,
packages each independent core and records its file list and archive size;
nothing is published.

### Reference-data checks

[`scripts/ci/reference_checks.toml`](scripts/ci/reference_checks.toml) lists the
checks: the commands of each job and the files they read.
[`select_reference_checks.py`](scripts/ci/select_reference_checks.py) picks a
check when a changed path is one of its scripts, a module they import, or one of
its listed `paths`. A change of the list itself picks the checks whose entries
were added or changed; comments and formatting pick nothing. It picks **all**
checks when a workflow, any other file of `scripts/ci/` or a shared helper
changes, when a check is removed or renamed, when `run_all`, `no_effect` or
another top-level key of the list changes (except `unchecked_scripts`), when a
file is deleted or renamed, when a path is one it does not know, and when the
diff or the old list cannot be read.

A check that a pull request did not select can still fail: a downloaded table or
the runner image may change. The daily run finds this, up to a day later, and
opens or updates one issue with the label `reference-nightly`.

To run every check before merging, dispatch `reference-nightly.yml` (or `ci.yml`)
on the branch:

```bash
gh workflow run reference-nightly.yml --ref <branch>
```

A check only reads the committed files. The job fails when one of its commands
changes a tracked file.

To add a check:

1. Add a `[[check]]` to `reference_checks.toml` with its commands, a
   `timeout_minutes` of about twice the measured job time, and in `paths` every
   file the commands read besides the Python modules they import.
2. Keep a slow step in a check of its own; group fast ones.
3. Run `python3 -m unittest discover -s scripts/ci/tests`. It fails when a
   script with a `--check` or `--self-test` mode is neither run nor listed in
   `unchecked_scripts`.

The selector cannot see a file that a script reads and the manifest does not
name. A missing path means that a pull request which changes only that file is
not checked until the night.

### CI time budget

A pull request's `CI` run has one total budget of **45 minutes**, from its first
job start to its last job end, checked by the job `CI gate`
([`ci_gate.py`](scripts/ci/ci_gate.py)). The gate fails when a job failed or was
cancelled, or when the run is over the budget; it cancels nothing. A re-run of
only some jobs is judged on the last attempt in which every job ran, and the jobs
it did run must fit the budget by themselves. The budget covers `ci.yml`, not the
GPU workflows or the checks they publish on the commit. There are no per-test limits; the job
timeouts only stop hangs.

When the budget is exceeded, split or speed up the slow check. Raising the
budget is a maintainer's decision.
