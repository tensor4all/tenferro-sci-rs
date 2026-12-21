# RunPod GPU CI helpers

Ported from [tensor4all/tenferro-rs](https://github.com/tensor4all/tenferro-rs)
`scripts/ci/` at commit `0409858e3` (after tenferro-rs#3177 and #3179), with the
workflows `.github/workflows/runpod-{gpu-test,gpu-execute,gpu-runtime,cleanup,reap}.yml`
(tenferro-sci-rs#216). Same license as this repository (MIT OR Apache-2.0, as upstream).

Copied unchanged: `runpod_client.py` (except the pod name), `runpod_contract.py`,
`runpod_cost.py`, `runpod_cost_history.py` (default repository), `runpod_dispatch_actor.py`
(trusted repository), `runpod_http.py`, `runpod_lifecycle.py` (pod name),
`runpod_metadata.py`, `runpod_pricing.py`, `runpod_provision.py`, `runpod_reap.py`,
`runpod_setup_watchdog.py` (name of the host-test job it watches), `runpod_trust.py`,
`runpod_workflow_cost.py`, `runpod_config.json`, `cuda_smoke_test.py`,
`find_archive_artifact.py`, `gpu_gate_reuse.py`, `recover_runpod_pr.py`,
`check_cuda_headers.py`, `install_cuda_runtime_tree.sh` (scoped `apt-get update` so
unrelated runner repos cannot break CUDA installs), `seed_cuda_runtime_tree.sh`,
`install_cuda_toolkit_hosted.sh` (scoped `apt-get update`), `install_cutensor.sh`
(from `1d34684bed4f`), and their tests under `tests/` (constants adapted the
same way; `tests/workflow_text.py` holds the two workflow-text helpers of upstream's
`test_runpod_cost_contracts.py`).

Rewritten for this workspace: `prepare_gpu_execution_payload.sh` (stages cargo,
cargo-nextest, cuTENSOR, and CUDA runtime trees; no PJRT wheels) and
`change_policy.py` (GPU relevance by path only, keyed on `gpu_crates.txt`).

Pods are named `tenferro-sci-rs-gpu-ci-<run id>` and carry
`TENFERRO_CI_REPOSITORY=tensor4all/tenferro-sci-rs`, so this repository's reaper and
tenferro-rs's never reclaim each other's pods on the shared RunPod account.

The workflows read the repository secrets `RUNPOD_API_KEY`, `RUNPOD_APP_CLIENT_ID` and
`RUNPOD_APP_PRIVATE_KEY` (the GitHub App that mints the single-use JIT runner config for the
`tensor4all` organization) and the optional variable `RUNPOD_RUNNER_GROUP_ID`
(default 1). Manual run, after review of the PR head:
`python3 scripts/ci/recover_runpod_pr.py <PR> --approve-head <full head SHA>`.
