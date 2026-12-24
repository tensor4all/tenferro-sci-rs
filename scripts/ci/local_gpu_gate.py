#!/usr/bin/env python3
"""Publish an advisory `CI GPU gate` check from a maintainer's local GPU run.

Ported from tensor4all/tenferro-rs `scripts/ci/local_gpu_gate.py` at commit
c6ccb392410769794c0f780dde5fa03cc8a68a59 (same organization, MIT OR Apache-2.0),
reduced to this workspace: no PJRT lane, no tutorial, and the crates under test
come from `scripts/ci/gpu_crates.txt`.

    python3 scripts/ci/local_gpu_gate.py run                 # on the GPU host, at the PR head
    python3 scripts/ci/local_gpu_gate.py publish --pr 1234   # after the head is pushed

`run` builds every crate listed in `gpu_crates.txt` with its `cuda` feature (plus
required extra features such as `autodiff` for `tenferro-fft` and
`tenferro-einsum`) and runs `cargo test --profile ci --lib --tests -- --include-ignored`
on them so ignored on-device CUDA cases actually execute, then writes an
evidence record keyed by the commit to `target/local-gpu-gate/<sha>.json`. It
refuses to run while the list is empty: a pass that tested nothing is not
evidence. `publish` posts that record as a PR comment whose first line is the
marker `<!-- local-gpu-gate:v1:<sha>:passed -->` and dispatches
`local-gpu-gate.yml` on trusted `main`, whose `relay` step re-verifies the
dispatching account's role, the PR, its `gpu-validated-locally` label, its head
SHA and the comment, and only then publishes the `CI GPU gate` check run on the
head.

A push moves the head, the published check stays on the old SHA, and the new head
needs a new local run. The check is advisory until branch protection says
otherwise; this script does not decide that.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import socket
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

LABEL = "gpu-validated-locally"
MARKER_PREFIX = "local-gpu-gate:v1"
WORKFLOW = "local-gpu-gate.yml"
CHECK_NAME = "CI GPU gate"
ALLOWED_ROLES = ("admin", "maintain")
# The swarm App is not a collaborator (its role_name is empty): allowed by login.
ALLOWED_BOT = "agent-swarm-shinaoka[bot]"
SUMMARY_LIMIT = 60000
DEFAULT_REPOSITORY = "tensor4all/tenferro-sci-rs"

ROOT = Path(__file__).resolve().parents[2]
CRATES_FILE = ROOT / "scripts" / "ci" / "gpu_crates.txt"

Runner = Callable[..., subprocess.CompletedProcess[str]]


def marker_line(sha: str) -> str:
    """The first line of a passing evidence comment for `sha`."""

    return f"<!-- {MARKER_PREFIX}:{sha}:passed -->"


def gate_external_id(sha: str) -> str:
    """The check run's `external_id`, bound to the tested commit."""

    return f"{MARKER_PREFIX}:{sha}"


# --- relay (runs in local-gpu-gate.yml on trusted main) ----------------------


# Lines a bot-written evidence comment must carry: which Slurm job ran, and where.
BOT_EVIDENCE_KEYS = ("slurm-job-id", "host")


def bot_evidence_errors(comment: dict) -> list[str]:
    """The `BOT_EVIDENCE_KEYS` lines a bot or App comment lacks or leaves empty.

    The author is a bot when GitHub reports `user.type` as `Bot`; any other
    author is not asked for these lines.
    """

    if (comment.get("user") or {}).get("type") != "Bot":
        return []
    # One line at a time, so `\s*` cannot take the next line as an empty value.
    lines = (comment.get("body") or "").splitlines()
    return [
        f"the bot-written evidence comment has a missing or empty `{key}:` line"
        for key in BOT_EVIDENCE_KEYS
        if not any(re.match(rf"^\s*(?:[-*]\s*)?{key}\s*:\s*(\S.*)$", line)
                   for line in lines)
    ]


def relay_errors(
    *,
    ref: str,
    repository: str,
    actor: str,
    actor_role: str,
    head_sha: str,
    pr: dict,
    labels: Sequence[str],
    comment: dict,
    pr_number: int,
) -> list[str]:
    """Every reason the inputs do not authorize a passing `CI GPU gate`."""

    errors = []
    if ref != "refs/heads/main":
        errors.append(f"the relay must run from trusted main, not {ref}")
    # This script runs on each repository's trusted `main`.
    if actor != ALLOWED_BOT and actor_role not in ALLOWED_ROLES:
        errors.append(f"{actor} has role '{actor_role}' (requires admin or maintain)")
    if not re.fullmatch(r"[0-9a-f]{40}", head_sha):
        errors.append(f"head_sha is not a full commit SHA: {head_sha!r}")
    if pr.get("state") != "open":
        errors.append(f"PR #{pr_number} is {pr.get('state')}")
    head = pr.get("head") or {}
    if (head.get("repo") or {}).get("full_name") != repository:
        errors.append(f"PR #{pr_number} does not come from {repository}")
    if head.get("sha") != head_sha:
        errors.append(
            f"PR #{pr_number} head is {head.get('sha')}, not the tested {head_sha}"
        )
    if LABEL not in labels:
        errors.append(f"PR #{pr_number} is not labelled {LABEL}")
    issue_url = comment.get("issue_url", "")
    if not issue_url.endswith(f"/repos/{repository}/issues/{pr_number}"):
        errors.append(f"the evidence comment does not belong to PR #{pr_number}")
    if (comment.get("user") or {}).get("login") != actor:
        errors.append("the evidence comment was not written by the dispatching account")
    body = comment.get("body") or ""
    if body.splitlines()[:1] != [marker_line(head_sha)]:
        errors.append(f"the evidence comment does not record a pass on {head_sha}")
    errors.extend(bot_evidence_errors(comment))
    return errors


def check_run_payload(*, head_sha: str, comment: dict, run_url: str) -> dict:
    """The `CI GPU gate` check run published for a verified local run."""

    body = comment.get("body") or ""
    summary = f"Evidence: {comment.get('html_url', '')}\n\n{body}"
    return {
        "name": CHECK_NAME,
        "head_sha": head_sha,
        "status": "completed",
        "conclusion": "success",
        "details_url": run_url,
        "external_id": gate_external_id(head_sha),
        "output": {
            "title": "CI GPU gate passed (local GPU run)",
            "summary": summary[:SUMMARY_LIMIT],
        },
    }


def gh_api(path: str, *, runner: Runner = subprocess.run, method: str = "GET",
           payload: dict | None = None) -> object:
    command = ["gh", "api", "--method", method, path]
    if payload is not None:
        command += ["--input", "-"]
    done = runner(
        command,
        input=json.dumps(payload) if payload is not None else None,
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(done.stdout) if done.stdout.strip() else None


def role_of(repository: str, login: str, runner: Runner = subprocess.run) -> str:
    data = gh_api(f"repos/{repository}/collaborators/{login}/permission", runner=runner)
    return str((data or {}).get("role_name", "")) if isinstance(data, dict) else ""


def relay(env: dict[str, str], runner: Runner = subprocess.run) -> int:
    repository = env["GITHUB_REPOSITORY"]
    actor = env["GITHUB_ACTOR"]
    pr_number = int(env["PR_NUMBER"])
    head_sha = env["HEAD_SHA"].strip()
    comment_id = int(env["COMMENT_ID"])

    def inputs() -> dict:
        pr = gh_api(f"repos/{repository}/pulls/{pr_number}", runner=runner)
        labels = gh_api(f"repos/{repository}/issues/{pr_number}/labels", runner=runner)
        comment = gh_api(
            f"repos/{repository}/issues/comments/{comment_id}", runner=runner
        )
        return {
            "pr": pr,
            "labels": [label["name"] for label in labels],
            "comment": comment,
        }

    common = {
        "ref": env["GITHUB_REF"],
        "repository": repository,
        "actor": actor,
        "actor_role": role_of(repository, actor, runner),
        "head_sha": head_sha,
        "pr_number": pr_number,
    }
    state = inputs()
    errors = relay_errors(**common, **state)
    if not errors:
        # Re-read right before publishing: a push or a label change between the
        # first read and the POST must not publish onto a head nobody tested.
        state = inputs()
        errors = relay_errors(**common, **state)
    if errors:
        for error in errors:
            print(f"::error::{error}")
        return 1
    payload = check_run_payload(
        head_sha=head_sha, comment=state["comment"], run_url=env["RUN_URL"]
    )
    gh_api(f"repos/{repository}/check-runs", runner=runner, method="POST",
           payload=payload)
    print(f"Published {CHECK_NAME} for {head_sha} from {state['comment']['html_url']}.")
    return 0


# --- run (on the GPU host) ----------------------------------------------------


def read_crates(path: Path) -> list[str]:
    """The package names in `gpu_crates.txt`; `#` starts a comment."""

    crates = []
    for number, raw in enumerate(path.read_text().splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if not re.fullmatch(r"[A-Za-z0-9_-]+", line) or line in crates:
            raise ValueError(f"{path}:{number}: invalid or duplicate crate name: {raw!r}")
        crates.append(line)
    return crates


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def evidence_dir() -> Path:
    return ROOT / "target" / "local-gpu-gate"


def test_summaries(text: str) -> list[str]:
    """The libtest `test result: ...` lines of one `cargo test` output."""

    plain = re.sub(r"\x1b\[[0-9;]*m", "", text)
    return [line.strip() for line in plain.splitlines()
            if re.match(r"^\s*test result: ", line)]


TEST_CASE_LINE = re.compile(r"^\s*test\s+(\S+)\s+\.\.\.\s+(ok|FAILED)\s*$")

# Exact libtest identities of the on-device CUDA hardware tests per crate.
# Host-only or library-load-only tests whose names happen to contain `cuda` or
# `cufft` (for example
# `cuda::tests::source_contract::cuda_sources_do_not_cross_the_explicit_transfer_boundary`
# and `cuda::tests::ffi::cufft_library_is_loaded_once_per_process`) are
# intentionally excluded and must never count as on-device GPU evidence.
EXPECTED_DEVICE_CASES: dict[str, tuple[str, ...]] = {
    "tenferro-fft": (
        "cuda::tests::canonicalization::cuda_padding_is_zero_c32",
        "cuda::tests::canonicalization::cuda_padding_is_zero_c64",
        "cuda::tests::canonicalization::cuda_padding_is_zero_f32",
        "cuda::tests::canonicalization::cuda_padding_is_zero_f64",
        "cuda::tests::in_place::a_split_batch_matches_the_cpu_and_an_oversized_line_writes_nothing",
        "cuda::tests::into_device_destinations_match_cpu_without_host_transfers",
        "provider::tests::in_place_fft_visits_the_cuda_capability_once",
        "cache::cuda_cufft_drop_and_reallocate_after_vendor_barrier_is_safe",
        "cache::cuda_engine_cache_clear_and_eviction_are_safe_after_launch",
        "cache::cuda_engine_cache_limit_reduction_evicts_and_preserves_results",
        "cache::cuda_engine_plans_reuse_after_the_engine_is_moved",
        "cache::cuda_engines_own_separate_plan_stores_keyed_by_runtime_identity",
        "cache::cuda_plans_live_in_the_engine_not_the_caller_owned_cache",
        "concrete::cuda_axes_final_middle_and_negative",
        "concrete::cuda_backward_forward_and_ortho_norms",
        "concrete::cuda_c2c_explicit_three_by_four_case",
        "concrete::cuda_c2c_f32_f64_forward_inverse",
        "concrete::cuda_irfft_explicit_even_and_odd_lengths_c32_c64",
        "concrete::cuda_lengths_equal_truncated_and_zero_padded",
        "concrete::cuda_multiple_interleaved_column_major_batches",
        "concrete::cuda_r2c_c2r_f32_f64",
        "concrete::cuda_real_fft_completes_even_and_odd_hermitian_spectrum",
        "concrete::cuda_zero_padding_matches_explicit_padding_real_and_complex",
        "concrete::cuda_zero_transform_axis_with_nonzero_batch_is_padded_on_device",
        "eager::cuda_eager_engine_cache_limit_reduction_evicts_and_preserves_results",
        "eager::cuda_eager_fft_rfft_irfft_select_cuda_and_keep_cpu_control_on_host",
        "eager::cuda_eager_zero_batch_returns_empty_outputs_without_engine_cache",
        "in_place::cuda_in_place_matches_cpu_and_into_for_every_axis_selection",
        "in_place::cuda_in_place_plans_are_reused_and_separate_from_out_of_place_plans",
        "in_place::cuda_in_place_plans_with_large_device_tables_are_not_retained",
        "in_place::cuda_in_place_refusals_leave_data_unchanged_and_plan_nothing",
        "in_place::cuda_in_place_rejects_imported_read_only_storage_while_owned_writable_succeeds",
        "in_place::cuda_in_place_reserves_no_grid_sized_scratch",
        "in_place::cuda_in_place_view_leaves_the_rest_of_its_allocation_unchanged",
        "in_place::cuda_single_axis_in_place_round_trips",
        "traced::cuda_runs_keep_cufft_plans_in_the_engine",
        "traced::cuda_traced_execution_uses_explicit_engine_and_fft_module_registration",
        "traced::cuda_traced_missing_extension_module_is_an_explicit_error",
        "traced::cuda_traced_runtime_mismatch_is_rejected_without_host_fallback",
        "traced::cuda_traced_zero_batch_returns_empty_outputs_without_engine_cache",
        "validation::cuda_validation_rejects_host_foreign_integer_bool_and_invalid_lengths",
        "zero_batch::cuda_zero_batch_returns_empty_resident_outputs_without_cache_entries",
    ),
    "tenferro-einsum": (
        "cuda_eager_tensor::cuda_eager_three_operand_einsum_stays_resident",
        "cuda_eager_tensor::cuda_einsum_ownership_copies_stay_resident",
        "cuda_sampled_einsum::cuda_pairs_step_with_a_rank_eleven_result_matches_the_host_c64",
        "cuda_sampled_einsum::cuda_pairs_step_with_a_rank_eleven_result_matches_the_host_f64",
    ),
    "tenferro-ext-tropical": (
        "cuda_tropical_dot_general_max_plus_and_min_plus_match_cpu",
    ),
    "tenferro-gpu-smoke": (
        "cufft_c2c_matches_cpu",
    ),
}


def expected_device_cases(crates: Sequence[str]) -> list[str]:
    """The exact on-device CUDA test identities expected for `crates`."""

    cases: list[str] = []
    seen: set[str] = set()
    for crate in crates:
        crate_cases = EXPECTED_DEVICE_CASES.get(crate)
        if not crate_cases:
            raise ValueError(
                f"crate {crate!r} has no expected on-device CUDA cases registered in "
                "EXPECTED_DEVICE_CASES"
            )
        for case in crate_cases:
            if case in seen:
                raise ValueError(f"duplicate expected CUDA test case: {case!r}")
            seen.add(case)
            cases.append(case)
    return cases


def audit_cuda_cases(
    text: str,
    expected_cases: Sequence[str],
) -> tuple[list[str], list[str], list[str]]:
    """Audit `cargo test` output against exact `expected_cases`.

    Returns `(executed, missing, failed)` where:
    - `executed` lists `"<exact_name> (<ok|FAILED>)"` for matched expected cases;
    - `missing` lists expected cases with no `ok` or `FAILED` line;
    - `failed` lists expected cases that reported `FAILED`.
    """

    plain = re.sub(r"\x1b\[[0-9;]*m", "", text)
    expected_set = set(expected_cases)
    executed: list[str] = []
    statuses: dict[str, set[str]] = {}
    for line in plain.splitlines():
        match = TEST_CASE_LINE.match(line)
        if not match:
            continue
        name, status = match.group(1), match.group(2)
        if name not in expected_set:
            continue
        executed.append(f"{name} ({status})")
        statuses.setdefault(name, set()).add(status)
    missing = [name for name in expected_cases if name not in statuses]
    failed = [name for name in expected_cases if "FAILED" in statuses.get(name, ())]
    return executed, missing, failed


def executed_cuda_cases(
    text: str,
    expected_cases: Sequence[str] | None = None,
) -> list[str]:
    """The executed expected CUDA test cases (`<name> (<status>)`) from `cargo test` output."""

    if expected_cases is None:
        expected_cases = expected_device_cases(read_crates(CRATES_FILE))
    executed, _, _ = audit_cuda_cases(text, expected_cases)
    return executed


def stream(command: Sequence[str], env: dict[str, str], log: Path) -> tuple[int, str]:
    """Run `command`, echoing and logging its output; return the code and output."""

    print(f"$ {shlex.join(command)}", flush=True)
    captured = []
    with log.open("a") as sink, subprocess.Popen(
        command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True,
    ) as process:
        sink.write(f"$ {shlex.join(command)}\n")
        if process.stdout is None:
            raise RuntimeError("no stdout pipe")
        for line in process.stdout:
            sys.stdout.write(line)
            sink.write(line)
            captured.append(line)
        code = process.wait()
    return code, "".join(captured)


def gpu_facts() -> dict[str, str]:
    query = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
        check=True, capture_output=True, text=True,
    ).stdout.strip().splitlines()
    header = subprocess.run(["nvidia-smi"], check=True, capture_output=True,
                            text=True).stdout
    cuda = re.search(r"CUDA Version:\s*([0-9.]+)", header)
    busy = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    toolkit = ""
    nvcc = Path(os.environ.get("CUDA_PATH", "/usr/local/cuda")) / "bin" / "nvcc"
    if nvcc.exists():
        out = subprocess.run([str(nvcc), "--version"], capture_output=True,
                             text=True).stdout
        found = re.search(r"release ([0-9.]+)", out)
        toolkit = found.group(1) if found else ""
    return {
        "gpus": "; ".join(line.strip() for line in query),
        "driver_cuda": cuda.group(1) if cuda else "unknown",
        "toolkit": toolkit or "unknown",
        "busy": busy,
    }


CUDA_EXTRA_FEATURES: dict[str, tuple[str, ...]] = {
    # Eager CUDA tests in tenferro-fft (`cuda_fft/eager.rs`) and tenferro-einsum
    # (`cuda_eager_tensor.rs`) are gated on both `cuda` and `autodiff`.
    "tenferro-fft": ("autodiff",),
    "tenferro-einsum": ("autodiff",),
}


def lane_steps(crates: Sequence[str], env: dict[str, str],
               jobs: int) -> list[tuple[str, list[str], dict[str, str]]]:
    """The GPU lane: the listed crates' tests with `cuda` (and required extra features).

    Passes `--lib --tests -- --include-ignored` so ignored CUDA hardware tests
    actually execute on the GPU host instead of being skipped silently.
    """

    if not crates:
        return []
    packages = [arg for name in crates for arg in ("-p", name)]
    feature_list = []
    for name in crates:
        feature_list.append(f"{name}/cuda")
        for extra in CUDA_EXTRA_FEATURES.get(name, ()):
            feature_list.append(f"{name}/{extra}")
    features = ",".join(feature_list)
    return [
        ("CUDA tests", ["cargo", "test", "--locked", "--profile", "ci",
                        "-j", str(jobs), *packages, "--features", features,
                        "--lib", "--tests", "--", "--include-ignored"],
         dict(env, RUST_TEST_THREADS="1")),
    ]


HOME_PATH = re.compile(r"(?:/home|/Users)/[^/\s`'\"]+")


def redact_home(text: str) -> str:
    """Replace every absolute home-directory path with `~`; the evidence body is public."""

    text = text.replace(str(Path.home()), "~")
    return HOME_PATH.sub("~", text)


def evidence_body(*, sha: str, passed: bool, facts: dict[str, str],
                  env: dict[str, str],
                  results: Sequence[tuple[str, Sequence[str], int, Sequence[str]]],
                  steps: Sequence[tuple[str, Sequence[str], dict[str, str]]],
                  cuda_cases: Sequence[str] = (),
                  missing_cuda_cases: Sequence[str] = ()) -> str:
    """The public PR comment for one run (no private paths; Host line is intended)."""

    verdict = "passed" if passed else "failed"
    lines = [
        marker_line(sha) if passed else f"<!-- {MARKER_PREFIX}:{sha}:failed -->",
        f"Local GPU gate: **{verdict}** on `{sha}`",
        "",
        f"- Host: `{socket.gethostname()}`",
        f"- GPU: {facts['gpus']} (driver CUDA {facts['driver_cuda']}, toolkit {facts['toolkit']})",
        f"- `CUDARC_CUDA_VERSION={env['CUDARC_CUDA_VERSION']}`, "
        f"`TENFERRO_CUDA_ARTIFACT_CACHE={env['TENFERRO_CUDA_ARTIFACT_CACHE']}`",
        "",
        "| step | result | test summary |",
        "|---|---|---|",
    ]
    for name, _, code, summary in results:
        lines.append(f"| {name} | {'ok' if code == 0 else f'exit {code}'} | "
                     f"{'<br>'.join(summary)} |")
    ran = {name for name, *_ in results}
    for name, *_ in steps:
        if name not in ran:
            lines.append(f"| {name} | NOT RUN (an earlier step failed) | |")
    if cuda_cases:
        lines += [
            "",
            f"<details><summary>Executed CUDA test cases ({len(cuda_cases)})</summary>",
            "",
            "```text",
            *cuda_cases,
            "```",
            "</details>",
        ]
    if missing_cuda_cases:
        lines += [
            "",
            f"<details><summary>Missing expected CUDA test cases ({len(missing_cuda_cases)})</summary>",
            "",
            "```text",
            *missing_cuda_cases,
            "```",
            "</details>",
        ]
    lines += ["", "Commands:", "", "```text"]
    lines += [shlex.join(command) for _, command, *_ in results]
    lines += ["```"]
    return redact_home("\n".join(lines) + "\n")


def run(args: argparse.Namespace) -> int:
    crates = read_crates(CRATES_FILE)
    if not crates:
        print(f"{CRATES_FILE.relative_to(ROOT)} lists no crate: there is nothing to "
              "validate on a GPU, and an empty pass is not evidence.", file=sys.stderr)
        return 2
    try:
        expected_cases = expected_device_cases(crates)
    except ValueError as error:
        print(f"{error}; refusing to run without expected on-device evidence.",
              file=sys.stderr)
        return 2
    if dirty := git("status", "--porcelain"):
        print(f"The worktree is not clean; commit first:\n{dirty}", file=sys.stderr)
        return 2
    sha = git("rev-parse", "HEAD")
    facts = gpu_facts()
    if facts["busy"] and not args.allow_busy_gpu:
        print(f"The GPU is in use by other processes:\n{facts['busy']}\n"
              "Wait, or pass --allow-busy-gpu.", file=sys.stderr)
        return 2
    out = evidence_dir()
    out.mkdir(parents=True, exist_ok=True)
    log = out / f"{sha}.log"
    log.write_text("")

    env = dict(os.environ)
    # The bindings tenferro-rs's CUDA lane builds with (its runpod-gpu-test.yml).
    env.setdefault("CUDARC_CUDA_VERSION", "12080")
    env.setdefault(
        "TENFERRO_CUDA_ARTIFACT_CACHE",
        str(Path.home() / ".cache" / "tenferro" / "t4a-cuda-artifacts"),
    )
    # Uncoloured, so the test summaries can be read back from the output.
    env["CARGO_TERM_COLOR"] = "never"
    steps = lane_steps(crates, env, args.jobs)

    results = []
    combined_output: list[str] = []
    passed = True
    for name, command, step_env in steps:
        code, output = stream(command, step_env, log)
        results.append((name, command, code, test_summaries(output)))
        combined_output.append(output)
        if code != 0:
            passed = False
            break
    cuda_cases, missing_cases, failed_cases = audit_cuda_cases(
        "".join(combined_output), expected_cases
    )
    if passed and (not expected_cases or missing_cases or failed_cases):
        passed = False
        if missing_cases:
            print(
                f"Expected on-device CUDA test cases did not execute ({len(missing_cases)} "
                f"missing): {', '.join(missing_cases[:5])}"
                + (" ..." if len(missing_cases) > 5 else ""),
                file=sys.stderr,
            )
        if failed_cases:
            print(
                f"Expected on-device CUDA test cases failed ({len(failed_cases)}): "
                f"{', '.join(failed_cases)}",
                file=sys.stderr,
            )
    # The build and tests read the worktree for a long time; evidence is valid
    # only if what they read is still exactly the commit it names.
    if passed and (git("rev-parse", "HEAD") != sha or git("status", "--porcelain")):
        print("HEAD or the worktree changed during the run; the evidence is void. "
              "Leave the worktree untouched while `run` executes.", file=sys.stderr)
        return 2

    body = evidence_body(
        sha=sha,
        passed=passed,
        facts=facts,
        env=env,
        results=results,
        steps=steps,
        cuda_cases=cuda_cases,
        missing_cuda_cases=missing_cases,
    )
    record = {
        "sha": sha,
        "passed": passed,
        "gpus": facts["gpus"],
        "driver_cuda": facts["driver_cuda"],
        "toolkit": facts["toolkit"],
        "commands": [shlex.join(command) for _, command, *_ in results],
        "summaries": {name: list(summary) for name, _, _, summary in results},
        "expected_cuda_cases": expected_cases,
        "cuda_cases": cuda_cases,
        "missing_cuda_cases": missing_cases,
        "body": body,
    }
    (out / f"{sha}.json").write_text(json.dumps(record, indent=2))
    print(record["body"])
    print(f"Evidence: {out / f'{sha}.json'} (log {log})")
    return 0 if passed else 1


# --- publish (after the head is pushed) ----------------------------------------


def publish_errors(*, record: dict, pr: dict, labels: Sequence[str], role: str,
                   login: str, repository: str) -> list[str]:
    """Every reason `publish` must not post this evidence to this PR."""

    errors = []
    if role not in ALLOWED_ROLES:
        errors.append(f"{login} has role '{role}' (requires admin or maintain)")
    if not record.get("passed"):
        errors.append("the recorded local run did not pass")
    if pr.get("state") != "open":
        errors.append(f"the PR is {pr.get('state')}")
    head = pr.get("head") or {}
    if (head.get("repo") or {}).get("full_name") != repository:
        errors.append("fork PRs cannot use the local gate")
    if head.get("sha") != record.get("sha"):
        errors.append(f"the PR head is {head.get('sha')}, the evidence is for "
                      f"{record.get('sha')}; rerun `run` at the PR head")
    if LABEL not in labels:
        errors.append(f"the PR is not labelled {LABEL}")
    return errors


def publish(args: argparse.Namespace, runner: Runner = subprocess.run) -> int:
    repository = args.repo
    sha = args.sha or git("rev-parse", "HEAD")
    record = json.loads((evidence_dir() / f"{sha}.json").read_text())
    user = gh_api("user", runner=runner)
    login = str(user["login"]) if isinstance(user, dict) else ""
    pr = gh_api(f"repos/{repository}/pulls/{args.pr}", runner=runner)
    labels = [label["name"] for label in
              gh_api(f"repos/{repository}/issues/{args.pr}/labels", runner=runner)]
    errors = publish_errors(record=record, pr=pr, labels=labels,
                            role=role_of(repository, login, runner), login=login,
                            repository=repository)
    if errors:
        for error in errors:
            print(f"error: {error}", file=sys.stderr)
        return 1
    comment = gh_api(f"repos/{repository}/issues/{args.pr}/comments", runner=runner,
                     method="POST", payload={"body": record["body"]})
    if not isinstance(comment, dict):
        print("error: GitHub returned no comment", file=sys.stderr)
        return 1
    runner(["gh", "workflow", "run", WORKFLOW, "--repo", repository, "--ref", "main",
            "-f", f"pr_number={args.pr}", "-f", f"head_sha={sha}",
            "-f", f"comment_id={comment['id']}"], check=True, text=True)
    print(f"Posted {comment['html_url']} and dispatched {WORKFLOW};"
          f" `{CHECK_NAME}` appears on {sha} when it finishes.")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run", help="run the GPU lane at HEAD and record evidence")
    run_parser.add_argument("--jobs", type=int, default=4, help="cargo build jobs")
    run_parser.add_argument("--allow-busy-gpu", action="store_true")
    publish_parser = sub.add_parser("publish", help="post the evidence and relay the gate")
    publish_parser.add_argument("--pr", type=int, required=True)
    publish_parser.add_argument("--sha", help="evidence commit (default: HEAD)")
    publish_parser.add_argument("--repo", default=DEFAULT_REPOSITORY)
    sub.add_parser("relay", help="verify and publish (local-gpu-gate.yml only)")
    args = parser.parse_args(argv)
    if args.command == "run":
        return run(args)
    if args.command == "publish":
        return publish(args)
    return relay(dict(os.environ))


if __name__ == "__main__":
    raise SystemExit(main())
