"""The local GPU gate publishes `CI GPU gate` only for a verified run on the head.

Ported from tensor4all/tenferro-rs `scripts/ci/tests/test_local_gpu_gate.py` at
commit c6ccb392410769794c0f780dde5fa03cc8a68a59 and reduced to this workspace.
These tests pin every refusal of `relay` and `publish` (role, label, head SHA,
marker), the published payload, the empty-crate-list refusal of `run`, and the
workflow's trust shape. Run with:

    python3 -m unittest discover -s scripts/ci/tests -v
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "ci"))

import local_gpu_gate as gate  # noqa: E402

REPO = "tensor4all/tenferro-sci-rs"
SHA = "a" * 40
OTHER = "b" * 40


def pr(**overrides) -> dict:
    value = {"state": "open", "head": {"sha": SHA, "repo": {"full_name": REPO}}}
    value.update(overrides)
    return value


def comment(**overrides) -> dict:
    value = {
        "id": 11,
        "issue_url": f"https://api.github.com/repos/{REPO}/issues/7",
        "html_url": "https://github.com/x/pull/7#issuecomment-11",
        "user": {"login": "maint"},
        "body": gate.marker_line(SHA) + "\nLocal GPU gate: **passed**\n",
    }
    value.update(overrides)
    return value


def relay_errors(**overrides) -> list[str]:
    arguments = {
        "ref": "refs/heads/main",
        "repository": REPO,
        "actor": "maint",
        "actor_role": "maintain",
        "head_sha": SHA,
        "pr": pr(),
        "labels": [gate.LABEL],
        "comment": comment(),
        "pr_number": 7,
    }
    arguments.update(overrides)
    return gate.relay_errors(**arguments)


class ConventionTests(unittest.TestCase):
    def test_names_match_tenferro_rs(self) -> None:
        self.assertEqual(gate.LABEL, "gpu-validated-locally")
        self.assertEqual(gate.CHECK_NAME, "CI GPU gate")
        self.assertEqual(gate.marker_line(SHA), f"<!-- local-gpu-gate:v1:{SHA}:passed -->")
        self.assertEqual(gate.ALLOWED_ROLES, ("admin", "maintain"))


class BotEvidenceTests(unittest.TestCase):
    """A bot-written comment names its Slurm job and host; a person's need not."""

    def errors(self, *lines: str, login: str = "github-actions[bot]",
               kind: str = "Bot") -> list[str]:
        body = "\n".join([gate.marker_line(SHA), *lines]) + "\n"
        return relay_errors(
            actor=login,
            comment=comment(user={"login": login, "type": kind}, body=body),
        )

    def refusal(self, key: str) -> str:
        return f"the bot-written evidence comment has a missing or empty `{key}:` line"

    def test_a_bot_comment_with_both_lines_is_accepted(self) -> None:
        self.assertEqual(self.errors("slurm-job-id: 123", "host: gpu01"), [])
        self.assertEqual(self.errors("- slurm-job-id: 123", "  * host : gpu01"), [])

    def test_a_missing_job_id_is_refused(self) -> None:
        self.assertEqual(self.errors("host: gpu01"), [self.refusal("slurm-job-id")])

    def test_an_empty_host_is_refused(self) -> None:
        for empty in ("host:", "- host:   "):
            with self.subTest(empty):
                # The following line must not be read as the host's value.
                self.assertEqual(
                    self.errors(empty, "slurm-job-id: 123"), [self.refusal("host")]
                )

    def test_any_bot_with_both_lines_is_accepted(self) -> None:
        self.assertEqual(
            self.errors("slurm-job-id: 123", "host: gpu01", login="other-app[bot]"), []
        )

    def test_a_person_needs_neither_line(self) -> None:
        self.assertEqual(self.errors(login="maint", kind="User"), [])


class RelayVerificationTests(unittest.TestCase):
    def test_a_verified_run_on_the_head_is_accepted(self) -> None:
        self.assertEqual(relay_errors(), [])
        self.assertEqual(relay_errors(actor_role="admin"), [])

    def test_the_swarm_app_is_accepted_without_a_role(self) -> None:
        bot = "agent-swarm-shinaoka[bot]"
        self.assertEqual(
            relay_errors(actor=bot, actor_role="", comment=comment(user={"login": bot})),
            [],
        )
        self.assertNotEqual(
            relay_errors(actor="other[bot]", actor_role="",
                         comment=comment(user={"login": "other[bot]"})),
            [],
        )

    def test_every_broken_premise_is_refused(self) -> None:
        cases = {
            "untrusted ref": {"ref": "refs/heads/feature"},
            "writer role": {"actor_role": "write"},
            "triage role": {"actor_role": "triage"},
            "no role": {"actor_role": ""},
            "short sha": {"head_sha": SHA[:7]},
            "upper-case sha": {"head_sha": SHA.upper(),
                               "pr": pr(head={"sha": SHA.upper(), "repo": {"full_name": REPO}})},
            "closed PR": {"pr": pr(state="closed")},
            "fork PR": {"pr": pr(head={"sha": SHA, "repo": {"full_name": "fork/x"}})},
            "pushed since the run": {"pr": pr(head={"sha": OTHER, "repo": {"full_name": REPO}})},
            "no label": {"labels": []},
            "another label": {"labels": ["gpu-validated"]},
            "comment on another PR": {
                "comment": comment(issue_url=f"https://api.github.com/repos/{REPO}/issues/8")
            },
            "comment on PR 17 ending in 7": {
                "comment": comment(issue_url=f"https://api.github.com/repos/{REPO}/issues/17")
            },
            "comment in another repository": {
                "comment": comment(issue_url="https://api.github.com/repos/fork/x/issues/7")
            },
            "comment by someone else": {"comment": comment(user={"login": "other"})},
            "evidence for an earlier head": {
                "comment": comment(body=gate.marker_line(OTHER) + "\n")
            },
            "a failed run": {
                "comment": comment(body=f"<!-- {gate.MARKER_PREFIX}:{SHA}:failed -->\n")
            },
            "marker not on the first line": {
                "comment": comment(body="quote:\n" + gate.marker_line(SHA) + "\n")
            },
            "empty comment": {"comment": comment(body="")},
        }
        for name, overrides in cases.items():
            with self.subTest(name):
                self.assertNotEqual(relay_errors(**overrides), [])

    def test_the_check_is_bound_to_the_head(self) -> None:
        payload = gate.check_run_payload(
            head_sha=SHA, comment=comment(), run_url="https://x/actions/runs/5"
        )
        self.assertEqual(payload["name"], "CI GPU gate")
        self.assertEqual(payload["head_sha"], SHA)
        self.assertEqual(payload["conclusion"], "success")
        self.assertEqual(payload["external_id"], f"local-gpu-gate:v1:{SHA}")
        self.assertIn(comment()["html_url"], payload["output"]["summary"])
        self.assertIn("Local GPU gate", payload["output"]["summary"])


class FakeGitHub:
    """Answers `gh api` like GitHub, from mutable state, and records POSTs."""

    def __init__(self, *, reads_before_push: int | None = None) -> None:
        self.pr = pr()
        self.labels = [{"name": gate.LABEL}]
        self.comment = comment()
        self.role = "maintain"
        self.posted: list[dict] = []
        self.reads = 0
        self.reads_before_push = reads_before_push

    def __call__(self, command, **kwargs) -> subprocess.CompletedProcess[str]:
        path = command[4]
        if path.endswith("/pulls/7"):
            self.reads += 1
            if self.reads_before_push is not None and self.reads > self.reads_before_push:
                self.pr = pr(head={"sha": OTHER, "repo": {"full_name": REPO}})
            data = self.pr
        elif path.endswith("/labels"):
            data = self.labels
        elif "/issues/comments/" in path:
            data = self.comment
        elif "/permission" in path:
            data = {"role_name": self.role}
        elif path.endswith("/check-runs"):
            self.posted.append(json.loads(kwargs["input"]))
            data = {}
        else:
            raise AssertionError(f"unexpected gh call: {command}")
        return subprocess.CompletedProcess(command, 0, json.dumps(data), "")


RELAY_ENV = {
    "GITHUB_REPOSITORY": REPO,
    "GITHUB_ACTOR": "maint",
    "GITHUB_REF": "refs/heads/main",
    "PR_NUMBER": "7",
    "HEAD_SHA": SHA,
    "COMMENT_ID": "11",
    "RUN_URL": "https://x/actions/runs/5",
}


class RelayTests(unittest.TestCase):
    def relay(self, github: FakeGitHub, **env) -> int:
        with mock.patch("builtins.print"):
            return gate.relay(dict(RELAY_ENV, **env), runner=github)

    def test_publishes_once_after_verifying_twice(self) -> None:
        github = FakeGitHub()
        self.assertEqual(self.relay(github), 0)
        self.assertEqual(len(github.posted), 1)
        self.assertEqual(github.posted[0]["head_sha"], SHA)
        self.assertEqual(github.posted[0]["name"], "CI GPU gate")
        self.assertEqual(github.reads, 2)

    def test_a_push_during_the_relay_publishes_nothing(self) -> None:
        github = FakeGitHub(reads_before_push=1)
        self.assertEqual(self.relay(github), 1)
        self.assertEqual(github.posted, [])

    def test_a_non_maintainer_dispatch_publishes_nothing(self) -> None:
        github = FakeGitHub()
        github.role = "write"
        self.assertEqual(self.relay(github), 1)
        self.assertEqual(github.posted, [])

    def test_an_unlabelled_pr_publishes_nothing(self) -> None:
        github = FakeGitHub()
        github.labels = []
        self.assertEqual(self.relay(github), 1)
        self.assertEqual(github.posted, [])

    def test_a_branch_dispatch_publishes_nothing(self) -> None:
        github = FakeGitHub()
        self.assertEqual(self.relay(github, GITHUB_REF="refs/heads/feature"), 1)
        self.assertEqual(github.posted, [])


class PublishTests(unittest.TestCase):
    def errors(self, **overrides) -> list[str]:
        arguments = {
            "record": {"sha": SHA, "passed": True},
            "pr": pr(),
            "labels": [gate.LABEL],
            "role": "admin",
            "login": "maint",
            "repository": REPO,
        }
        arguments.update(overrides)
        return gate.publish_errors(**arguments)

    def test_a_passing_record_for_the_head_is_accepted(self) -> None:
        self.assertEqual(self.errors(), [])
        self.assertEqual(self.errors(role="maintain"), [])

    def test_refusals(self) -> None:
        cases = {
            "writer": {"role": "write"},
            "failed run": {"record": {"sha": SHA, "passed": False}},
            "stale head": {"record": {"sha": OTHER, "passed": True}},
            "closed PR": {"pr": pr(state="closed")},
            "unlabelled": {"labels": []},
            "fork": {"pr": pr(head={"sha": SHA, "repo": {"full_name": "fork/x"}})},
        }
        for name, overrides in cases.items():
            with self.subTest(name):
                self.assertNotEqual(self.errors(**overrides), [])

    def test_test_summaries_are_extracted(self) -> None:
        line = "test result: ok. 12 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.31s"
        for output in (
            f"noise\n{line}\nend\n",
            f"noise\n\x1b[32mtest result: ok.\x1b[0m 12 passed; 0 failed; 0 ignored; "
            "0 measured; 0 filtered out; finished in 0.31s\n",
        ):
            with self.subTest(output=output):
                self.assertEqual(gate.test_summaries(output), [line])

    def test_executed_cuda_cases_match_exact_identities_and_ignore_host_tests(self) -> None:
        output = (
            "test cpu_only_case ... ok\n"
            "test cuda::tests::source_contract::cuda_sources_do_not_cross_the_explicit_transfer_boundary ... ok\n"
            "test cuda_sources_do_not_cross_the_explicit_transfer_boundary ... ok\n"
            "test cuda::tests::ffi::cufft_library_is_loaded_once_per_process ... ok\n"
            "test in_place::cuda_in_place_rejects_imported_read_only_storage_while_owned_writable_succeeds ... \x1b[32mok\x1b[0m\n"
            "test cuda_tropical_dot_general_max_plus_and_min_plus_match_cpu ... ignored\n"
            "test cufft_c2c_matches_cpu ... ok\n"
            "test cuda_eager_tensor::cuda_einsum_ownership_copies_stay_resident ... FAILED\n"
        )
        self.assertEqual(
            gate.executed_cuda_cases(output),
            [
                "in_place::cuda_in_place_rejects_imported_read_only_storage_while_owned_writable_succeeds (ok)",
                "cufft_c2c_matches_cpu (ok)",
                "cuda_eager_tensor::cuda_einsum_ownership_copies_stay_resident (FAILED)",
            ],
        )

    def test_expected_device_cases_cover_every_committed_crate_and_exist_in_rust_sources(self) -> None:
        crates = gate.read_crates(gate.CRATES_FILE)
        cases = gate.expected_device_cases(crates)
        self.assertGreater(len(cases), 0)
        self.assertEqual(len(cases), len(set(cases)))
        self.assertNotIn(
            "cuda::tests::ffi::cufft_library_is_loaded_once_per_process",
            cases,
        )
        for crate in crates:
            crate_dir = ROOT / "crates" / crate
            sources = "\n".join(p.read_text() for p in sorted(crate_dir.rglob("*.rs")))
            for case in gate.EXPECTED_DEVICE_CASES[crate]:
                leaf = case.rsplit("::", 1)[-1]
                with self.subTest(crate=crate, case=case):
                    self.assertIn(leaf, sources)


class PublishFlowTests(unittest.TestCase):
    """`publish` posts the record and dispatches the relay, or touches nothing."""

    def publish(self, *, head: str) -> tuple[int, list[list[str]], list[dict]]:
        calls: list[list[str]] = []
        posted: list[dict] = []

        def runner(command, **kwargs):
            calls.append(list(command))
            if command[:2] == ["gh", "workflow"]:
                return subprocess.CompletedProcess(command, 0, "", "")
            path = command[4]
            if path == "user":
                data = {"login": "maint"}
            elif path.endswith("/pulls/7"):
                data = pr(head={"sha": head, "repo": {"full_name": REPO}})
            elif path.endswith("/labels"):
                data = [{"name": gate.LABEL}]
            elif "/permission" in path:
                data = {"role_name": "admin"}
            elif path.endswith("/issues/7/comments"):
                posted.append(json.loads(kwargs["input"]))
                data = {"id": 99, "html_url": "https://x/c99"}
            else:
                raise AssertionError(f"unexpected call {command}")
            return subprocess.CompletedProcess(command, 0, json.dumps(data), "")

        with tempfile.TemporaryDirectory() as directory:
            record = {"sha": SHA, "passed": True, "body": gate.marker_line(SHA) + "\n"}
            Path(directory, f"{SHA}.json").write_text(json.dumps(record))
            with mock.patch.object(gate, "evidence_dir", return_value=Path(directory)), \
                    mock.patch("builtins.print"):
                args = argparse.Namespace(repo=REPO, sha=SHA, pr=7)
                code = gate.publish(args, runner=runner)
        return code, calls, posted

    def test_posts_the_record_then_dispatches_the_relay_on_main(self) -> None:
        code, calls, posted = self.publish(head=SHA)
        self.assertEqual(code, 0)
        self.assertEqual(posted, [{"body": gate.marker_line(SHA) + "\n"}])
        self.assertEqual(
            calls[-1],
            ["gh", "workflow", "run", "local-gpu-gate.yml", "--repo", REPO, "--ref",
             "main", "-f", "pr_number=7", "-f", f"head_sha={SHA}", "-f", "comment_id=99"],
        )

    def test_a_moved_head_posts_and_dispatches_nothing(self) -> None:
        code, calls, posted = self.publish(head=OTHER)
        self.assertEqual(code, 1)
        self.assertEqual(posted, [])
        self.assertFalse(any(command[:2] == ["gh", "workflow"] for command in calls))

    def test_the_default_repository_is_this_one(self) -> None:
        self.assertEqual(gate.DEFAULT_REPOSITORY, REPO)


class CrateListTests(unittest.TestCase):
    def test_the_committed_list_holds_the_cufft_smoke_crate(self) -> None:
        self.assertEqual(
            gate.read_crates(gate.CRATES_FILE),
            ["tenferro-fft", "tenferro-einsum", "tenferro-ext-tropical", "tenferro-gpu-smoke"],
        )

    def test_names_comments_and_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "crates.txt")
            path.write_text("# header\n\ntenferro-fft  # cuFFT\ntenferro-special\n")
            self.assertEqual(gate.read_crates(path), ["tenferro-fft", "tenferro-special"])
            for bad in ("tenferro-fft\ntenferro-fft\n", "tenferro fft\n", "a;b\n"):
                with self.subTest(bad=bad):
                    path.write_text(bad)
                    with self.assertRaises(ValueError):
                        gate.read_crates(path)

    def test_run_refuses_an_empty_list_before_touching_git_or_the_gpu(self) -> None:
        with mock.patch.object(gate, "read_crates", return_value=[]), \
                mock.patch.object(gate, "git") as git, \
                mock.patch.object(gate, "gpu_facts") as facts, \
                mock.patch("sys.stderr"):
            code = gate.run(argparse.Namespace(jobs=4, allow_busy_gpu=False))
        self.assertEqual(code, 2)
        git.assert_not_called()
        facts.assert_not_called()

    def test_lane_tests_each_listed_crate_with_its_cuda_feature(self) -> None:
        self.assertEqual(gate.lane_steps([], {}, 4), [])
        steps = gate.lane_steps(["tenferro-fft", "tenferro-einsum", "tenferro-special"], {"BASE": "1"}, 4)
        self.assertEqual(len(steps), 1)
        name, command, env = steps[0]
        self.assertEqual(name, "CUDA tests")
        self.assertEqual(command[:5], ["cargo", "test", "--locked", "--profile", "ci"])
        self.assertEqual(
            command[command.index("--features") + 1],
            "tenferro-fft/cuda,tenferro-fft/autodiff,tenferro-einsum/cuda,tenferro-einsum/autodiff,tenferro-special/cuda",
        )
        self.assertIn("tenferro-fft", command)
        self.assertIn("tenferro-einsum", command)
        self.assertIn("tenferro-special", command)
        self.assertEqual(command[-4:], ["--lib", "--tests", "--", "--include-ignored"])
        self.assertEqual(env["BASE"], "1")


    def test_run_refuses_unregistered_crate_before_touching_git_or_the_gpu(self) -> None:
        with mock.patch.object(gate, "read_crates", return_value=["tenferro-unknown"]), \
                mock.patch.object(gate, "git") as git, \
                mock.patch.object(gate, "gpu_facts") as facts, \
                mock.patch("sys.stderr"):
            code = gate.run(argparse.Namespace(jobs=4, allow_busy_gpu=False))
        self.assertEqual(code, 2)
        git.assert_not_called()
        facts.assert_not_called()


class RunEvidenceEnforcementTests(unittest.TestCase):
    """`run` refuses to write passing evidence unless every expected device case passed."""

    def _run_with_output(self, output: str, *, exit_code: int = 0) -> tuple[int, dict]:
        facts = {"gpus": "A100", "driver_cuda": "12.9", "toolkit": "12.8", "busy": ""}

        def fake_git(*args: str) -> str:
            if args == ("status", "--porcelain"):
                return ""
            if args == ("rev-parse", "HEAD"):
                return SHA
            raise AssertionError(f"unexpected git call: {args}")

        with tempfile.TemporaryDirectory() as directory:
            out_dir = Path(directory)
            with mock.patch.object(gate, "evidence_dir", return_value=out_dir), \
                    mock.patch.object(gate, "git", side_effect=fake_git), \
                    mock.patch.object(gate, "gpu_facts", return_value=facts), \
                    mock.patch.object(gate, "stream", return_value=(exit_code, output)), \
                    mock.patch("builtins.print"), \
                    mock.patch("sys.stderr"):
                code = gate.run(argparse.Namespace(jobs=4, allow_busy_gpu=False))
            record = json.loads((out_dir / f"{SHA}.json").read_text())
        return code, record

    def test_host_only_output_cannot_satisfy_the_gate(self) -> None:
        output = (
            "test cuda::tests::source_contract::cuda_sources_do_not_cross_the_explicit_transfer_boundary ... ok\n"
            "test cuda::tests::ffi::cufft_library_is_loaded_once_per_process ... ok\n"
            "test cpu_fft_roundtrip ... ok\n"
            "test result: ok. 3 passed; 0 failed; 48 ignored; 0 measured; 0 filtered out; finished in 0.05s\n"
        )
        code, record = self._run_with_output(output, exit_code=0)
        self.assertEqual(code, 1)
        self.assertFalse(record["passed"])
        self.assertEqual(record["cuda_cases"], [])
        self.assertEqual(
            record["missing_cuda_cases"],
            gate.expected_device_cases(gate.read_crates(gate.CRATES_FILE)),
        )
        self.assertTrue(record["body"].startswith(f"<!-- local-gpu-gate:v1:{SHA}:failed -->"))
        self.assertNotIn(gate.marker_line(SHA), record["body"])
        self.assertIn("Missing expected CUDA test cases", record["body"])

    def test_missing_device_case_cannot_satisfy_the_gate(self) -> None:
        expected = gate.expected_device_cases(gate.read_crates(gate.CRATES_FILE))
        omitted = expected[-1]
        lines = [f"test {name} ... ok" for name in expected[:-1]]
        lines.append(f"test {omitted} ... ignored")
        lines.append(
            f"test result: ok. {len(expected) - 1} passed; 0 failed; 1 ignored; 0 measured; 0 filtered out; finished in 0.20s"
        )
        code, record = self._run_with_output("\n".join(lines) + "\n", exit_code=0)
        self.assertEqual(code, 1)
        self.assertFalse(record["passed"])
        self.assertEqual(record["missing_cuda_cases"], [omitted])
        self.assertTrue(record["body"].startswith(f"<!-- local-gpu-gate:v1:{SHA}:failed -->"))
        self.assertNotIn(gate.marker_line(SHA), record["body"])
        self.assertIn(omitted, record["body"])

    def test_failed_device_case_cannot_satisfy_the_gate_even_with_zero_exit_code(self) -> None:
        expected = gate.expected_device_cases(gate.read_crates(gate.CRATES_FILE))
        failed_case = expected[-1]
        lines = [f"test {name} ... ok" for name in expected[:-1]]
        lines.append(f"test {failed_case} ... FAILED")
        lines.append(
            f"test result: FAILED. {len(expected) - 1} passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.20s"
        )
        output = "\n".join(lines) + "\n"
        executed, missing, failed = gate.audit_cuda_cases(output, expected)
        self.assertEqual(missing, [])
        self.assertEqual(failed, [failed_case])
        self.assertIn(f"{failed_case} (FAILED)", executed)

        code, record = self._run_with_output(output, exit_code=0)
        self.assertEqual(code, 1)
        self.assertFalse(record["passed"])
        self.assertEqual(record["missing_cuda_cases"], [])
        self.assertIn(f"{failed_case} (FAILED)", record["cuda_cases"])
        self.assertTrue(record["body"].startswith(f"<!-- local-gpu-gate:v1:{SHA}:failed -->"))
        self.assertNotIn(gate.marker_line(SHA), record["body"])

    def test_all_expected_device_cases_passing_writes_passing_evidence(self) -> None:
        expected = gate.expected_device_cases(gate.read_crates(gate.CRATES_FILE))
        lines = [
            "test cuda::tests::source_contract::cuda_sources_do_not_cross_the_explicit_transfer_boundary ... ok",
            "test cuda::tests::ffi::cufft_library_is_loaded_once_per_process ... ok",
            *[f"test {name} ... ok" for name in expected],
            f"test result: ok. {len(expected) + 2} passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.50s",
        ]
        code, record = self._run_with_output("\n".join(lines) + "\n", exit_code=0)
        self.assertEqual(code, 0)
        self.assertTrue(record["passed"])
        self.assertEqual(record["missing_cuda_cases"], [])
        self.assertEqual(len(record["cuda_cases"]), len(expected))
        self.assertNotIn(
            "cuda::tests::source_contract::cuda_sources_do_not_cross_the_explicit_transfer_boundary (ok)",
            record["cuda_cases"],
        )
        self.assertNotIn(
            "cuda::tests::ffi::cufft_library_is_loaded_once_per_process (ok)",
            record["cuda_cases"],
        )
        self.assertTrue(record["body"].startswith(gate.marker_line(SHA)))


class WorkflowShapeTests(unittest.TestCase):
    def test_the_relay_holds_no_secret_and_runs_only_on_dispatch(self) -> None:
        text = (ROOT / ".github/workflows/local-gpu-gate.yml").read_text()
        self.assertIn("on:\n  workflow_dispatch:\n", text)
        self.assertNotIn("pull_request", text)
        self.assertNotIn("workflow_run", text)
        self.assertNotIn("secrets.", text)
        self.assertNotIn("RUNPOD", text)
        self.assertIn("checks: write", text)
        self.assertIn("python3 scripts/ci/local_gpu_gate.py relay", text)
        # A branch copy of the relay must never run with `checks: write`.
        self.assertIn("if: github.ref == 'refs/heads/main'", text)
        self.assertIn("ref: main", text)

    def test_default_ci_does_not_call_the_gate(self) -> None:
        for workflow in ("ci.yml", "checks.yml", "upstream-main.yml"):
            with self.subTest(workflow):
                text = (ROOT / ".github/workflows" / workflow).read_text()
                self.assertNotIn("local_gpu_gate", text)
                self.assertNotIn("CI GPU gate", text)


class EvidenceBodyTests(unittest.TestCase):
    def test_body_has_no_absolute_home_path(self) -> None:
        home = str(Path.home())
        env = {
            "CUDARC_CUDA_VERSION": "12080",
            "TENFERRO_CUDA_ARTIFACT_CACHE": f"{home}/.cache/tenferro/t4a-cuda-artifacts",
        }
        steps = [
            ("CUDA tests", ["cargo", "test", "--manifest-path",
                            "/home/someone/work/Cargo.toml"], env),
        ]
        results = [(n, c, 0, ["test result: ok. 1 passed"]) for n, c, _ in steps]
        facts = {"gpus": "A100", "driver_cuda": "12.9", "toolkit": "12.6"}
        body = gate.evidence_body(sha=SHA, passed=True, facts=facts, env=env,
                                  results=results, steps=steps)
        self.assertNotRegex(body, r"/(?:home|Users)/[^/\s]+/")
        self.assertNotIn(home, body)
        self.assertIn("TENFERRO_CUDA_ARTIFACT_CACHE=~/.cache/tenferro/t4a-cuda-artifacts", body)
        self.assertTrue(body.startswith(gate.marker_line(SHA)))

    def test_a_failed_run_never_carries_the_pass_marker(self) -> None:
        env = {"CUDARC_CUDA_VERSION": "12080", "TENFERRO_CUDA_ARTIFACT_CACHE": "~/c"}
        steps = [("CUDA tests", ["cargo", "test"], env)]
        facts = {"gpus": "A100", "driver_cuda": "12.9", "toolkit": "12.6"}
        body = gate.evidence_body(sha=SHA, passed=False, facts=facts, env=env,
                                  results=[("CUDA tests", ["cargo", "test"], 101, [])],
                                  steps=steps)
        self.assertNotIn(gate.marker_line(SHA), body)
        self.assertTrue(body.startswith(f"<!-- local-gpu-gate:v1:{SHA}:failed -->"))

    def test_body_includes_executed_cuda_cases_when_present(self) -> None:
        env = {"CUDARC_CUDA_VERSION": "12080", "TENFERRO_CUDA_ARTIFACT_CACHE": "~/c"}
        steps = [("CUDA tests", ["cargo", "test"], env)]
        facts = {"gpus": "A100", "driver_cuda": "12.9", "toolkit": "12.6"}
        cases = [
            "in_place::cuda_in_place_rejects_imported_read_only_storage_while_owned_writable_succeeds (ok)",
            "cuda_tropical_dot_general_max_plus_and_min_plus_match_cpu (ok)",
        ]
        body = gate.evidence_body(
            sha=SHA,
            passed=True,
            facts=facts,
            env=env,
            results=[("CUDA tests", ["cargo", "test"], 0, ["test result: ok. 2 passed"])],
            steps=steps,
            cuda_cases=cases,
        )
        self.assertIn("Executed CUDA test cases (2)", body)
        for case in cases:
            self.assertIn(case, body)


if __name__ == "__main__":
    unittest.main()
