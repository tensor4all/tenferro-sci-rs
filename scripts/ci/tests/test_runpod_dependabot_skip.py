"""Tests of the dependabot[bot] skip in the RunPod `authorize` workflow step."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.workflow_text import job, step_script  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
WORKFLOW = ROOT / ".github" / "workflows" / "runpod-gpu-test.yml"
REPO = "tensor4all/tenferro-sci-rs"
HEAD_SHA = "a" * 40
BASE_SHA = "b" * 40


class DependabotSkipTests(unittest.TestCase):
    def run_authorize(
        self,
        files,
        pr_fail=False,
        files_fail=False,
        files_fail_after_output=False,
        author="dependabot[bot]",
    ):
        workflow = WORKFLOW.read_text(encoding="utf-8")
        script = step_script(job(workflow, "authorize"), "Check actor and PR source are allowed")
        pr = {
            "user": {"login": author},
            "head": {"repo": {"full_name": REPO}, "sha": HEAD_SHA},
            "base": {"sha": BASE_SHA},
            "state": "open",
        }
        with tempfile.TemporaryDirectory() as directory:
            temp = Path(directory)
            bin_dir = temp / "bin"
            bin_dir.mkdir()
            gh = bin_dir / "gh"
            gh.write_text(
                "#!/usr/bin/env bash\n"
                'all="$*"\n'
                'case "${all}" in\n'
                '  *"/pulls/42/files"*)\n'
                '    if [ "${FAKE_FILES_FAIL:-0}" = 1 ]; then echo "HTTP 500" >&2; exit 1; fi\n'
                '    printf "%s\\n" "${FAKE_FILES}"\n'
                '    if [ "${FAKE_FILES_FAIL_AFTER_OUTPUT:-0}" = 1 ]; then echo "HTTP 500" >&2; exit 1; fi\n'
                '    ;;\n'
                '  *"/pulls/42"*)\n'
                '    if [ "${FAKE_PR_FAIL:-0}" = 1 ]; then echo "HTTP 500" >&2; exit 1; fi\n'
                '    printf "%s\\n" "${FAKE_PR_JSON}"\n'
                '    ;;\n'
                '  *"/collaborators/"*"/permission"*)\n'
                '    printf "write\\n"\n'
                '    ;;\n'
                '  *"/orgs/tensor4all/members/"*)\n'
                '    exit 0\n'
                '    ;;\n'
                '  *"/git/ref/pull/42/merge"*)\n'
                '    printf "%s\\n" "' + HEAD_SHA + '"\n'
                '    ;;\n'
                '  *) echo "unexpected gh call: ${all}" >&2; exit 99 ;;\n'
                'esac\n',
                encoding="utf-8",
            )
            gh.chmod(gh.stat().st_mode | stat.S_IXUSR)
            output = temp / "github-output"
            output.write_text("", encoding="utf-8")
            env = {
                **os.environ,
                "PATH": f"{bin_dir}:{os.environ['PATH']}",
                "GITHUB_OUTPUT": str(output),
                "GITHUB_REPOSITORY": REPO,
                "ORG_NAME": "tensor4all",
                "EVENT_NAME": "workflow_run",
                "MANUAL_PR_NUMBER": "0",
                "MANUAL_TENFERRO_REF": "",
                "MANUAL_GATE_HEAD_SHA": "",
                "MANUAL_APPROVED_HEAD_SHA": "",
                "WORKFLOW_RUN_ACTOR": author,
                "WORKFLOW_RUN_EVENT": "pull_request",
                "WORKFLOW_RUN_PULL_REQUESTS": json.dumps(
                    [{"number": 42, "head": {"sha": HEAD_SHA}, "base": {"sha": BASE_SHA}}]
                ),
                "WORKFLOW_RUN_HEAD_SHA": HEAD_SHA,
                "DISPATCH_SENDER_LOGIN": "",
                "DISPATCH_SENDER_TYPE": "",
                "FAKE_PR_JSON": json.dumps(pr),
                "FAKE_FILES": "\n".join(files),
                "FAKE_PR_FAIL": "1" if pr_fail else "0",
                "FAKE_FILES_FAIL": "1" if files_fail else "0",
                "FAKE_FILES_FAIL_AFTER_OUTPUT": "1" if files_fail_after_output else "0",
            }
            run = subprocess.run(
                ["bash", "-c", script],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
            )
            return run, output.read_text(encoding="utf-8").splitlines()

    def test_no_gpu_lane_skips_with_notice_and_run_gpu_false(self) -> None:
        run, outputs = self.run_authorize(["README.md", ".github/workflows/ci.yml"])
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn("::notice::", run.stdout)
        self.assertIn("dependabot[bot]", run.stdout)
        self.assertIn("run_gpu=false", outputs)
        self.assertIn("local_gpu_validation=false", outputs)
        self.assertTrue(any(line.startswith("reason=") for line in outputs))
        self.assertFalse(any(line.startswith("target_head_sha=") for line in outputs))
        self.assertFalse(any(line.startswith("pr_number=") for line in outputs))

    def test_gpu_lane_needed_is_refused(self) -> None:
        run, outputs = self.run_authorize(["Cargo.lock", ".github/workflows/runpod-gpu-test.yml"])
        self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
        self.assertIn("not trusted to launch RunPod CI", run.stdout)
        self.assertNotIn("run_gpu=false", outputs)

    def test_failed_pr_read_is_refused(self) -> None:
        run, _ = self.run_authorize(["README.md"], pr_fail=True)
        self.assertNotEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_failed_changed_files_lookup_is_refused(self) -> None:
        run, outputs = self.run_authorize(["README.md"], files_fail=True)
        self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
        self.assertIn("not trusted to launch RunPod CI", run.stdout)
        self.assertNotIn("run_gpu=false", outputs)

    def test_partial_changed_files_failure_is_refused(self) -> None:
        run, outputs = self.run_authorize(["README.md"], files_fail_after_output=True)
        self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
        self.assertIn("not trusted to launch RunPod CI", run.stdout)
        self.assertNotIn("run_gpu=false", outputs)

    def test_trusted_author_failed_changed_files_lookup_fails(self) -> None:
        run, outputs = self.run_authorize(["README.md"], author="alice", files_fail=True)
        self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
        self.assertFalse(any(line.startswith("run_gpu=") for line in outputs))


if __name__ == "__main__":
    unittest.main()
