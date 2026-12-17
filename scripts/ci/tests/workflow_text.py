"""Workflow-text helpers of the ported RunPod tests.

Copied from tensor4all/tenferro-rs scripts/ci/tests/test_runpod_cost_contracts.py
(commit 0409858e3); that file's contract tests are tenferro-rs-specific and not ported.
"""

from __future__ import annotations

import re
import textwrap


def job(workflow: str, name: str) -> str:
    body = workflow.split(f"\n  {name}:\n", 1)[1]
    match = re.search(r"\n  [a-z][a-z0-9-]*:\n", body)
    return body[: match.start()] if match else body


def steps(job_text: str) -> list[str]:
    return job_text.split("\n    steps:\n", 1)[1].split("\n      - ")[1:]


def step(workflow: str, name: str) -> str:
    body = workflow.split(f"      - name: {name}\n", 1)[1]
    body = body.split("\n      - ", 1)[0]
    # The last step of a job must not swallow the next job (e.g. the
    # `fork-pr-verdict` job that follows `ci-gpu-gate` in runpod-gpu-test.yml).
    return re.split(r"\n  [A-Za-z0-9_-]+:\n", body, maxsplit=1)[0]


def step_script(workflow: str, name: str) -> str:
    return textwrap.dedent(step(workflow, name).split("        run: |\n", 1)[1])
