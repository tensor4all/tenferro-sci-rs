"""Tests of scripts/ci/ci_gate.py and of the workflow jobs around it (stdlib only)."""

from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ci_gate as gate  # noqa: E402
from tests.workflow_text import job  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]


def needs(release="success", select="success", references="success", count="3"):
    return {
        "release": {"result": release, "outputs": {}},
        "select": {"result": select, "outputs": {"count": count} if select == "success" else {}},
        "references": {"result": references, "outputs": {}},
    }


def a_job(name, start, end, conclusion="success"):
    return {"name": name, "conclusion": conclusion,
            "started_at": f"2026-01-01T{start}:00Z", "completed_at": f"2026-01-01T{end}:00Z"}


class ResultTests(unittest.TestCase):
    def test_success_passes(self) -> None:
        self.assertEqual(gate.result_errors(needs()), [])

    def test_failure_and_cancellation_fail(self) -> None:
        for name in ("release", "select", "references"):
            for result in ("failure", "cancelled"):
                with self.subTest(name=name, result=result):
                    self.assertTrue(gate.result_errors(needs(**{name: result})))

    def test_references_may_be_skipped_only_for_an_empty_selection(self) -> None:
        self.assertEqual(gate.result_errors(needs(references="skipped", count="0")), [])
        self.assertTrue(gate.result_errors(needs(references="skipped")))
        self.assertTrue(gate.result_errors(needs(select="failure", references="skipped")))
        self.assertTrue(gate.result_errors(needs(release="skipped")))


class BudgetTests(unittest.TestCase):
    def test_the_span_is_first_start_to_last_end_without_the_gate(self) -> None:
        jobs = [a_job("a", "01:00", "01:10"), a_job("b", "01:05", "01:30"),
                a_job("s", "00:00", "02:00", "skipped"), a_job(gate.GATE_JOB, "03:00", "03:01")]
        span, lines = gate.span_report(gate.measured_jobs(jobs))
        self.assertEqual(span, 30)
        self.assertIn("b", lines[0])

    def attempts(self, table):
        return lambda number: table[number]

    def test_a_rerun_of_failed_jobs_is_judged_on_the_last_full_attempt(self) -> None:
        first = [a_job("a", "01:00", "01:50"), a_job("b", "01:00", "01:05", "failure")]
        second = [a_job("a", "01:00", "01:50"), a_job("b", "04:00", "04:05")]
        table = {1: ("2026-01-01T01:00:00Z", first), 2: ("2026-01-01T04:00:00Z", second)}
        number, jobs = gate.judged_attempt(2, self.attempts(table))
        self.assertEqual((number, gate.span_report(jobs)[0]), (1, 50))

    def test_a_rerun_of_only_the_gate_keeps_the_first_measurement(self) -> None:
        first = [a_job("a", "01:00", "01:50"), a_job(gate.GATE_JOB, "01:50", "01:51", "failure")]
        second = [a_job("a", "01:00", "01:50"), a_job(gate.GATE_JOB, "04:00", "04:01")]
        table = {1: ("2026-01-01T01:00:00Z", first), 2: ("2026-01-01T04:00:00Z", second)}
        self.assertEqual(gate.judged_attempt(2, self.attempts(table))[0], 1)

    def test_a_rerun_of_all_jobs_is_measured(self) -> None:
        table = {2: ("2026-01-01T04:00:00Z", [a_job("a", "04:00", "04:20")])}
        self.assertEqual(gate.judged_attempt(2, self.attempts(table))[0], 2)

    def run_main(self, minutes: int, budget: str = "45", **results):
        jobs = [a_job("a", "01:00", f"01:{minutes:02d}")]
        env = {"NEEDS": json.dumps(needs(**results)), "BUDGET_MINUTES": budget,
               "GITHUB_REPOSITORY": "o/r", "GITHUB_RUN_ID": "1", "GITHUB_RUN_ATTEMPT": "1"}
        output = io.StringIO()
        with mock.patch.dict(os.environ, env), redirect_stdout(output), mock.patch.object(
            gate, "fetch_attempt", return_value=("2026-01-01T01:00:00Z", jobs)
        ):
            return gate.main(), output.getvalue()

    def test_within_and_above_the_budget(self) -> None:
        self.assertEqual(self.run_main(45)[0], 0)
        status, output = self.run_main(46)
        self.assertEqual(status, 1)
        self.assertIn("above its 45 min", output)

    def test_a_failed_job_fails_the_gate_within_the_budget(self) -> None:
        self.assertEqual(self.run_main(5, release="failure")[0], 1)

    def test_a_failed_job_listing_fails_the_gate(self) -> None:
        env = {"NEEDS": json.dumps(needs()), "BUDGET_MINUTES": "45", "GITHUB_REPOSITORY": "o/r",
               "GITHUB_RUN_ID": "1", "GITHUB_RUN_ATTEMPT": "1"}
        with mock.patch.dict(os.environ, env), redirect_stdout(io.StringIO()), mock.patch.object(
            gate, "gh_api", side_effect=subprocess.CalledProcessError(1, "gh")
        ):
            self.assertEqual(gate.main(), 1)


class WorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")

    def test_the_gate_waits_for_every_other_job(self) -> None:
        names = re.findall(r"(?m)^  ([a-z][a-z0-9-]*):$", self.ci.split("\njobs:\n", 1)[1])
        listed = re.search(r"needs: \[(.*?)\]", job(self.ci, "gate")).group(1)
        self.assertEqual(sorted(listed.split(", ")), sorted(set(names) - {"gate"}))
        self.assertIn(f"name: {gate.GATE_JOB}\n", job(self.ci, "gate"))
        self.assertIn("always()", job(self.ci, "gate"))

    def test_reference_checks_run_through_the_runner(self) -> None:
        workflow = (ROOT / ".github/workflows/reference-checks.yml").read_text(encoding="utf-8")
        self.assertIn('run_reference_check.py "$CHECK_ID"', workflow)
        self.assertIn("fail-fast: false", workflow)

    def test_the_nightly_run_selects_every_check(self) -> None:
        workflow = (ROOT / ".github/workflows/reference-nightly.yml").read_text(encoding="utf-8")
        self.assertIn("select_reference_checks.py --all", workflow)
        self.assertIn("schedule:", workflow)


if __name__ == "__main__":
    unittest.main()
