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
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "ci_run_jobs.json"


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
        number, jobs, own = gate.judged_attempt(2, self.attempts(table))
        self.assertEqual((number, gate.span_report(jobs)[0]), (1, 50))
        self.assertEqual([job["name"] for job in own], ["b"])

    def test_a_rerun_of_only_the_gate_keeps_the_first_measurement(self) -> None:
        first = [a_job("a", "01:00", "01:50"), a_job(gate.GATE_JOB, "01:50", "01:51", "failure")]
        second = [a_job("a", "01:00", "01:50"), a_job(gate.GATE_JOB, "04:00", "04:01")]
        table = {1: ("2026-01-01T01:00:00Z", first), 2: ("2026-01-01T04:00:00Z", second)}
        self.assertEqual(gate.judged_attempt(2, self.attempts(table))[::2], (1, []))

    def test_the_jobs_of_a_partial_rerun_must_fit_the_budget_by_themselves(self) -> None:
        first = [a_job("a", "01:00", "01:10"), a_job("b", "01:00", "01:05", "failure")]
        env = {"NEEDS": json.dumps(needs()), "BUDGET_MINUTES": "45", "GITHUB_REPOSITORY": "o/r",
               "GITHUB_RUN_ID": "1", "GITHUB_RUN_ATTEMPT": "2"}
        for end, status in (("04:45", 0), ("04:46", 1)):
            with self.subTest(end=end):
                table = {1: ("2026-01-01T01:00:00Z", first),
                         2: ("2026-01-01T04:00:00Z", [first[0], a_job("b", "04:00", end)])}
                output = io.StringIO()
                with mock.patch.dict(os.environ, env), redirect_stdout(output), mock.patch.object(
                    gate, "fetch_attempt", side_effect=lambda run, n: table[n]
                ):
                    self.assertEqual(gate.main(), status)
                self.assertIn("(attempt 1)", output.getvalue())
                self.assertIn("(attempt 2)", output.getvalue())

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


class ForeignCheckRunTests(unittest.TestCase):
    """With entries of the job listing of run 51921272145, attempt 1 (PR #334), trimmed."""

    def setUp(self) -> None:
        self.jobs = json.loads(FIXTURE.read_text(encoding="utf-8"))["jobs"]
        self.gpu = [job for job in self.jobs if job["name"] == "CI GPU gate"]
        self.msrv = next(job for job in self.jobs if job["name"] == "release / msrv")

    def test_the_gpu_gate_entries_are_not_jobs(self) -> None:
        self.assertEqual(len(self.gpu), 2)
        self.assertEqual([job["name"] for job in self.jobs if gate.is_foreign(job)], ["CI GPU gate"] * 2)
        self.assertNotIn("CI GPU gate", [job["name"] for job in gate.measured_jobs(self.jobs)])

    def test_a_late_foreign_entry_does_not_stretch_the_span(self) -> None:
        span = gate.span_report(gate.measured_jobs(self.jobs))[0]
        late = dict(self.gpu[0], name="any other check", completed_at="2026-12-26T23:00:00Z")
        self.assertEqual(gate.span_report(gate.measured_jobs(self.jobs + [late]))[0], span)

    def test_an_earlier_attempts_entry_does_not_hide_a_full_rerun(self) -> None:
        rerun = dict(self.msrv, started_at="2026-12-26T12:00:00Z", completed_at="2026-12-26T12:02:00Z")
        table = {2: ("2026-12-26T11:59:00Z", [rerun, self.gpu[0]])}
        self.assertEqual(gate.judged_attempt(2, lambda n: table[n])[0], 2)

    def test_a_job_is_counted_unless_every_mark_is_present(self) -> None:
        entry = self.gpu[0]
        for field, value in (("runner_id", 0), ("runner_id", 7), ("labels", ["ubuntu-24.04"]),
                             ("steps", [{}]), ("html_url", "https://github.com/o/r/actions/runs/1/job/2")):
            with self.subTest(field=field, value=value):
                self.assertFalse(gate.is_foreign(dict(entry, **{field: value})))
        for field in ("runner_id", "labels", "steps", "html_url"):
            with self.subTest(missing=field):
                self.assertFalse(gate.is_foreign({k: v for k, v in entry.items() if k != field}))

    def test_a_job_that_never_got_a_runner_is_counted(self) -> None:
        cancelled = dict(self.msrv, conclusion="cancelled", runner_id=None, steps=[])
        self.assertEqual(gate.measured_jobs([cancelled]), [cancelled])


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
