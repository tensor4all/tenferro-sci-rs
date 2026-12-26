#!/usr/bin/env python3
"""The CI gate of a pull request: every job succeeded, within the total time budget.

Environment (set by the `gate` job of `.github/workflows/ci.yml`): `NEEDS` is
`toJSON(needs)`, `BUDGET_MINUTES` the budget, and `GITHUB_REPOSITORY`,
`GITHUB_RUN_ID`, `GITHUB_RUN_ATTEMPT` name the run whose jobs `gh api` lists.

The budget covers the time from the first job start to the last job end of one
attempt. A re-run of failed jobs keeps the other jobs' old times, so such an
attempt is not measured as a whole: the latest attempt in which every job ran is
(attempt 1 if no later one re-ran all jobs), and the jobs that did run in the
current attempt must fit the budget by themselves. A re-run is therefore not
charged for the hours between attempts, and re-running only the gate cannot pass
an exceeded budget.

The job listing also holds the check runs that other workflows create on the same
commit through the API (`CI GPU gate`). They are not measured (`is_foreign`).

Standard library only.
"""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime
from typing import Callable

GATE_JOB = "CI gate"


def result_errors(needs: dict) -> list[str]:
    """What the job results (`toJSON(needs)`) forbid.

    Every job must succeed. `references` may be skipped only when the selection
    succeeded and selected nothing.
    """
    errors = []
    selected_nothing = (
        needs.get("select", {}).get("result") == "success"
        and needs["select"].get("outputs", {}).get("count") == "0"
    )
    for name, job in sorted(needs.items()):
        result = job.get("result")
        if result == "success" or (name == "references" and result == "skipped" and selected_nothing):
            continue
        errors.append(f"job `{name}` ended as {result}")
    return errors


def parse_time(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def is_foreign(job: dict) -> bool:
    """Whether a listed entry is a check run made through the API, not a job of this run.

    Such an entry has no runner, no `runs-on` labels, no steps, and a page under
    `/runs/` where a job's page is under `.../job/`. All four must be seen: an entry
    that lacks a field or differs in one counts as a job, so that no job of ours is
    dropped. (A job of ours that never got a runner keeps its labels and job page.)
    """
    return (
        "runner_id" in job
        and job["runner_id"] is None
        and job.get("labels") == []
        and job.get("steps") == []
        and "/job/" not in (job.get("html_url") or "/job/")
    )


def measured_jobs(jobs: list[dict]) -> list[dict]:
    """The jobs that ran to an end, without the gate itself and foreign check runs."""
    return [
        job
        for job in jobs
        if job["name"] != GATE_JOB
        and not is_foreign(job)
        and job.get("conclusion") not in (None, "skipped")
        and job.get("started_at")
        and job.get("completed_at")
    ]


def judged_attempt(
    attempt: int, fetch: Callable[[int], tuple[str, list[dict]]]
) -> tuple[int, list[dict], list[dict]]:
    """The latest attempt in which every job ran, its jobs, and the current attempt's own.

    `fetch(n)` returns attempt `n`'s start time and its job list. The last value holds
    the jobs that ran in attempt `attempt` itself, when that is not the judged one.
    """
    own: list[dict] = []
    for number in range(attempt, 0, -1):
        started, jobs = fetch(number)
        jobs = measured_jobs(jobs)
        ran = [job for job in jobs if parse_time(job["started_at"]) >= parse_time(started)]
        if number == 1 or (jobs and len(ran) == len(jobs)):
            return number, jobs, own if number != attempt else []
        if number == attempt:
            own = ran
    raise ValueError(f"no attempt to measure: {attempt}")


def span_report(jobs: list[dict]) -> tuple[float, list[str]]:
    """Minutes from the first start to the last end, and one line per job, longest first."""
    if not jobs:
        raise ValueError("the job list has no completed job")
    times = [(parse_time(j["started_at"]), parse_time(j["completed_at"]), j["name"]) for j in jobs]
    first = min(start for start, _, _ in times)
    span = (max(end for _, end, _ in times) - first).total_seconds() / 60
    lines = [
        f"  {(end - start).total_seconds() / 60:6.1f} min  (start +{(start - first).total_seconds() / 60:5.1f})  {name}"
        for start, end, name in sorted(times, key=lambda t: t[0] - t[1])
    ]
    return span, lines


def gh_api(path: str, *options: str) -> str:
    return subprocess.run(["gh", "api", *options, path], check=True, capture_output=True, text=True).stdout


def fetch_attempt(run: str, attempt: int) -> tuple[str, list[dict]]:
    started = json.loads(gh_api(f"{run}/attempts/{attempt}"))["run_started_at"]
    pages = json.loads(gh_api(f"{run}/attempts/{attempt}/jobs?per_page=100", "--paginate", "--slurp"))
    return started, [job for page in pages for job in page["jobs"]]


def main() -> int:
    errors = result_errors(json.loads(os.environ["NEEDS"]))
    budget = float(os.environ["BUDGET_MINUTES"])
    run = f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}"
    try:
        attempt = int(os.environ["GITHUB_RUN_ATTEMPT"])
        number, jobs, own = judged_attempt(attempt, lambda n: fetch_attempt(run, n))
        spans = [(number, *span_report(jobs))]
        if own:
            spans.append((attempt, *span_report(own)))
    except (subprocess.CalledProcessError, OSError, ValueError, KeyError) as error:
        errors.append(
            f"the time budget could not be verified ({type(error).__name__}); re-run once the API is back"
        )
    else:
        for measured, span, lines in spans:
            print(f"pipeline span {span:.1f} min of {budget:g} min (attempt {measured})")
            print("\n".join(lines))
            if span > budget:
                errors.append(
                    f"the pipeline took {span:.1f} min in attempt {measured}, above its {budget:g} min total budget "
                    "(CONTRIBUTING.md, \"CI time budget\")"
                )
    for error in errors:
        print(f"::error::{error}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
