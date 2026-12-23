"""Protect the original OCI producer. Only the producer needs Actions history."""

import json
import os
import re
import subprocess

from oci import require
from project import PRODUCER, REPOSITORY

ARCHIVE = "Save approved, verified OCI manifests and layers"


def attempt_jobs(run, attempt):
    raw = subprocess.check_output(
        [
            "gh",
            "api",
            f"repos/{REPOSITORY}/actions/runs/{run}/attempts/{attempt}/jobs?per_page=100",
        ],
        timeout=15,
        stderr=subprocess.DEVNULL,
    )
    return json.loads(raw)


def first_producer():
    """On a producer rerun require evidence that no previous attempt sealed a bundle."""
    run, attempt = os.environ["GITHUB_RUN_ID"], os.environ["GITHUB_RUN_ATTEMPT"]
    require(re.fullmatch("[1-9][0-9]*", run) and re.fullmatch("[1-9][0-9]*", attempt), "bad run")
    for number in range(1, int(attempt)):
        page = attempt_jobs(run, number)
        jobs = page["jobs"]
        require(len(jobs) == page["total_count"] and jobs, "incomplete attempt history")
        producers = [j for j in jobs if j["name"] == PRODUCER]
        require(len(producers) == 1, "unknown producer history")
        job = producers[0]
        require(
            str(job["run_id"]) == run
            and job["run_attempt"] == number
            and job["head_branch"] == "main"
            and job["head_sha"] == os.environ["GITHUB_SHA"]
            and job["status"] == "completed"
            and job["conclusion"] in ("failure", "cancelled"),
            "do not rebuild a successful producer; retry only ECR / Publish",
        )
        # A failed upload can still exist on the server if the final response was lost.
        uploads = [s for s in job["steps"] if s["name"] == ARCHIVE]
        require(
            len(uploads) == 1 and uploads[0]["conclusion"] == "skipped",
            "missing or ambiguous upload history; preserve the original bundle",
        )
    return attempt


if __name__ == "__main__":
    producer = first_producer()
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        print(f"attempt={producer}", file=output)
