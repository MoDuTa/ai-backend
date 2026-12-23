"""Reviewed main-push policy, artifact checks and immutable ECR publication."""

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import oci
from oci import require
from project import REPOSITORY, REPOSITORY_ID, TARGETS

REGION = "ap-northeast-2"
OWNER = "356139991"
MAIN = "refs/heads/main"
APPROVAL = Path(__file__).with_name("ecr-approval.json")


def unique(items):
    result = dict(items)
    require(len(result) == len(items), "duplicate JSON key")
    return result


def parse(raw):
    return json.loads(raw, object_pairs_hook=unique)


@dataclass(frozen=True)
class Plan:
    sha: str
    account: str
    role: str
    targets: dict

    @property
    def registry(self):
        return f"{self.account}.dkr.ecr.{REGION}.amazonaws.com"

    @property
    def binding(self):
        return oci.digest(
            oci.encode(
                [
                    REPOSITORY,
                    REPOSITORY_ID,
                    OWNER,
                    os.environ["GITHUB_RUN_ID"],
                    os.environ["PRODUCER_ATTEMPT"],
                    self.sha,
                    self.account,
                    self.role,
                    self.targets,
                ]
            )
        )


def plan():
    env = os.environ
    require(env.get("ECR_PUBLISH_ENABLED") == "true", "publication is disabled")
    sha = env["GITHUB_SHA"]
    event = parse(Path(env["GITHUB_EVENT_PATH"]).read_bytes())
    repo = event["repository"]
    require(
        env["GITHUB_SERVER_URL"] == "https://github.com"
        and env["GITHUB_EVENT_NAME"] == "push"
        and re.fullmatch("[1-9][0-9]*", env["GITHUB_RUN_ID"])
        and re.fullmatch("[1-9][0-9]*", env["PRODUCER_ATTEMPT"])
        and re.fullmatch("[1-9][0-9]*", env["GITHUB_RUN_ATTEMPT"])
        and int(env["PRODUCER_ATTEMPT"]) <= int(env["GITHUB_RUN_ATTEMPT"])
        and event["deleted"] is False
        and env["GITHUB_REF"] == event["ref"] == MAIN
        and env["GITHUB_REF_PROTECTED"] == "true"
        and repo["fork"] is False
        and repo["full_name"] == env["GITHUB_REPOSITORY"] == REPOSITORY
        and str(repo["id"]) == env["GITHUB_REPOSITORY_ID"] == REPOSITORY_ID
        and str(repo["owner"]["id"]) == env["GITHUB_REPOSITORY_OWNER_ID"] == OWNER
        and re.fullmatch("[0-9a-f]{40}", sha)
        and sha != "0" * 40
        and sha == event["after"],
        "expected original protected main push",
    )
    approved = parse(APPROVAL.read_bytes())
    account = env["ECR_ACCOUNT_ID"]
    role = f"arn:aws:iam::{account}:role/moduta-demo-github-ecr-{REPOSITORY.split('/')[1]}"
    require(
        set(approved) == {"repository", "account_id", "targets"}
        and approved["repository"] == REPOSITORY
        and approved["account_id"] == account
        and re.fullmatch("[0-9]{12}", account)
        and env["ECR_ROLE_ARN"] == role,
        "unapproved repository, account or role",
    )
    mapping = approved["targets"]
    require(
        isinstance(mapping, dict)
        and mapping
        and all(
            name in TARGETS
            and isinstance(key, str)
            and len("moduta/demo/" + key) <= 256
            and re.fullmatch("[a-z0-9]+(-[a-z0-9]+)*", key)
            for name, key in mapping.items()
        )
        and len(set(mapping.values())) == len(mapping),
        "missing or invalid target approval",
    )
    requested = parse(env["ECR_PUBLISH_TARGETS"])
    require(
        isinstance(requested, list)
        and requested
        and all(isinstance(n, str) and n in mapping for n in requested)
        and len(set(requested)) == len(requested),
        "select distinct approved targets",
    )
    return Plan(sha, account, role, {n: mapping[n] for n in requested})


# Keep two minutes of the 30 minute Job for cleanup, reporting and runner overhead.
QUERY_SECONDS = 30
COPY_SECONDS = 600
WORK_SECONDS = 28 * 60


class BudgetExhausted(Exception):
    pass


def timeout(limit, reserve=0):
    elapsed = time.time() - int(os.environ["PUBLISH_STARTED"])
    if elapsed < 0 or WORK_SECONDS - elapsed - reserve < 1:
        raise BudgetExhausted
    return min(limit, WORK_SECONDS - elapsed - reserve)


def aws(*args):
    return subprocess.check_output(
        ["aws", "--region", REGION, "--output", "json", *args],
        timeout=timeout(QUERY_SECONDS),
        stderr=subprocess.DEVNULL,
    )


def lookup(job, repository):
    result = parse(
        aws(
            "ecr",
            "batch-get-image",
            "--registry-id",
            job.account,
            "--repository-name",
            repository,
            "--image-ids",
            "imageTag=" + job.sha,
        )
    )
    images, failures = result["images"], result["failures"]
    require(isinstance(images, list) and isinstance(failures, list), "bad ECR response")
    if len(failures) == 1 and not images:
        failure = failures[0]
        require(
            failure["failureCode"] == "ImageNotFound"
            and failure["imageId"] == {"imageTag": job.sha}
            and failure.get("registryId", job.account) == job.account
            and failure.get("repositoryName", repository) == repository,
            "lookup failed",
        )
        return None
    require(len(images) == 1 and not failures, "ambiguous ECR lookup")
    item = images[0]
    key = item["imageId"]
    require(
        item["registryId"] == job.account
        and item["repositoryName"] == repository
        and key["imageTag"] == job.sha
        and re.fullmatch("sha256:[0-9a-f]{64}", key["imageDigest"]),
        "response does not identify the requested image",
    )
    return key["imageDigest"]


def copy_image(job, root, name, reference):
    # Never put the password on the command line, in the workspace or in the job log.
    with tempfile.TemporaryDirectory() as folder:
        auth = str(Path(folder, "auth.json"))
        password = aws("ecr", "get-login-password")
        subprocess.run(
            [
                "skopeo",
                "login",
                "--authfile",
                auth,
                "--username",
                "AWS",
                "--password-stdin",
                job.registry,
            ],
            input=password,
            timeout=timeout(QUERY_SECONDS),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        try:
            return subprocess.run(
                [
                    "skopeo",
                    "copy",
                    "--preserve-digests",
                    "--dest-authfile",
                    auth,
                    f"oci:{root}:{name}",
                    f"docker://{reference}",
                ],
                timeout=timeout(COPY_SECONDS, reserve=QUERY_SECONDS),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            ).returncode
        except subprocess.TimeoutExpired:
            # The registry may have committed the manifest before the client timed out.
            return None


def publish_one(job, root, name, expected):
    repository = "moduta/demo/" + job.targets[name]
    reference = f"{job.registry}/{repository}:{job.sha}"
    remote = lookup(job, repository)
    if remote is not None:
        require(remote == expected, "immutable SHA tag already points to another manifest")
        return "already present"
    status = copy_image(job, root, name, reference)
    # A concurrent immutable push may win. Never assume success from an exit code.
    require(lookup(job, repository) == expected, "missing or different manifest after copy")
    if status is None:
        return "confirmed after timeout"
    return "published" if status == 0 else "concurrent match"


def publish(job, root, manifests):
    try:
        account = parse(aws("sts", "get-caller-identity"))["Account"]
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError, BudgetExhausted):
        raise ValueError("caller account not verified") from None
    require(account == job.account, "caller account mismatch")
    failed = []
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as report:
        for name, expected in manifests.items():
            status = "failed"
            try:
                timeout(QUERY_SECONDS)
                status = "unconfirmed"
                status = publish_one(job, root, name, expected)
            except BudgetExhausted:
                status = "not attempted (deadline)" if status == "failed" else "unconfirmed (deadline)"
                failed.append(name)
            except subprocess.TimeoutExpired:
                status = "unconfirmed (timeout)"
                failed.append(name)
            except (ValueError, KeyError, TypeError, OSError, subprocess.CalledProcessError):
                status = "failed"
                failed.append(name)
            if name in failed:
                print(f"::error::{name} publication {status}")
            print(
                f"- {name} {job.registry}/moduta/demo/{job.targets[name]}:{job.sha} "
                f"{oci.PLATFORM} {expected} — {status}",
                file=report,
                flush=True,
            )
    require(not failed, f"failed targets: {failed}")


def main(mode):
    job = plan()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    require(head == job.sha, "checkout mismatch")
    root = Path(os.environ["RUNNER_TEMP"], "verified-oci")
    manifests = oci.verify(root, os.environ["INDEX_DIGEST"], job.targets, job.sha, job.binding)
    if mode == "verify":
        with open(os.environ["GITHUB_OUTPUT"], "a") as output:
            print(f"role={job.role}\naccount={job.account}", file=output)
    elif mode == "publish":
        publish(job, root, manifests)
    else:
        raise ValueError("expected verify or publish")


if __name__ == "__main__":
    main(sys.argv[1])
