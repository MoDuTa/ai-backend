"""Offline tests against the real workflow gates and publication code."""

import gzip
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import ecr
import images
import oci
import recovery
from project import REPOSITORY, REPOSITORY_ID, TARGETS

SHA = "a1" * 20
ACCOUNT = "123456789012"
NAME = TARGETS[0]
KEY = "synthetic-key"
REPO = "moduta/demo/" + KEY
ROLE = "arn:aws:iam::" + ACCOUNT + ":role/moduta-demo-github-ecr-" + REPOSITORY.split("/")[1]
WORKFLOW = ".github/workflows/ci.yml"
BUILD = "docker"
NEEDS = ["quality", "docker"]


class Workflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Read real YAML using the standard Ruby runtime on macOS and Ubuntu runners.
        cls.workflow = json.loads(
            subprocess.check_output(
                [
                    "ruby",
                    "-ryaml",
                    "-rjson",
                    "-e",
                    "puts JSON.generate(YAML.safe_load(File.read(ARGV[0])))",
                    WORKFLOW,
                ]
            )
        )
        cls.jobs = cls.workflow["jobs"]
        cls.job = cls.jobs["publish"]
        cls.steps = {s.get("id"): s for s in cls.jobs[BUILD]["steps"]}

    def test_triggers_and_dependencies(self):
        triggers = self.workflow.get("on", self.workflow.get("true"))
        self.assertEqual(set(triggers), {"pull_request", "push"})
        self.assertEqual(triggers["pull_request"]["branches"], ["develop", "main"])
        self.assertIn("main", triggers["push"]["branches"])
        self.assertEqual(self.job["needs"], NEEDS)
        self.assertEqual(self.steps["images"]["run"], "python3 -B ci/images.py")
        self.assertTrue(any(s.get("run") == "python3 -B ci/checks.py" for s in self.jobs[BUILD]["steps"]))

    def test_no_oidc_outside_publish(self):
        self.assertEqual(self.workflow["permissions"], {"contents": "read"})
        for key, job in self.jobs.items():
            self.assertNotIn("environment", job)
            permissions = dict(self.workflow["permissions"])
            if key == BUILD:
                permissions["actions"] = "read"
            if key == "publish":
                permissions["id-token"] = "write"
            self.assertEqual(job.get("permissions", self.workflow["permissions"]), permissions)
            for step in job["steps"]:
                if "uses" in step:
                    self.assertRegex(step["uses"], r"^[\w/-]+@[a-f0-9]{40}$")
                if key != "publish":
                    self.assertNotIn("aws-actions/", str(step))
                    self.assertNotIn("ci/ecr.py publish", str(step))

    def test_real_gate_requires_every_condition(self):
        # Require an AND of these exact terms. No alternative or fallback paths.
        gate = self.job["if"]
        prepare = self.steps["images"]["env"]["PREPARE_ECR"].strip()
        terms = {
            "github.event_name == 'push'",
            "github.ref == 'refs/heads/main'",
            "github.ref_protected",
            "github.event.deleted == false",
            "github.event.after == github.sha",
            "github.event.repository.fork == false",
            f"github.repository == '{REPOSITORY}'",
            f"github.repository_id == '{REPOSITORY_ID}'",
            "github.repository_owner_id == '356139991'",
            "vars.ECR_PUBLISH_ENABLED == 'true'",
        }
        self.assertEqual(
            set(map(str.strip, prepare.removeprefix("${{").removesuffix("}}").split("&&"))), terms
        )
        terms.update(
            {
                "success()",
                "!cancelled()",
                f"needs.{BUILD}.outputs.producer != ''",
                f"needs.{BUILD}.outputs.index != ''",
                f"needs.{BUILD}.outputs.artifact != ''",
            }
        )
        terms.update(f"needs.{key}.result == 'success'" for key in NEEDS)
        self.assertEqual(set(map(str.strip, gate.split("&&"))), terms)

    def test_cancelled_failed_or_skipped_job_never_reaches_publish(self):
        # Interpret the actual AND guard, changing only the runner's status inputs.
        terms = [term.strip() for term in self.job["if"].split("&&")]
        for job in NEEDS:
            for state in ("failure", "skipped", "cancelled"):
                inputs = {term: True for term in terms}
                inputs[f"needs.{job}.result == 'success'"] = state == "success"
                inputs["!cancelled()"] = state != "cancelled"
                self.assertFalse(all(inputs[term] for term in terms))
        self.assertNotIn("continue-on-error", str(self.jobs[BUILD]))

    def test_artifact_before_auth_no_rebuild(self):
        steps = self.job["steps"]
        download = next(s for s in steps if "download-artifact@" in s.get("uses", ""))
        auth = next(s for s in steps if "configure-aws-credentials@" in s.get("uses", ""))
        guard = next(s for s in steps if s.get("run") == "python3 -B ci/ecr.py verify")
        self.assertLess(steps.index(download), steps.index(guard))
        self.assertLess(steps.index(guard), steps.index(auth))
        self.assertEqual(steps[-1]["run"], "python3 -B ci/ecr.py publish")
        self.assertEqual(auth["with"]["audience"], "sts.amazonaws.com")
        self.assertEqual(auth["with"]["role-to-assume"], "${{ steps.verified.outputs.role }}")
        self.assertNotIn("run-id", download["with"])
        self.assertNotIn("github-token", download["with"])
        self.assertEqual(download["with"]["digest-mismatch"], "error")
        self.assertIn(f"needs.{BUILD}.outputs.artifact", download["with"]["artifact-ids"])
        self.assertNotRegex(str(steps), "docker build|images.py|actions/cache|secrets\\.")


    def test_bundle_identity_and_lifetime(self):
        producer = self.jobs[BUILD]
        upload = self.steps["archive"]["with"]
        self.assertEqual(upload["retention-days"], 7)
        self.assertIn("github.run_id", upload["name"])
        self.assertNotIn("github.run_attempt", upload["name"])
        self.assertFalse(upload.get("overwrite", False))
        self.assertEqual(self.steps["origin"]["run"], "python3 -B ci/recovery.py")
        self.assertEqual(producer["outputs"]["artifact"], "${{ steps.archive.outputs.artifact-id }}")
        self.assertEqual(producer["outputs"]["index"], "${{ steps.images.outputs.index }}")
        self.assertEqual(producer["outputs"]["producer"], "${{ steps.origin.outputs.attempt }}")
        self.assertEqual(self.job["env"]["INDEX_DIGEST"], "${{ needs." + BUILD + ".outputs.index }}")
        self.assertEqual(
            self.job["env"]["PRODUCER_ATTEMPT"], "${{ needs." + BUILD + ".outputs.producer }}"
        )
        self.assertLess(ecr.WORK_SECONDS, self.job["timeout-minutes"] * 60)


class Publisher(unittest.TestCase):
    def setUp(self):
        output = redirect_stdout(io.StringIO())
        output.__enter__()
        self.addCleanup(output.__exit__, None, None, None)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.event = {
            "deleted": False,
            "ref": ecr.MAIN,
            "after": SHA,
            "repository": {
                "full_name": REPOSITORY,
                "id": int(REPOSITORY_ID),
                "owner": {"id": 356139991},
                "fork": False,
            },
        }
        event = self.path / "event.json"
        event.write_bytes(oci.encode(self.event))
        self.approval = self.path / "reviewed.json"
        self.reviewed = {"repository": REPOSITORY, "account_id": ACCOUNT, "targets": {NAME: KEY}}
        self.approval.write_bytes(oci.encode(self.reviewed))
        env = {
            "GITHUB_SHA": SHA,
            "GITHUB_EVENT_NAME": "push",
            "GITHUB_REF": ecr.MAIN,
            "GITHUB_REPOSITORY": REPOSITORY,
            "GITHUB_REPOSITORY_OWNER_ID": "356139991",
            "GITHUB_REPOSITORY_ID": REPOSITORY_ID,
            "GITHUB_EVENT_PATH": str(event),
            "GITHUB_REF_PROTECTED": "true",
            "GITHUB_RUN_ID": "100",
            "GITHUB_RUN_ATTEMPT": "1",
            "PRODUCER_ATTEMPT": "1",
            "PUBLISH_STARTED": str(int(time.time())),
            "GITHUB_STEP_SUMMARY": str(self.path / "summary"),
            "GITHUB_OUTPUT": str(self.path / "outputs"),
            "GITHUB_SERVER_URL": "https://github.com",
            "RUNNER_TEMP": str(self.path),
            "ECR_ACCOUNT_ID": ACCOUNT,
            "ECR_ROLE_ARN": ROLE,
            "ECR_PUBLISH_ENABLED": "true",
            "ECR_PUBLISH_TARGETS": json.dumps([NAME]),
        }
        for context in (
            patch.dict(os.environ, env, clear=True),
            patch.object(ecr, "APPROVAL", self.approval),
            patch("socket.socket", side_effect=AssertionError("no network")),
        ):
            context.start()
            self.addCleanup(context.stop)
        self.job = ecr.plan()
        self.root = self.path / "verified-oci"
        self.layer = oci.put(self.root, b"fixture", "layer.v1.tar+gzip")
        self.config = {
            "os": "linux",
            "architecture": "amd64",
            "rootfs": {"diff_ids": ["test"]},
            "config": {"Labels": {oci.REV: SHA, oci.TARGET: NAME}},
        }
        self.seal()
        self.responses = []
        self.commands = []
        self.account = ACCOUNT
        self.status = 0
        for method, fake in (("check_output", self.read), ("run", self.run_client)):
            stub = patch.object(subprocess, method, side_effect=fake)
            stub.start()
            self.addCleanup(stub.stop)

    def seal(self):
        cfg = oci.put(self.root, oci.encode(self.config), "config.v1+json")
        desc = oci.put(self.root, oci.encode({"config": cfg, "layers": [self.layer]}), "manifest.v1+json")
        desc["annotations"] = {oci.REF: NAME}
        self.expected = desc["digest"]
        os.environ["INDEX_DIGEST"] = oci.seal(self.root, [desc], self.job.binding)

    def read(self, cmd, **kwargs):
        if cmd == ["git", "rev-parse", "HEAD"]:
            return SHA
        self.assertGreater(kwargs["timeout"], 0)
        self.assertLessEqual(kwargs["timeout"], 30)
        self.assertEqual(cmd[:5], ["aws", "--region", "ap-northeast-2", "--output", "json"])
        self.commands.append(cmd[6])
        if cmd[5:] == ["sts", "get-caller-identity"]:
            return oci.encode({"Account": self.account})
        if cmd[5:] == ["ecr", "get-login-password"]:
            return b"fixture"
        self.assertEqual(
            cmd[5:],
            [
                "ecr",
                "batch-get-image",
                "--registry-id",
                ACCOUNT,
                "--repository-name",
                REPO,
                "--image-ids",
                "imageTag=" + SHA,
            ],
        )
        result = self.responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result if isinstance(result, bytes) else oci.encode(result)

    def run_client(self, cmd, **kwargs):
        self.assertEqual(cmd[0], "skopeo")
        self.commands.append(cmd[1])
        self.assertGreater(kwargs["timeout"], 0)
        self.assertLessEqual(kwargs["timeout"], 600)
        if cmd[1] == "copy":
            self.assertGreater(kwargs["timeout"], 30)
        if getattr(self, "timeout_command", None) == cmd[1]:
            if cmd[1] == "login":
                self.auth = Path(cmd[cmd.index("--authfile") + 1])
                self.auth.touch()
            raise subprocess.TimeoutExpired(cmd, 10, stderr=b"private-failure")
        if cmd[1] == "login":
            self.assertEqual(kwargs["input"], b"fixture")
            self.assertIn("--password-stdin", cmd)
            self.assertEqual(cmd[-1], self.job.registry)
            self.auth = Path(cmd[cmd.index("--authfile") + 1])
            self.auth.touch()
        else:
            self.assertEqual(cmd[1], "copy")
            self.assertIn("--preserve-digests", cmd)
            self.assertEqual(
                cmd[-2:], [f"oci:{self.root}:{NAME}", f"docker://{self.job.registry}/{REPO}:{SHA}"]
            )
            self.assertTrue(self.auth.is_file())
        return subprocess.CompletedProcess(cmd, self.status)

    def found(self, key=None):
        return {
            "images": [
                {
                    "registryId": ACCOUNT,
                    "repositoryName": REPO,
                    "imageId": {"imageTag": SHA, "imageDigest": key or self.expected},
                }
            ],
            "failures": [],
        }

    def absent(self):
        return {
            "images": [],
            "failures": [{"imageId": {"imageTag": SHA}, "failureCode": "ImageNotFound"}],
        }

    def denied(self):
        with self.assertRaises((KeyError, ValueError, TypeError)):
            ecr.main("publish")
        self.assertEqual(self.commands, [])

    def test_disabled_or_missing(self):
        for value in ("", "false", "TRUE"):
            with patch.dict(os.environ, ECR_PUBLISH_ENABLED=value):
                self.denied()
        del os.environ["ECR_PUBLISH_ENABLED"]
        self.denied()

    def test_wrong_event_or_origin(self):
        for key, value in [
            ("GITHUB_EVENT_NAME", "pull_request"),
            ("GITHUB_EVENT_NAME", "workflow_dispatch"),
            ("GITHUB_REF", "refs/tags/main"),
            ("GITHUB_REF", "refs/heads/develop"),
            ("GITHUB_REF", "refs/heads/feature"),
            ("GITHUB_REF_PROTECTED", "false"),
            ("GITHUB_REPOSITORY", "fork/backend"),
            ("GITHUB_REPOSITORY_ID", "1"),
            ("GITHUB_REPOSITORY_OWNER_ID", "2"),
            ("GITHUB_SERVER_URL", "https://invalid"),
        ]:
            with self.subTest(key=key, value=value), patch.dict(os.environ, {key: value}):
                self.denied()

    def test_deleted_fork_or_stale(self):
        for event in (
            dict(self.event, deleted=True),
            dict(self.event, after="b" * 40),
            dict(self.event, repository=dict(self.event["repository"], fork=True)),
        ):
            Path(os.environ["GITHUB_EVENT_PATH"]).write_bytes(oci.encode(event))
            self.denied()

    def test_full_sha_only(self):
        for tag in ("latest", "a" * 7, "0" * 40, "custom", "F" * 40):
            Path(os.environ["GITHUB_EVENT_PATH"]).write_bytes(oci.encode(dict(self.event, after=tag)))
            with patch.dict(os.environ, GITHUB_SHA=tag):
                self.denied()

    def test_wrong_role_or_account(self):
        for key, value in [
            ("ECR_ACCOUNT_ID", "123"),
            ("ECR_ACCOUNT_ID", "999999999999"),
            ("ECR_ROLE_ARN", ROLE + "-other"),
            ("ECR_ROLE_ARN", ""),
        ]:
            with patch.dict(os.environ, {key: value}):
                self.denied()

    def test_reviewed_mapping_only(self):
        for mapping in (
            {},
            {"other-target": KEY},
            {NAME: None},
            {NAME: "*"},
            {NAME: ""},
            {NAME: "path/web"},
            {NAME: "https://host"},
            {NAME: "../escape"},
            {NAME: "x;echo"},
            {NAME: "A"},
            {NAME: "a" * 245},
        ):
            self.approval.write_bytes(oci.encode(dict(self.reviewed, targets=mapping)))
            with self.assertRaises(ValueError):
                ecr.plan()
        self.approval.write_bytes(oci.encode(dict(self.reviewed, repository="MoDuTa/other")))
        self.denied()

    def test_duplicate_or_unapproved_request(self):
        for request in ([], [NAME, NAME], [NAME, "other-target"], ["*"], {}, None, [None]):
            with patch.dict(os.environ, ECR_PUBLISH_TARGETS=json.dumps(request)):
                self.denied()
        with self.assertRaises(ValueError):
            ecr.parse('{"target":"one","target":"two"}')

    def test_binding_and_index(self):
        for value in ({"GITHUB_RUN_ID": "99"}, {"INDEX_DIGEST": "sha256:" + SHA}):
            with patch.dict(os.environ, value):
                self.denied()
        self.approval.write_bytes(oci.encode(dict(self.reviewed, targets={NAME: "changed"})))
        self.denied()

    def test_docker_index_binds_config_by_digest(self):
        from tarfile import TarFile, TarInfo

        temporary = io.BytesIO()
        with TarFile(fileobj=temporary, mode="w") as archive:

            def add(data):
                payload = oci.encode(data)
                key = oci.digest(payload)
                member = TarInfo("blobs/sha256/" + key[7:])
                member.size = len(payload)
                archive.addfile(member, io.BytesIO(payload))
                return key

            tag = add({"config": {"digest": self.expected}})
            index = add(
                {
                    "manifests": [
                        {"platform": {"os": "unknown", "architecture": "unknown"}},
                        {"platform": {"os": "linux", "architecture": "amd64"}, "digest": tag},
                    ]
                }
            )
        temporary.seek(0)
        with TarFile(fileobj=temporary) as archive:
            self.assertEqual(oci.config_digest(archive, index), self.expected)
            self.assertEqual(oci.config_digest(archive, tag), self.expected)

    def test_tampered_layer(self):
        oci.blob(self.root, self.layer["digest"]).write_bytes(b"changed")
        self.denied()

    def test_wrong_platform_and_labels(self):
        self.config["architecture"] = "arm64"
        self.seal()
        self.denied()
        self.config["architecture"] = "amd64"
        for key in (oci.REV, oci.TARGET):
            with patch.dict(self.config["config"]["Labels"], {key: "changed"}):
                self.seal()
                self.denied()

    def test_caller_mismatch(self):
        self.account = "999999999999"
        with self.assertRaises(ValueError):
            ecr.main("publish")
        self.assertEqual(self.commands, ["get-caller-identity"])

    def test_approved_main_absent_then_confirmed(self):
        ecr.main("verify")
        self.assertEqual(self.commands, [])
        self.responses = [self.absent(), self.found()]
        ecr.main("publish")
        self.assertEqual(
            self.commands,
            [
                "get-caller-identity",
                "batch-get-image",
                "get-login-password",
                "login",
                "copy",
                "batch-get-image",
            ],
        )
        self.assertFalse(self.auth.exists())
        self.assertIn(self.expected, (self.path / "summary").read_text())

    def test_same_digest_skips_login(self):
        self.responses = [self.found()]
        ecr.main("publish")
        self.assertEqual(self.commands, ["get-caller-identity", "batch-get-image"])

    def test_collision_or_invalid_lookup(self):
        bad = self.absent()
        bad["failures"][0]["failureCode"] = "AccessDenied"
        wrong = self.absent()
        wrong["failures"][0]["imageId"]["imageTag"] = "latest"
        for response in (
            self.found(oci.digest(b"other")),
            bad,
            wrong,
            dict(self.absent(), images=self.found()["images"]),
            {"images": [], "failures": []},
            {},
            {"images": None, "failures": []},
            subprocess.CalledProcessError(1, "aws"),
        ):
            with self.subTest(reply=response):
                self.responses = [response]
                with self.assertRaises(ValueError):
                    ecr.main("publish")
                self.assertNotIn("get-login-password", self.commands)

    def test_failed_copy_with_concurrent_match(self):
        self.status = 1
        self.responses = [self.absent(), self.found()]
        ecr.main("publish")
        self.assertIn("concurrent match", (self.path / "summary").read_text())

    def test_verify_after_copy_even_on_zero_exit(self):
        for status in (0, 1):
            self.status = status
            for reply in (self.absent(), self.found(oci.digest(b"wrong"))):
                self.responses = [self.absent(), reply]
                with self.assertRaises(ValueError):
                    ecr.main("publish")
                self.assertFalse(self.auth.exists())

    def test_partial_selection_and_retry(self):
        next_name = TARGETS[1]
        self.reviewed["targets"][next_name] = KEY
        self.approval.write_bytes(oci.encode(self.reviewed))
        with self.assertRaises(ValueError):
            ecr.plan()
        self.reviewed["targets"][next_name] = "second-key"
        self.approval.write_bytes(oci.encode(self.reviewed))
        self.assertEqual(ecr.plan().targets, {NAME: KEY})
        os.environ["ECR_PUBLISH_TARGETS"] = json.dumps([NAME, next_name])
        job = ecr.plan()
        manifests = {NAME: self.expected, next_name: oci.digest(b"second")}
        with (
            patch.object(
                ecr,
                "lookup",
                side_effect=[self.expected, ValueError(), self.expected, None, manifests[next_name]],
            ),
            patch.object(ecr, "copy_image", return_value=0) as copy,
        ):
            with self.assertRaises(ValueError):
                ecr.publish(job, self.root, manifests)
            copy.assert_not_called()
            ecr.publish(job, self.root, manifests)
            copy.assert_called_once()
            self.assertEqual(copy.call_args.args[2], next_name)



    def test_producer_history(self):
        self.assertEqual(recovery.first_producer(), "1")
        os.environ["GITHUB_RUN_ATTEMPT"] = "2"
        upload = {"name": recovery.ARCHIVE, "conclusion": "skipped"}
        job = {
            "run_id": 100,
            "run_attempt": 1,
            "head_branch": "main",
            "head_sha": SHA,
            "name": recovery.PRODUCER,
            "status": "completed",
            "conclusion": "failure",
            "steps": [upload],
        }
        page = {"total_count": 1, "jobs": [job]}
        with patch.object(recovery, "attempt_jobs", return_value=page) as history:
            self.assertEqual(recovery.first_producer(), "2")
            history.assert_called_once_with("100", 1)
            for field, value in [
                ("name", "other"),
                ("conclusion", "success"),
                ("run_id", 101),
                ("head_sha", "b" * 40),
                ("head_branch", "develop"),
                ("run_attempt", 2),
                ("status", "in_progress"),
                ("steps", []),
            ]:
                with patch.dict(job, {field: value}), self.assertRaises(ValueError):
                    recovery.first_producer()
            with patch.dict(page, total_count=2), self.assertRaises(ValueError):
                recovery.first_producer()
            for result in ("success", "cancelled", None):
                with patch.dict(upload, conclusion=result), self.assertRaises(ValueError):
                    recovery.first_producer()
        self.assertEqual(self.commands, [])

    def test_upload_failure_cannot_prove_the_bundle_was_not_saved(self):
        # The artifact service may have sealed the upload before the response was lost.
        job = {
            "run_id": 100,
            "run_attempt": 1,
            "head_branch": "main",
            "head_sha": SHA,
            "name": recovery.PRODUCER,
            "status": "completed",
            "conclusion": "failure",
            "steps": [{"name": recovery.ARCHIVE, "conclusion": "failure"}],
        }
        page = {"total_count": 1, "jobs": [job]}
        with (
            patch.dict(os.environ, GITHUB_RUN_ATTEMPT="2"),
            patch.object(recovery, "attempt_jobs", return_value=page),
            self.assertRaisesRegex(ValueError, "preserve the original bundle"),
        ):
            recovery.first_producer()
        self.assertEqual(self.commands, [])

    def test_expiry_and_provenance_before_authentication(self):
        now = int(time.time())
        with patch.object(time, "time", return_value=now):
            self.seal()
        with patch.object(time, "time", return_value=now + 7 * 86400):
            self.denied()
        with patch.dict(os.environ, GITHUB_RUN_ATTEMPT="2", PRODUCER_ATTEMPT="2"):
            self.denied()
        with patch.dict(os.environ, GITHUB_RUN_ID="777"):
            self.denied()
        for field in ("PRODUCER_ATTEMPT", "GITHUB_RUN_ATTEMPT", "INDEX_DIGEST"):
            with patch.dict(os.environ, {field: ""}):
                self.denied()
        (self.root / "index.json").unlink()
        with self.assertRaises(FileNotFoundError):
            ecr.main("verify")
        self.assertEqual(self.commands, [])

    def test_new_build_cannot_replace_original_index(self):
        original = os.environ["INDEX_DIGEST"]
        self.config["config"]["Labels"]["rebuilt"] = "1"
        self.seal()
        self.assertNotEqual(os.environ["INDEX_DIGEST"], original)
        os.environ["INDEX_DIGEST"] = original
        self.denied()

    def test_bad_cli_response_never_starts_upload(self):
        for response in (b"{", b'{"images":[],"images":[],"failures":[]}', b"null"):
            self.responses = [response]
            with self.assertRaises(ValueError):
                ecr.main("publish")
        for key in ("registryId", "repositoryName"):
            response = self.absent()
            response["failures"][0][key] = "wrong"
            self.responses = [response]
            with self.assertRaises(ValueError):
                ecr.main("publish")
        self.assertNotIn("get-login-password", self.commands)

    def test_account_timeout_stops_all(self):
        with (
            patch.object(subprocess, "check_output", side_effect=self.timeout_at("get-caller-identity")),
            self.assertRaisesRegex(ValueError, "account not verified"),
        ):
            ecr.publish(self.job, self.root, {NAME: self.expected})
        self.assertEqual(self.commands, [])

    def timeout_at(self, command):
        def read(cmd, **kwargs):
            if command in cmd:
                raise subprocess.TimeoutExpired(cmd, 30, stderr=b"private-failure")
            return self.read(cmd, **kwargs)

        return read

    def test_query_password_and_login_timeouts(self):
        for command in ("batch-get-image", "get-login-password", "login"):
            self.commands.clear()
            self.responses = [self.absent()]
            with (
                patch.object(subprocess, "check_output", side_effect=self.timeout_at(command)),
                patch.object(self, "timeout_command", command, create=True),
                self.assertRaises(ValueError),
            ):
                ecr.main("publish")
            self.assertNotIn("copy", self.commands)
            summary = (self.path / "summary").read_text()
            self.assertIn("timeout", summary)
            self.assertNotIn("private-failure", summary)
        self.assertFalse(self.auth.exists())

    def test_lost_copy_response_requires_exact_recheck(self):
        self.timeout_command = "copy"
        self.responses = [self.absent(), self.found()]
        ecr.main("publish")
        self.assertIn("confirmed after timeout", (self.path / "summary").read_text())
        self.assertFalse(self.auth.exists())
        self.responses = [self.found()]
        ecr.main("publish")
        self.assertEqual(self.commands.count("copy"), 1)
        for reply in (
            self.found(oci.digest(b"collision")),
            self.absent(),
            subprocess.TimeoutExpired("lookup", 30),
            subprocess.CalledProcessError(1, "lookup"),
        ):
            self.responses = [self.absent(), reply]
            with self.assertRaises(ValueError):
                ecr.main("publish")
            self.assertFalse(self.auth.exists())

    def test_budget_records_unattempted_targets(self):
        with (
            patch.object(time, "time", side_effect=[100, 100 + ecr.WORK_SECONDS]),
            patch.dict(os.environ, PUBLISH_STARTED="100"),
            self.assertRaises(ValueError),
        ):
            ecr.publish(self.job, self.root, {NAME: self.expected})
        self.assertEqual(self.commands, ["get-caller-identity"])
        self.assertIn("not attempted (deadline)", (self.path / "summary").read_text())

    def test_changed_config_and_manifest_are_rejected(self):
        manifest = json.loads((self.root / "index.json").read_bytes())["manifests"][0]
        for desc in (manifest, json.loads(oci.blob(self.root, manifest["digest"]).read_bytes())["config"]):
            path = oci.blob(self.root, desc["digest"])
            original = path.read_bytes()
            path.write_bytes(b"x" * len(original))
            self.denied()
            path.write_bytes(original)


    def test_restore_first_bundle_after_partial_publish(self):
        # One real OCI layout, two valid images. The retry starts in an empty runner.
        second = TARGETS[1]
        self.reviewed["targets"][second] = "second-key"
        self.approval.write_bytes(oci.encode(self.reviewed))
        os.environ["ECR_PUBLISH_TARGETS"] = json.dumps([NAME, second])
        job = ecr.plan()
        layer = io.BytesIO()
        with tarfile.open(fileobj=layer, mode="w") as archive:
            archive.addfile(tarfile.TarInfo("empty"))
        data = layer.getvalue()
        root = self.path / "producer"
        part = oci.put(root, gzip.compress(data, mtime=0), "layer.v1.tar+gzip")
        descriptors = []
        expected = {}
        for name, key in job.targets.items():
            config = {
                "os": "linux",
                "architecture": "amd64",
                "rootfs": {"type": "layers", "diff_ids": [oci.digest(data)]},
                "config": {"Labels": {oci.REV: SHA, oci.TARGET: name}},
            }
            manifest = {
                "schemaVersion": 2,
                "mediaType": oci.OCI + "manifest.v1+json",
                "config": oci.put(root, oci.encode(config), "config.v1+json"),
                "layers": [part],
            }
            desc = oci.put(root, oci.encode(manifest), "manifest.v1+json")
            desc["annotations"] = {oci.REF: name}
            descriptors.append(desc)
            expected["moduta/demo/" + key] = desc["digest"]
        now = int(time.time())
        with patch.object(time, "time", return_value=now):
            index = oci.seal(root, descriptors, job.binding)
        os.environ["INDEX_DIGEST"] = index
        registry = {}
        copies = []
        second_repo = "moduta/demo/second-key"

        def read(cmd, **kwargs):
            if "batch-get-image" not in cmd:
                return self.read(cmd, **kwargs)
            repo = cmd[cmd.index("--repository-name") + 1]
            self.assertEqual(cmd[-1], "imageTag=" + SHA)
            if repo not in registry:
                return oci.encode(self.absent())
            response = self.found(registry[repo])
            response["images"][0]["repositoryName"] = repo
            return oci.encode(response)

        def client(cmd, **kwargs):
            if cmd[1] == "login":
                return self.run_client(cmd, **kwargs)
            self.assertEqual(cmd[1], "copy")
            name = cmd[-2].rsplit(":", 1)[-1]
            repo = "moduta/demo/" + job.targets[name]
            self.assertEqual(cmd[-1], f"docker://{job.registry}/{repo}:{SHA}")
            self.assertNotIn(repo, registry)
            copies.append(name)
            if name == second and len(copies) == 2:
                return subprocess.CompletedProcess(cmd, 1)
            registry[repo] = expected[repo]
            return subprocess.CompletedProcess(cmd, 0)

        with (
            patch.object(subprocess, "check_output", side_effect=read),
            patch.object(subprocess, "run", side_effect=client),
            patch.object(oci, "seal", side_effect=AssertionError("unexpected reseal")),
            patch.object(images, "build", side_effect=AssertionError("unexpected rebuild")),
        ):
            for attempt, elapsed in (("1", 0), ("2", 2 * 86400)):
                with tempfile.TemporaryDirectory() as runner, patch.object(time, "time", return_value=now + elapsed):
                    os.environ.update(
                        RUNNER_TEMP=runner, GITHUB_RUN_ATTEMPT=attempt, PUBLISH_STARTED=str(now + elapsed)
                    )
                    shutil.copytree(root, Path(runner) / "verified-oci")
                    ecr.main("verify")
                    if attempt == "1":
                        with self.assertRaises(ValueError):
                            ecr.main("publish")
                        self.assertEqual(registry, {REPO: expected[REPO]})
                        self.assertNotIn(second_repo, registry)
                        self.assertEqual(copies, [NAME, second])
                    else:
                        ecr.main("publish")
        self.assertEqual(copies, [NAME, second, second])
        self.assertEqual(registry, expected)
        self.assertEqual(self.commands.count("get-caller-identity"), 2)
        self.assertEqual(self.commands.count("login"), 3)
        self.assertIn("already present", (self.path / "summary").read_text())

    def test_timeout_does_not_hide_next_target(self):
        second = TARGETS[1]
        self.reviewed["targets"][second] = "second-key"
        self.approval.write_bytes(oci.encode(self.reviewed))
        os.environ["ECR_PUBLISH_TARGETS"] = json.dumps([NAME, second])
        job = ecr.plan()
        response = self.found()
        response["images"][0]["repositoryName"] = "moduta/demo/second-key"

        def read(cmd, **kwargs):
            if "batch-get-image" in cmd and REPO in cmd:
                raise subprocess.TimeoutExpired(cmd, 1)
            if "batch-get-image" in cmd:
                self.assertIn("timeout", (self.path / "summary").read_text())
                return oci.encode(response)
            return self.read(cmd, **kwargs)

        with patch.object(subprocess, "check_output", side_effect=read), self.assertRaises(ValueError):
            ecr.publish(job, self.root, {NAME: self.expected, second: self.expected})
        self.assertIn("already present", (self.path / "summary").read_text())



class BindProbe(unittest.TestCase):
    def test_default_bind_and_overrides(self):
        from types import SimpleNamespace

        import probe_bind

        for predictor in ([], ["--predictor", "average"]):
            for host, port in (("127.0.0.1", 8000), ("0.0.0.0", 8000), ("127.0.0.1", 8080)):
                server = SimpleNamespace(run=None)
                api = SimpleNamespace(seoul_app=None)

                def main(api=api, server=server, host=host, port=port, predictor=predictor):
                    self.assertNotIn("--host", sys.argv)
                    self.assertNotIn("--port", sys.argv)
                    self.assertEqual(sys.argv[1 : 1 + len(predictor)], predictor)
                    server.run(api.seoul_app(), host=host, port=port)

                api.main = main
                with patch.object(sys, "argv", ["-c", *predictor]):
                    if (host, port) == ("127.0.0.1", 8000):
                        probe_bind.verify(api, server)
                    else:
                        with self.assertRaises(ValueError):
                            probe_bind.verify(api, server)

    def test_target_arguments_network_and_nonzero_exit(self):
        for target in TARGETS:
            entry = ["python", "-m", "ai_backend.api.seoul"]
            args = ["--predictor", "average"] if target == "average" else []
            config = {
                "Entrypoint": entry + args,
                "User": "10001:10001",
                "ExposedPorts": {"8000/tcp": {}},
            }
            with patch.object(
                images, "docker", side_effect=["a", "--host --predictor", "0", "", "b", "", "1", ""]
            ) as docker, self.assertRaises(ValueError), redirect_stdout(io.StringIO()):
                images.smoke(target, "id", config)
            creates = [c.args for c in docker.call_args_list if c.args[0] == "create"]
            self.assertEqual(len(creates), 2)
            for cmd in creates:
                self.assertEqual(cmd[3:5], ("--network", "none"))
                self.assertIn("id", cmd)
                self.assertNotIn("-p", cmd)
            self.assertEqual(creates[1][creates[1].index("-c") + 2 :], tuple(args))


if __name__ == "__main__":
    unittest.main(verbosity=2)
