"""Build all targets once and inspect the same image IDs that we export."""

import json
import os
import re
import signal
import subprocess
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path

import oci
from oci import require
from project import TARGETS


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True).strip()


@contextmanager
def container(image, *options, network="none", command=()):
    cid = docker("create", "--platform", oci.PLATFORM, "--network", network, *options, image, *command)
    try:
        yield cid
    finally:
        docker("rm", "-f", "-v", cid)


def inventory():
    require(Path("Dockerfile.api.dockerignore").is_file(), "missing API build filter")


def build_args(name):
    return ["-f", "Dockerfile.api", "--target", name]


def smoke(name, image, cfg):
    entry = ["python", "-m", "ai_backend.api.seoul"]
    if name == "average":
        entry.extend(["--predictor", "average"])
    require(
        cfg["User"] == "10001:10001"
        and cfg["Entrypoint"] == entry
        and not cfg.get("Cmd")
        and "8000/tcp" in cfg["ExposedPorts"],
        "unexpected API runtime or host override",
    )
    with container(image, command=("--help",)) as cid:
        help_text = docker("start", "-a", cid)
        require(
            docker("inspect", "--format", "{{.State.ExitCode}}", cid) == "0"
            and "--host" in help_text
            and "--predictor" in help_text,
            "API CLI failed",
        )
    print(f"{name} --help passed (network none, no published ports)")
    probe = Path(__file__).with_name("probe_bind.py").read_text(encoding="utf-8")
    with container(image, "--entrypoint", "python", command=("-c", probe, *entry[3:])) as cid:
        docker("start", "-a", cid)
        require(
            docker("inspect", "--format", "{{.State.ExitCode}}", cid) == "0",
            "the API must default to 127.0.0.1:8000",
        )
    print(f"{name} default bind 127.0.0.1:8000 passed (network none, no published ports)")


def build(name, sha, layout):
    tag = f"moduta-check-{uuid.uuid4().hex}/{name}:{sha}"
    try:
        subprocess.run(
            [
                "docker",
                "build",
                "--platform",
                oci.PLATFORM,
                "--label",
                f"{oci.REV}={sha}",
                "--label",
                f"{oci.TARGET}={name}",
                *build_args(name),
                "-t",
                tag,
                ".",
            ],
            check=True,
        )
        [image] = json.loads(docker("image", "inspect", tag))
        require(image["Os"] == "linux" and image["Architecture"] == "amd64", "wrong platform")
        smoke(name, image["Id"], image["Config"])
        with tempfile.TemporaryDirectory() as folder:
            archive = Path(folder, "image.tar")
            docker("image", "save", "-o", str(archive), image["Id"])
            desc = oci.export_image(archive, layout, name, sha, image["Id"])
        print(f"PASS {name} {sha} {oci.PLATFORM} {desc['digest']}", flush=True)
        return desc
    finally:
        subprocess.run(["docker", "image", "rm", tag], check=False, stdout=subprocess.DEVNULL)


def main():
    sha = os.environ["GITHUB_SHA"]
    require(re.fullmatch("[0-9a-f]{40}", sha), "full commit SHA required")
    if os.environ.get("GITHUB_ACTIONS") == "true":
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        require(head == sha, "checkout SHA mismatch")
    inventory()
    selected = {}
    if os.environ.get("PREPARE_ECR") == "true":
        from ecr import plan

        job = plan()
        require(
            os.environ["PRODUCER_ATTEMPT"] == os.environ["GITHUB_RUN_ATTEMPT"],
            "producer did not validate this attempt",
        )
        selected = job.targets
        bundle = Path(os.environ["RUNNER_TEMP"], "verified-oci")
        bundle.mkdir()
    descriptors = []
    # An unapproved target is still tested, but never included in the transfer.
    for name in TARGETS:
        with tempfile.TemporaryDirectory() as tmp:
            root = bundle if name in selected else Path(tmp)
            desc = build(name, sha, root)
            if name in selected:
                descriptors.append(desc)
            else:
                oci.verify(root, oci.seal(root, [desc]), [name], sha)
    if selected:
        index = oci.seal(bundle, descriptors, job.binding)
        oci.verify(bundle, index, selected, sha, job.binding)
        with open(os.environ["GITHUB_OUTPUT"], "a") as output:
            print(f"index={index}", file=output)


if __name__ == "__main__":

    def stop(*_):
        raise SystemExit(1)

    signal.signal(signal.SIGTERM, stop)
    main()
