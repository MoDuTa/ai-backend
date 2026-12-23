"""Build a single-platform OCI image layout from exactly the tested Docker image."""

import gzip
import hashlib
import json
import re
import shutil
import tarfile
import tempfile
import time
from pathlib import Path

OCI = "application/vnd.oci.image."
REF = "org.opencontainers.image.ref.name"
REV = "org.opencontainers.image.revision"
TARGET = "io.moduta.target"
PLATFORM = "linux/amd64"


def require(value, message):
    if not value:
        raise ValueError(message)


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def digest(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def file_digest(path):
    with path.open("rb") as f:
        return "sha256:" + hashlib.file_digest(f, "sha256").hexdigest()


def blob(root, key):
    require(re.fullmatch("sha256:[0-9a-f]{64}", key), "bad digest")
    return root / "blobs" / "sha256" / key[7:]


def descriptor(path, key, kind):
    return {"mediaType": OCI + kind, "size": path.stat().st_size, "digest": key}


def put(root, data, kind):
    key = digest(data)
    path = blob(root, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return descriptor(path, key, kind)


def check_config(config, name, sha):
    require(config["os"] == "linux" and config["architecture"] == "amd64", "wrong platform")
    labels = config["config"]["Labels"]
    require(labels[REV] == sha and labels[TARGET] == name, "wrong commit or target")


def check_layer(path):
    # Inspect every layer, including files that a later layer deletes.
    with tarfile.open(path, "r|gz") as data:
        for item in data:
            p = Path(item.name)
            if p.parts[:1] == ("app",):
                require(
                    not {".git", ".aws", ".ssh", ".idea"}.intersection(p.parts)
                    and p.name not in {".npmrc", "credentials.json", "token.json", "id_rsa"}
                    and not p.name.startswith(".env")
                    and not p.name.endswith(".tfstate"),
                    "private file found in application layer",
                )


def layer(root, stream, diff_id):
    # Docker's save format can contain either plain tar or gzip. Keep shared layers once.
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        path = Path(tmp, "layer")
        header = stream.read(2)
        stream.seek(0)
        with path.open("wb") as output:
            if header == b"\x1f\x8b":
                shutil.copyfileobj(stream, output, 1024 * 1024)
            else:
                with gzip.GzipFile(
                    filename="", fileobj=output, mode="wb", compresslevel=1, mtime=0
                ) as gz:
                    shutil.copyfileobj(stream, gz, 1024 * 1024)
        with gzip.open(path) as reader:
            actual = "sha256:" + hashlib.file_digest(reader, "sha256").hexdigest()
        require(actual == diff_id, "layer does not match tested image")
        key = file_digest(path)
        dest = blob(root, key)
        if not dest.exists():
            check_layer(path)
            path.rename(dest)
        return descriptor(dest, key, "layer.v1.tar+gzip")


def config_digest(tar, image_id):
    # Docker classic uses the config ID. A containerd image store can return
    # a manifest or index ID instead, including separate attestation manifests.
    def document(key):
        require(re.fullmatch("sha256:[0-9a-f]{64}", key), "invalid image ID")
        data = tar.extractfile("blobs/sha256/" + key[7:]).read()
        require(digest(data) == key, "invalid Docker descriptor")
        return json.loads(data)

    manifest = document(image_id)
    if "manifests" in manifest:
        [target] = [
            entry
            for entry in manifest["manifests"]
            if entry.get("platform", {}).get("os") == "linux"
            and entry["platform"].get("architecture") == "amd64"
        ]
        manifest = document(target["digest"])
    return manifest["config"]["digest"]


def export_image(archive, root, name, sha, image_id):
    with tarfile.open(archive, "r:") as tar:
        [entry] = json.load(tar.extractfile("manifest.json"))
        data = tar.extractfile(entry["Config"]).read()
        if digest(data) != image_id:
            require(digest(data) == config_digest(tar, image_id), "image changed since smoke test")
        config = json.loads(data)
        check_config(config, name, sha)
        cfg = put(root, data, "config.v1+json")
        layers = [
            layer(root, tar.extractfile(filename), diff_id)
            for filename, diff_id in zip(entry["Layers"], config["rootfs"]["diff_ids"], strict=True)
        ]
    require(layers, "empty image")
    manifest = {
        "schemaVersion": 2,
        "mediaType": OCI + "manifest.v1+json",
        "config": cfg,
        "layers": layers,
    }
    desc = put(root, encode(manifest), "manifest.v1+json")
    desc["annotations"] = {REF: name}
    return desc


def seal(root, descriptors, binding="local"):
    (root / "oci-layout").write_bytes(encode({"imageLayoutVersion": "1.0.0"}))
    annotations = {"io.moduta.binding": binding}
    if binding != "local":
        annotations["io.moduta.created"] = str(int(time.time()))
    index = encode({"schemaVersion": 2, "manifests": descriptors, "annotations": annotations})
    (root / "index.json").write_bytes(index)
    return digest(index)


def verify(root, expected, targets, sha, binding="local"):
    """Verify before authentication. The index digest comes from the producing job."""
    index = (root / "index.json").read_bytes()
    require(digest(index) == expected, "artifact index mismatch")
    require(
        json.loads((root / "oci-layout").read_bytes()) == {"imageLayoutVersion": "1.0.0"},
        "not an OCI layout",
    )
    metadata = json.loads(index)
    annotations = metadata["annotations"]
    require(annotations["io.moduta.binding"] == binding, "run or approvals changed")
    if binding != "local":
        age = time.time() - int(annotations["io.moduta.created"])
        require(0 <= age < 7 * 86400, "expired or future OCI bundle")
    seen = set()

    def checked(desc, kind):
        key = desc["digest"]
        path = blob(root, key)
        require(
            desc["mediaType"] == OCI + kind
            and path.stat().st_size == desc["size"]
            and not path.is_symlink()
            and "urls" not in desc,
            "bad blob descriptor",
        )
        if key not in seen:
            require(file_digest(path) == key, "corrupt image blob")
            seen.add(key)
        return path

    result = {}
    for desc in metadata["manifests"]:
        name = desc["annotations"][REF]
        require(name in targets and name not in result, "unexpected artifact target")
        manifest = json.loads(checked(desc, "manifest.v1+json").read_bytes())
        config = json.loads(checked(manifest["config"], "config.v1+json").read_bytes())
        check_config(config, name, sha)
        require(
            manifest["layers"] and len(manifest["layers"]) == len(config["rootfs"]["diff_ids"]),
            "incomplete image",
        )
        for part in manifest["layers"]:
            checked(part, "layer.v1.tar+gzip")
        result[name] = desc["digest"]
    require(result.keys() == set(targets) and result, "incomplete target set")
    return result
