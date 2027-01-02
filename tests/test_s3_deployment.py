"""S3의 조건부 쓰기와 분리 API 로딩을 테스트 버킷으로 검증한다."""

from datetime import timedelta
from hashlib import md5
from io import BytesIO

import pytest
from test_split_bundle import AT
from test_split_deployment import candidate_inputs

from ai_backend.inference.s3_deployment import (
    DeploymentConflict,
    S3Deployment,
    _checksum,
)
from ai_backend.inference.split_package import build_split_bundle


class S3Error(Exception):
    def __init__(self, code):
        self.response = {"ResponseMetadata": {"HTTPStatusCode": code}}


class MemoryS3:
    def __init__(self):
        self.objects = {}
        self.fail_on = None
        self.before_switch = None

    @staticmethod
    def etag(raw):
        return '"' + md5(raw, usedforsecurity=False).hexdigest() + '"'

    def put_object(
        self, *, Key, Body, ChecksumSHA256, IfMatch=None, IfNoneMatch=None, **_
    ):
        if Key == self.fail_on:
            self.fail_on = None
            raise S3Error(500)
        if Key.endswith("/active.json") and self.before_switch:
            conflicting, self.before_switch = self.before_switch, None
            self.objects[Key] = (conflicting, None)
        if (
            IfMatch
            and (Key not in self.objects or self.etag(self.objects[Key][0]) != IfMatch)
        ) or (IfNoneMatch == "*" and Key in self.objects):
            raise S3Error(412)
        raw = Body if isinstance(Body, bytes) else Body.read()
        from hashlib import sha256

        assert _checksum(sha256(raw).hexdigest()) == ChecksumSHA256
        self.objects[Key] = raw, ChecksumSHA256

    def head_object(self, *, Key, **_):
        if Key not in self.objects:
            raise S3Error(404)
        raw, digest = self.objects[Key]
        return {
            "ContentLength": len(raw),
            "ChecksumSHA256": digest,
            "ETag": self.etag(raw),
        }

    def get_object(self, *, Key, **_):
        return {**self.head_object(Key=Key), "Body": BytesIO(self.objects[Key][0])}

    def get_paginator(self, key):
        assert key == "list_objects_v2"
        return self

    def paginate(self, *, Prefix, **_):
        yield {
            "Contents": [
                {
                    "Key": key,
                    "LastModified": AT - timedelta(days=2),
                    "ETag": self.etag(raw),
                }
                for key, (raw, _) in self.objects.items()
                if key.startswith(Prefix)
            ]
        }


def test_s3_publish_retry_conflict_and_rollback(tmp_path):
    inputs = candidate_inputs(tmp_path, "seoul", "001", truck=False)
    output = tmp_path / "deployments"
    one, _ = build_split_bundle(output, "seoul", "one", inputs)
    two, _ = build_split_bundle(output, "seoul", "two", inputs)
    client = MemoryS3()
    publisher = S3Deployment(client, "test-only")
    pointer = "models/seoul/active.json"
    other = "models/daejeon/active.json"
    client.objects[other] = (b"independent", None)

    client.fail_on = "models/seoul/policy/mileage/one/policy.pt"
    with pytest.raises(S3Error):
        publisher.upload(one)
    assert pointer not in client.objects
    key = "models/seoul/deployments/one/deployment.json"
    assert key not in client.objects

    results = []
    first = publisher.upload(
        one, progress=lambda seen, total: results.append((seen, total))
    )
    assert first.created > 0 and first.reused > 0 and first.manifest_key == key
    assert results[-1][0] == results[-1][1] == first.created + first.reused
    assert publisher.upload(one).created == 0
    assert pointer not in client.objects
    initial = publisher.read_pointer("seoul")
    assert publisher.activate(one, initial, AT) == "one"
    old = publisher.read_pointer("seoul")

    publisher.upload(two)
    with pytest.raises(DeploymentConflict, match="현재 판본"):
        publisher.activate(two, initial, AT)
    assert publisher.read_pointer("seoul") == old
    assert publisher.activate(two, old, AT) == "two"
    assert publisher.archived_versions("seoul") == ["one"]
    assert publisher.rollback("one", publisher.read_pointer("seoul"), AT) == "one"
    assert publisher.archived_versions("seoul") == ["two", "one"]
    assert client.objects[other][0] == b"independent"

    client.objects["models/seoul/forecast/two/average.parquet"] = (b"untrusted", None)
    with pytest.raises(DeploymentConflict, match="다른 내용"):
        publisher.activate(two, publisher.read_pointer("seoul"), AT)
    assert publisher.read_pointer("seoul") == old


def test_pointer_conditions_prevent_lost_update(tmp_path):
    inputs = candidate_inputs(tmp_path, "daejeon", "002", truck=False)
    output = tmp_path / "deployments"
    one, _ = build_split_bundle(output, "daejeon", "one", inputs)
    client = MemoryS3()
    publisher = S3Deployment(client, "test-only", current_slot=lambda: AT)
    publisher.upload(one)
    before = publisher.read_pointer("daejeon")
    client.before_switch = b"other operator"
    with pytest.raises(DeploymentConflict, match="직전에"):
        publisher.activate(one, before, AT)
    assert client.objects["models/daejeon/active.json"][0] == b"other operator"
