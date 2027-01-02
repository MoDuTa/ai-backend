"""테스트에서 실제 학습·시험 날짜 원장을 읽거나 변경하지 않는다."""

from base64 import b64encode
from datetime import datetime
from hashlib import md5, sha256
from io import BytesIO
from uuid import uuid4

import pytest


@pytest.fixture(autouse=True)
def isolate_rl_state(monkeypatch, tmp_path_factory):
    # 같은 테스트 안에서 작업 폴더를 바꿔도 동일한 경로를 유지한다.
    root = tmp_path_factory.getbasetemp() / uuid4().hex
    monkeypatch.setenv("MODUTA_RL_STATE_DIR", str(root))


class MemoryS3Error(RuntimeError):
    def __init__(self, code):
        super().__init__(f"모의 S3 응답: {code}")
        self.response = {"ResponseMetadata": {"HTTPStatusCode": code}}


@pytest.fixture
def memory_s3():
    """게시·복원 테스트에서만 사용하는 조건부 객체 저장소."""

    class MemoryS3:
        def __init__(self, uploaded_at: datetime):
            self.uploaded_at = uploaded_at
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
                raise MemoryS3Error(500)
            if Key.endswith("/active.json") and self.before_switch:
                conflicting, self.before_switch = self.before_switch, None
                self.objects[Key] = (conflicting, None)
            if (
                IfMatch
                and (
                    Key not in self.objects
                    or self.etag(self.objects[Key][0]) != IfMatch
                )
            ) or (IfNoneMatch == "*" and Key in self.objects):
                raise MemoryS3Error(412)
            raw = Body if isinstance(Body, bytes) else Body.read()
            assert b64encode(sha256(raw).digest()).decode("ascii") == ChecksumSHA256
            self.objects[Key] = raw, ChecksumSHA256

        def head_object(self, *, Key, **_):
            if Key not in self.objects:
                raise MemoryS3Error(404)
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
                        "LastModified": self.uploaded_at,
                        "ETag": self.etag(raw),
                    }
                    for key, (raw, _) in self.objects.items()
                    if key.startswith(Prefix)
                ]
            }

    return MemoryS3
