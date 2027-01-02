"""분리 API 배포 파일 등록, 조건부 활성화, 직전 승인 판본 복원."""

import json
from base64 import b64encode
from collections.abc import Callable
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from datetime import datetime
from hashlib import file_digest, sha256
from io import BytesIO
from pathlib import Path

from .auth import TENANT_REGIONS
from .deployment import DeploymentFile, DeploymentManifest, verify_deployment_package
from .package import validate_deployment_version
from .split_package import release_at

POINTER_LIMIT = 65_536
MANIFEST_LIMIT = 256 * 1024


class DeploymentConflict(ValueError):
    """판본이나 활성 포인터를 다른 사용자가 변경했다."""


class ActiveReleaseUnavailable(ValueError):
    """활성 판본의 자료가 손상됐거나 없어 제공 범위를 확인할 수 없다."""


def _status(exc):
    response = getattr(exc, "response", {})
    return response.get("ResponseMetadata", {}).get("HTTPStatusCode")


def _json(data) -> bytes:
    return json.dumps(data, ensure_ascii=False, sort_keys=True).encode("utf-8")


def _release_document(release) -> bytes:
    return _json(release.model_dump(by_alias=True, exclude_none=True, mode="json"))


def _checksum(digest: str) -> str:
    return b64encode(bytes.fromhex(digest)).decode("ascii")


def _model_prefix(region: str) -> str:
    if region not in TENANT_REGIONS.values():
        raise ValueError("지원하지 않는 배포 지역입니다.")
    return f"models/{region}"


def _manifest_key(region: str, version: str) -> str:
    validate_deployment_version(version)
    return f"{_model_prefix(region)}/deployments/{version}/deployment.json"


def _archive_key(region: str, version: str) -> str:
    validate_deployment_version(version)
    return f"{_model_prefix(region)}/releases/{version}/active.json"


@dataclass(frozen=True)
class ActivePointer:
    region: str
    etag: str | None
    version: str | None
    raw: bytes | None


@dataclass(frozen=True)
class UploadedPackage:
    manifest: DeploymentManifest
    manifest_key: str
    created: int
    reused: int


class S3Deployment:
    """선택한 버킷의 검증된 운영 파일만 읽고 쓴다."""

    def __init__(self, client, bucket: str, *, current_slot=None):
        if not bucket.strip():
            raise ValueError("모델 배포용 S3 버킷을 설정하세요.")
        self.client = client
        self.bucket = bucket
        self.current_slot = current_slot

    def archived_versions(self, region: str) -> list[str]:
        prefix = f"{_model_prefix(region)}/releases/"
        result = set()
        for page in self.client.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix=prefix
        ):
            for item in page.get("Contents", []):
                path = item["Key"].removeprefix(prefix).split("/")
                if len(path) == 2 and path[1] == "active.json":
                    result.add(path[0])
        return sorted(result, reverse=True)

    def _get(self, key: str, limit: int, *, version_id=None) -> tuple[bytes, str]:
        options = {"VersionId": version_id} if version_id else {}
        response = self.client.get_object(Bucket=self.bucket, Key=key, **options)
        with closing(response["Body"]) as body:
            size = response["ContentLength"]
            if not 0 < size <= limit or (
                version_id and response.get("VersionId") != version_id
            ):
                raise ValueError(f"S3 객체 크기 또는 판본 오류 · {key}")
            raw = body.read(size + 1)
            if len(raw) != size:
                raise ValueError(f"S3 객체 전송이 완료되지 않았습니다 · {key}")
        return raw, response["ETag"]

    def _matches(self, item: DeploymentFile) -> bool:
        try:
            response = self.client.head_object(
                Bucket=self.bucket, Key=item.key, ChecksumMode="ENABLED"
            )
        except Exception as exc:
            if _status(exc) == 404:
                return False
            raise
        if response["ContentLength"] == item.size:
            digest = response.get("ChecksumSHA256")
            if digest == _checksum(item.sha256):
                return True
            if digest is None or response.get("ChecksumType") == "COMPOSITE":
                # 기존 백엔드 기준판은 전체 객체 SHA-256을 첨부하지 않을 수 있다.
                raw, _ = self._get(item.key, item.size)
                if sha256(raw).hexdigest() == item.sha256:
                    return True
        raise DeploymentConflict(f"다른 내용으로 게시된 S3 경로입니다 · {item.key}")

    def _put_new(self, item: DeploymentFile, body) -> bool:
        if self._matches(item):
            return False
        try:
            self.client.put_object(
                Bucket=self.bucket,
                Key=item.key,
                Body=body,
                ContentLength=item.size,
                ChecksumSHA256=_checksum(item.sha256),
                IfNoneMatch="*",
            )
        except Exception as exc:
            if _status(exc) not in {409, 412}:
                raise
            if self._matches(item):
                return False
            raise DeploymentConflict(
                f"S3에서 동시에 변경된 파일입니다 · {item.key}"
            ) from exc
        if not self._matches(item):
            raise DeploymentConflict(
                f"S3 업로드 결과를 확인할 수 없습니다 · {item.key}"
            )
        return True

    def _put_bytes(self, key: str, raw: bytes) -> bool:
        item = DeploymentFile(key=key, size=len(raw), sha256=sha256(raw).hexdigest())
        return self._put_new(item, BytesIO(raw))

    def upload(
        self, folder: Path, *, progress: Callable[[int, int], None] | None = None
    ) -> UploadedPackage:
        manifest = verify_deployment_package(folder)
        if manifest.release is None:
            raise ValueError("검증한 분리 API 배포 패키지를 선택하세요.")
        raw = _json(manifest.model_dump(mode="json"))
        if len(raw) > MANIFEST_LIMIT:
            raise ValueError("게시 명세가 너무 큽니다.")
        key = _manifest_key(manifest.region, manifest.version)
        record = DeploymentFile(key=key, size=len(raw), sha256=sha256(raw).hexdigest())
        self._matches(record)  # 완료 명세가 다른 판본이면 파일을 쓰기 전에 중단한다.

        created = 0
        total = len(manifest.files) + 1
        for number, item in enumerate(manifest.files, start=1):
            with (folder / "files" / item.key).open("rb") as body:
                if file_digest(body, "sha256").hexdigest() != item.sha256:
                    raise ValueError(f"업로드 중 로컬 파일이 바뀌었습니다 · {item.key}")
                body.seek(0)
                created += self._put_new(item, body)
            if progress:
                progress(number, total)
        created += self._put_bytes(key, raw)
        if progress:
            progress(total, total)
        return UploadedPackage(manifest, key, created, total - created)

    def read_pointer(self, region: str) -> ActivePointer:
        from ai_backend.api.independent_artifacts import Release

        try:
            raw, etag = self._get(f"{_model_prefix(region)}/active.json", POINTER_LIMIT)
        except Exception as exc:
            if _status(exc) == 404:
                return ActivePointer(region, None, None, None)
            raise
        release = Release.model_validate_json(raw)
        self._check_release(release, region)
        return ActivePointer(region, etag, release.version, raw)

    @staticmethod
    def _check_release(release, region) -> None:
        validate_deployment_version(release.version)
        if (
            release.format != "split-v2"
            or release.synthetic
            or release.region != region
            or TENANT_REGIONS.get(release.tenant_id) != region
        ):
            raise ValueError("같은 지역의 운영 분리 API 묶음이 필요합니다.")

    def _check_archive(self, key, release) -> bool:
        from ai_backend.api.independent_artifacts import Release

        try:
            raw, _ = self._get(key, POINTER_LIMIT)
        except Exception as exc:
            if _status(exc) == 404:
                return False
            raise
        if Release.model_validate_json(raw) != release:
            raise DeploymentConflict(f"다른 내용으로 보관된 승인 판본입니다 · {key}")
        return True

    def _archive(self, region, release):
        key = _archive_key(region, release.version)
        if self._check_archive(key, release):
            return
        try:
            self._put_bytes(key, _release_document(release))
        except DeploymentConflict:
            # 구형 도구가 동시에 기본값을 생략해 저장해도 같은 승인 판본이다.
            if not self._check_archive(key, release):
                raise

    def _switch(self, expected: ActivePointer, release, document: bytes, slot) -> str:
        from ai_backend.api.independent_artifacts import Release

        current = self.read_pointer(expected.region)
        if current != expected:
            raise DeploymentConflict(
                "활성 판본이 바뀌었습니다. 현재 판본을 다시 확인하세요."
            )
        if current.raw is not None:
            previous = Release.model_validate_json(current.raw)
            if previous == release:
                return release.version
            if previous.version == release.version:
                raise DeploymentConflict("같은 활성 판본 번호에 다른 내용이 있습니다.")
            self._archive(expected.region, previous)
        if len(document) > POINTER_LIMIT:
            raise ValueError("활성 묶음 명세가 너무 큽니다.")
        if self.current_slot and self.current_slot() != slot:
            raise DeploymentConflict(
                "검증 중 운영 회차가 바뀌었습니다. 현재 회차로 다시 확인하세요."
            )
        condition = {"IfMatch": current.etag} if current.etag else {"IfNoneMatch": "*"}
        key = f"{_model_prefix(expected.region)}/active.json"
        try:
            self.client.put_object(
                Bucket=self.bucket,
                Key=key,
                Body=document,
                ContentType="application/json",
                ChecksumSHA256=_checksum(sha256(document).hexdigest()),
                **condition,
            )
        except Exception as exc:
            status = _status(exc)
            if status not in {404, 409, 412}:
                raise
            if status != 404:
                # 첫 쓰기가 성공하고 응답만 유실되면 같은 조건으로 재시도할 때 충돌한다.
                try:
                    stored, _ = self._get(key, POINTER_LIMIT)
                except Exception as read_error:
                    if _status(read_error) != 404:
                        raise
                else:
                    if stored == document:
                        return release.version
            raise DeploymentConflict("전환 직전에 활성 판본이 바뀌었습니다.") from exc
        if self.read_pointer(expected.region).raw != document:
            raise DeploymentConflict("전환 직후 활성 판본이 바뀌었습니다.")
        return release.version

    def _validate_remote(
        self, release, slot, previous: ActivePointer, *, reverting=False, recovery=False
    ):
        from ai_backend.api.independent_artifacts import (
            LEAD,
            Release,
            load_release,
            split_stations,
        )
        from ai_backend.api.independent_bundle import _preserves_coverage
        from ai_backend.inference.stations import APPLY, s3_updates

        self._check_release(release, previous.region)

        def read(key, limit, *, version_id=None):
            return self._get(key, limit, version_id=version_id)[0]

        if release.stations.day > (slot - APPLY).date():
            raise ValueError("현재 회차에 적용할 수 없는 대여소 기준판입니다.")
        latest = s3_updates(self.client, self.bucket)

        def operating(candidate):
            model = load_release(read, candidate.tenant_id, candidate, slot=slot)
            table = latest(
                candidate.tenant_id, (slot - APPLY).date(), candidate.stations.day
            )
            if table is None:
                return model
            stations, network, changed, unsupported = split_stations(
                table,
                slot - LEAD,
                model.center_map,
                set(model.mileage.layout.station_ids),
            )
            return replace(
                model,
                stations=stations,
                offer_network=network,
                stations_changed_at=changed,
                unsupported_station_ids=unsupported,
                station_day=table.day,
            )

        model = operating(release)
        if model.missing_at(slot):
            raise ValueError("현재 회차에 필요한 추론 입력이 빠져 있습니다.")
        if previous.raw is None:
            if recovery:
                raise ValueError("복구할 활성 판본이 없습니다. 일반 전환을 사용하세요.")
            return
        approved = Release.model_validate_json(previous.raw)
        if approved == release:
            if recovery:
                raise ValueError("복구에는 새 판본 번호로 게시한 패키지가 필요합니다.")
            return
        try:
            old = operating(approved)
        except Exception as exc:
            if not isinstance(exc, ValueError) and _status(exc) != 404:
                raise
            if recovery:
                # 후보 자체의 파일, 검산 및 현재 회차 준비 검사를 이미 마쳤다.
                return
            raise ActiveReleaseUnavailable(
                "현재 판본을 읽을 수 없어 제공 범위를 비교하지 못했습니다. "
                "현재 회차용 승인 패키지로 손상 판본 복구를 진행하세요."
            ) from exc
        if recovery:
            raise ValueError(
                "현재 판본의 범위를 비교할 수 있습니다. 일반 전환을 사용하세요."
            )
        if reverting and old.stations != model.stations:
            raise ValueError("복원 판본의 대여소 기준이 현재 판본과 다릅니다.")
        if not _preserves_coverage(old, model, slot):
            raise ValueError("후보가 기존 판본의 대여소별 예측·배차 범위를 줄입니다.")

    def activate(
        self, folder: Path, expected: ActivePointer, slot: datetime, *, recovery=False
    ) -> str:
        """선정한 로컬 판본과 게시 사본을 대조한 뒤 활성 포인터를 전환한다."""
        release, _ = release_at(folder, slot)
        if release.region != expected.region:
            raise ValueError("선택한 배포판과 현재 지역이 다릅니다.")
        local = verify_deployment_package(folder)
        key = _manifest_key(release.region, release.version)
        remote, _ = self._get(key, MANIFEST_LIMIT)
        if DeploymentManifest.model_validate_json(remote) != local:
            raise ValueError("선택한 패키지와 게시 명세가 다릅니다.")
        for item in local.files:
            if not self._matches(item):
                raise ValueError(f"게시된 배포 파일이 누락됐습니다 · {item.key}")
        self._validate_remote(release, slot, expected, recovery=recovery)
        archived = self._check_archive(
            _archive_key(expected.region, release.version), release
        )
        if recovery and archived:
            raise ValueError("복구에는 새 판본 번호로 게시한 패키지가 필요합니다.")
        return self._switch(expected, release, _release_document(release), slot)

    def rollback(self, version: str, expected: ActivePointer, slot: datetime) -> str:
        """별도 보관한 승인 판본의 현재 복원 가능 상태를 확인한 뒤 전환한다."""
        from ai_backend.api.independent_artifacts import Release

        raw, _ = self._get(_archive_key(expected.region, version), POINTER_LIMIT)
        release = Release.model_validate_json(raw)
        if release.version != version:
            raise ValueError("보관된 승인 판본 번호가 다릅니다.")
        self._validate_remote(release, slot, expected, reverting=True)
        return self._switch(expected, release, raw, slot)


@contextmanager
def connect_deployment(bucket: str):
    from ai_backend.api.independent import KST, active_slot
    from ai_backend.api.independent_bundle import _s3_client

    with closing(_s3_client()) as client:
        yield S3Deployment(
            client, bucket, current_slot=lambda: active_slot(datetime.now(KST))
        )
