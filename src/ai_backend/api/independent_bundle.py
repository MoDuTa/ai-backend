"""A13 · 인증된 Prediction v2. 지역별 active.json만 읽고 운영 원장은 쓰지 않는다."""

import logging
import os
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from threading import RLock

from .independent import KST, IndependentRuntime, active_slot, create_independent_app
from .independent_artifacts import Reader, Release, load_release
from .independent_input import REGIONS, SLOT

LOG = logging.getLogger(__name__)


def local_reader(folder: Path) -> Reader:
    root = folder.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("지역별 모델 루트 디렉터리가 필요합니다.")

    def read(key: str, limit: int, *, version_id=None) -> bytes:
        # 로컬 검증본은 지정한 S3 판본의 SHA-256과 일치할 때만 상위 호출에서 채택한다.
        path = (root / key).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("로컬 모델 루트를 벗어난 파일입니다.")
        with path.open("rb") as f:
            return _bounded(f, limit)

    return read


def _bounded(stream, limit):
    raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("추론 파일 크기 제한을 초과했습니다.")
    return raw


def s3_reader(bucket: str, *, client=None) -> Reader:
    """호출 인증과 분리한 IAM 역할을 사용한다. S3 List/Put 권한은 불필요하다."""
    if client is None:
        import boto3
        from botocore.config import Config

        client = boto3.client(
            "s3",
            config=Config(
                connect_timeout=2, read_timeout=5, retries={"total_max_attempts": 2}
            ),
        )

    def read(key: str, limit: int, *, version_id=None) -> bytes:
        kwargs = {"VersionId": version_id} if version_id else {}
        response = client.get_object(Bucket=bucket, Key=key, **kwargs)
        with closing(response["Body"]) as stream:
            if version_id and response.get("VersionId") != version_id:
                raise ValueError("S3 기준판 객체 버전이 다릅니다.")
            size = response["ContentLength"]
            if size > limit:
                raise ValueError("S3 객체 크기를 확인하세요.")
            data = _bounded(stream, limit)
            if len(data) != size:
                raise ValueError("중간에 끊긴 S3 객체입니다.")
            return data

    return read


@dataclass
class _Region:
    lock: RLock = field(default_factory=RLock)
    previous: IndependentRuntime | None = None
    expires: datetime | None = None
    active: IndependentRuntime | None = None
    versions: dict[str, Release] = field(default_factory=dict)
    slot: datetime | None = None


def _coverage(runtime: IndependentRuntime, slot: datetime, common: set[str]):
    """원본 번호가 변경돼도 두 기준판에 남은 서비스 대여소별로 비교한다."""
    forecast = runtime.forecast
    average = runtime.average
    predictions = forecast.coverage_at(slot) if forecast is not None else set()
    targets = (
        average.coverage_at(slot, full_plan=False) if average is not None else set()
    )
    # 중간 회차에도 직전 계획이 없으면 FULL_PLAN으로 복구할 수 있어야 한다.
    plans = average.coverage_at(slot, full_plan=True) if average is not None else set()
    return {
        (service, capability)
        for service in common
        for capability, sources in (
            ("forecast", predictions),
            ("average_60", targets),
            ("average_120", plans),
        )
        if runtime.stations[service].source_id in sources
    }


def _preserves_coverage(
    active: IndependentRuntime, candidate: IndependentRuntime, slot: datetime
) -> bool:
    if set(candidate.missing_at(slot)).difference(active.missing_at(slot)):
        return False
    common = active.stations.keys() & candidate.stations.keys()
    return _coverage(active, slot, common) <= _coverage(candidate, slot, common)


class BundleResolver:
    """기준 시각 2분 전 경계에서만 교체한다. 진행 중인 요청은 같은 객체를 유지한다."""

    def __init__(
        self, read: Reader, *, clock: Callable[[], datetime] | None = None, split=False
    ):
        self.split = split
        self.synthetic = False
        self.read = read
        self.clock = clock or (lambda: datetime.now(KST))
        self.regions = {key: _Region() for key in REGIONS}

    def _slot(self):
        return active_slot(self.clock())

    def select(self, tenant, version):
        zone = self.regions[tenant]
        with zone.lock:
            active = self(tenant)
            if active is None or active.version == version:
                return active
            if (
                zone.previous
                and zone.previous.version == version
                and self.clock() < zone.expires
            ):
                return zone.previous
            # 호출자가 409와 503을 구분하도록 정상 운영 중인 현재 판본을 넘긴다.
            return active

    def __call__(self, tenant: str) -> IndependentRuntime | None:
        zone = self.regions[tenant]
        with zone.lock:
            slot = self._slot()
            if zone.previous and self.clock() >= zone.expires:
                zone.previous = None
            if zone.slot == slot:
                return zone.active
            key = f"models/{REGIONS[tenant]}/active.json"
            try:
                candidate = Release.model_validate_json(self.read(key, 65536))
                if candidate.synthetic != self.synthetic:
                    raise ValueError("시험 전용 묶음과 운영 묶음은 교환할 수 없습니다.")
                if candidate.format != ("split-v2" if self.split else "independent-v1"):
                    raise ValueError("실행 계약과 게시 판본이 다릅니다.")
                earlier = zone.versions.get(candidate.version)
                if earlier and earlier != candidate:
                    raise ValueError("게시 완료한 판본 번호를 재사용할 수 없습니다.")
                if not zone.active or zone.active.version != candidate.version:
                    prepared = load_release(self.read, tenant, candidate, slot=slot)
                    # 첫 기동의 부분 제공은 허용하되, 기존에 가능했던 기능을 잃는 교체는 보류한다.
                    if zone.active and not _preserves_coverage(
                        zone.active, prepared, slot
                    ):
                        raise ValueError(
                            "후보가 현재 회차의 기존 추론 기능을 제공하지 못합니다."
                        )
                    # 최종 포인터 조회 중에도 회차가 바뀔 수 있다. 읽기와 비교를 마친
                    # 뒤 회차를 확인해야 새 회차의 제공 범위를 기존 판본과 다시 비교한다.
                    latest = Release.model_validate_json(self.read(key, 65536))
                    if candidate != latest or self._slot() != slot:
                        raise ValueError(
                            "검사 도중 활성 묶음 또는 회차가 바뀌었습니다."
                        )
                    zone.versions[candidate.version] = candidate
                    # 과거 판본으로 되돌리는 경우 철회된 직전 판본은 즉시 제외한다.
                    zone.previous = zone.active if self.split and not earlier else None
                    zone.expires = self.clock() + SLOT
                    zone.active = prepared
                    LOG.info("활성 지자체 %s 판본 %s", tenant, candidate.version)
                zone.slot = slot
            except Exception as exc:  # noqa: BLE001 - 지역 단위의 최종 복구 경계
                # S3 예외 본문, 요청 헤더, 파일 또는 학습 내용은 로그에 넣지 않는다.
                LOG.warning("지자체 %s 묶음 교체 실패 (%s)", tenant, type(exc).__name__)
                if zone.active:
                    zone.slot = slot
            return zone.active


def create_resolver(*, clock=None, split=False):
    root = os.environ.get("MODUTA_BUNDLE_ROOT")
    bucket = os.environ.get("MODUTA_MODEL_BUCKET")
    if bool(root) == bool(bucket):
        raise ValueError("로컬 검증 루트와 S3 버킷 중 하나만 설정하세요.")
    reader = local_reader(Path(root)) if root else s3_reader(bucket)
    return BundleResolver(reader, clock=clock, split=split)


def create_app(*, clock=None):
    return create_independent_app(
        create_resolver(clock=clock),
        token=os.environ["MODUTA_INFERENCE_TOKEN"],
        clock=clock,
    )
