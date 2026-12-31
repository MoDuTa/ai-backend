"""지자체별 승인 일정과 모델 수명. HTTP 요청에서는 S3를 호출하지 않는다."""

import asyncio
import logging
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from threading import Lock
from typing import Literal, Self

from pydantic import Field, model_validator

from ai_backend.api.main import ServiceUnavailable
from ai_backend.api.prediction_input import Identifier, Kst, WireModel

from .artifacts import Component, Read, Reference, Version, load_component, read_s3
from .auth import TENANT_REGIONS
from .features import feature_layout
from .health import current_round
from .stations import StationStore, StationTable

LOG = logging.getLogger(__name__)


class Release(WireModel, frozen=True):
    version: Version
    approved: bool
    valid_from: Kst
    valid_until: Kst
    forecast: Reference
    mileage: Reference
    center_map: dict[Identifier, Identifier] | None = None

    @model_validator(mode="after")
    def check_window(self) -> Self:
        if not self.approved:
            raise ValueError("운영 승인이 필요합니다.")
        if self.center_map is not None and (
            not self.center_map
            or len(set(self.center_map.values())) != len(self.center_map)
        ):
            raise ValueError("센터 매핑은 일대일이어야 합니다.")
        if self.valid_from >= self.valid_until or any(
            t.minute % 10 or t.second or t.microsecond
            for t in (self.valid_from, self.valid_until)
        ):
            raise ValueError("배포 기간은 10분 경계의 시작·종료 시각이어야 합니다.")
        return self


class Schedule(WireModel):
    format: Literal["inference-v1"]
    tenant_id: str
    region: str
    releases: list[Release] = Field(min_length=1, max_length=2)


@dataclass(frozen=True)
class Bundle:
    region: str
    release: Release
    forecast: Component
    mileage: Component
    stations: StationTable | None = None


def _next_start(
    ready: dict[datetime, Bundle], current: datetime, at: datetime
) -> datetime:
    """현재 회차 재시도용 판본과 함께 보존할 두 번째 판본을 정한다."""
    following = at + timedelta(minutes=10)
    later = sorted(t for t in ready if t > current)
    eligible = [t for t in later if t <= following]
    if not eligible:
        return later[0]  # 아직 전환 전이면 가장 이른 미래 판본을 준비한다.
    latest = eligible[-1]
    if following < ready[latest].release.valid_until:
        return latest
    # 최신 판본도 만료됐으면 고정 구판이 자동 부활하지 않도록 전환 경계를 유지한다.
    # 둘 다 만료된 경우에만 다음 미래 판본을 미리 준비할 수 있다.
    if following >= ready[current].release.valid_until and later[-1] > following:
        return later[len(eligible)]
    return latest


class RegionalModels:
    """한 지역에서 이전·신규 두 묶음만 보관하고 응답을 시작한 회차는 고정한다."""

    def __init__(self, tenant: str):
        self.tenant = tenant
        self.region = TENANT_REGIONS[tenant]
        self.stations = StationStore(tenant)
        self._refresh_lock = Lock()
        self._lock = Lock()
        self._bundles: tuple[Bundle, ...] = ()
        self._served: OrderedDict[datetime, str] = OrderedDict()
        self._versions: dict[tuple[str, str], Release | str] = {}

    def select(self, base_time: datetime, *, pin: bool = True) -> Bundle:
        """점검은 기존 회차의 판본만 존중하고 첫 요청의 선택을 선점하지 않는다."""
        with self._lock:
            pinned = self._served.get(base_time)
            for bundle in reversed(self._bundles):
                release = bundle.release
                if pinned and release.version != pinned:
                    continue
                if release.valid_from <= base_time:
                    if base_time >= release.valid_until:
                        break  # 교체된 구판을 만료 뒤에 자동으로 되살리지 않는다.
                    if pin:
                        self._served[base_time] = release.version
                        if len(self._served) > 144:
                            self._served.popitem(last=False)
                    return bundle
        raise ServiceUnavailable

    def refresh(self, read: Read) -> bool:
        # 네트워크·검사 중에는 기존 묶음으로 계속 응답할 수 있다.
        with self._refresh_lock:
            try:
                raw = read(f"models/{self.region}/active.json", 16 * 1024)
                plan = Schedule.model_validate_json(raw)
                releases = plan.releases
                if (
                    plan.tenant_id != self.tenant
                    or plan.region != self.region
                    or (
                        len(releases) == 2
                        and releases[0].valid_from >= releases[1].valid_from
                    )
                ):
                    raise ValueError("지역 또는 적용 순서를 확인하세요.")
                return self._update(read, releases)
            except Exception as exc:  # noqa: BLE001 - 한 지역의 SDK·모델 예외만 격리
                LOG.warning(
                    "모델 갱신 실패 region=%s error=%s", self.region, type(exc).__name__
                )
                return False

    def _update(self, read: Read, releases: list[Release]) -> bool:
        # 두 판본의 식별자 충돌은 파일을 열기 전에 일정 전체에서 차단한다.
        identities = self._versions.copy()
        ready = {b.release.valid_from: b for b in self._bundles}
        if ready and releases[-1].valid_from < max(ready):
            raise ValueError("롤백은 이후 적용 시각의 새 승인 판본으로 등록하세요.")
        for release in releases:
            if (
                release.valid_from in ready
                and ready[release.valid_from].release != release
            ):
                raise ValueError("같은 적용 시각의 승인 조합을 변경할 수 없습니다.")
            for kind, version, value in (
                ("release", release.version, release),
                ("forecast", release.forecast.version, release.forecast.sha256),
                ("mileage", release.mileage.version, release.mileage.sha256),
            ):
                if identities.setdefault((kind, version), value) != value:
                    raise ValueError("같은 판본의 승인 기록 또는 명세가 변경됐습니다.")

        def component(kind: str, ref: Reference) -> Component:
            for old in ready.values():
                previous = getattr(old, kind)
                if previous.ref == ref:
                    return previous
            return load_component(read, self.region, kind, ref)

        # 재기동 시 구판 손상이 신판 복구를 막지 않게 각각 검사한다.
        ok = True
        at = current_round()
        for release in releases:
            if release.valid_from in ready:
                continue
            # 현재 판본과 바로 다음 판본이 있으면 먼 미래 가중치를 매번 내려받지 않는다.
            if any(t <= at for t in ready) and any(
                at < t < release.valid_from for t in ready
            ):
                ok = False
                continue
            try:
                policy = component("mileage", release.mileage)
                if release.center_map and not set(release.center_map.values()) <= set(
                    policy.manifest["spec"]["policy"]["center_ids"]
                ):
                    raise ValueError("정책 입력에 없는 센터가 매핑됐습니다.")
                forecast = component("forecast", release.forecast)
                # 모델 파일이 정상이어도 운영 변환기가 없는 열이면 기존 판본을 유지한다.
                feature_layout(
                    self.region,
                    forecast.manifest["feature_columns"],
                    release.valid_from,
                )
                ready[release.valid_from] = Bundle(
                    self.region, release, forecast, policy
                )
            except Exception as exc:  # noqa: BLE001 - 개별 판본 로딩 실패 격리
                LOG.warning(
                    "모델 복원 실패 region=%s version=%s error=%s",
                    self.region,
                    release.version,
                    type(exc).__name__,
                )
                ok = False
                continue
            LOG.info(
                "모델 준비 완료 region=%s version=%s", self.region, release.version
            )
        with self._lock:
            self._versions = identities
            # 새 일정 두 건이 모두 미래여도 현재 회차와 가장 가까운 다음 전환을 보존한다.
            # 첫 응답이 이미 나갔다면 같은 회차의 재시도에는 고정한 판본이 우선한다.
            at = current_round()
            starts = sorted(ready)
            effective = [t for t in starts if t <= at]
            pinned = self._served.get(at)
            current = next(
                (t for t in effective if ready[t].release.version == pinned),
                effective[-1] if effective else None,
            )
            if current is not None and current not in starts[-2:]:
                starts = [current, _next_start(ready, current, at)]
                ok = False  # 일정 전체를 보관하지 못했으므로 다음 갱신에서 다시 확인한다.
            elif current is None and len(starts) > 2:
                starts = starts[:2]
                ok = False
            self._bundles = tuple(ready[t] for t in starts[-2:])
        return ok


def _client():
    import boto3
    from botocore.config import Config

    return boto3.session.Session().client(
        "s3",
        config=Config(
            connect_timeout=2, read_timeout=5, retries={"total_max_attempts": 2}
        ),
    )


@asynccontextmanager
async def open_models(bucket: str, *, interval: float = 60):
    """지역별 독립 갱신. 클라이언트 생성 실패도 다음 주기에 재시도한다."""
    stop = asyncio.Event()
    models = {
        region: RegionalModels(tenant) for tenant, region in TENANT_REGIONS.items()
    }

    async def poll(store: RegionalModels):
        client = None

        def read(key, limit):
            nonlocal client
            if client is None:
                client = _client()
            return read_s3(client, bucket, key, limit)

        try:
            while not stop.is_set():
                await asyncio.to_thread(store.refresh, read)
                if client is not None:
                    await asyncio.to_thread(store.stations.refresh, client, bucket)
                try:
                    await asyncio.wait_for(stop.wait(), timeout=interval)
                except TimeoutError:
                    pass
        finally:
            if client is not None:
                client.close()

    async with asyncio.TaskGroup() as group:
        for store in models.values():
            group.create_task(poll(store))
        try:
            yield models
        finally:
            stop.set()
