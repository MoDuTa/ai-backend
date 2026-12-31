"""독립 정책 추론 요청을 마감 시각에 고정하여 서비스 ID를 원본 번호로 변환한다."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal, Self

from pydantic import ConfigDict, Field, model_validator

from ai_backend.rebalancing.contracts import (
    CenterState,
    InventoryRange,
    NetworkSnapshot,
    StationState,
    Usage,
)

from .prediction_input import (
    Count,
    CurrentPlan,
    FullAvailable,
    FullMissing,
    Identifier,
    Kst,
    Round,
    StationInput,
    next_boundary,
    unique,
)

REGIONS = {"001": "seoul", "002": "daejeon"}
LEAD = timedelta(minutes=2)
SLOT = timedelta(minutes=10)


@dataclass(frozen=True, slots=True)
class StationRef:
    """지역별 대여소 기준판에서 읽은 원본 번호·담당 센터·거치대 수."""

    source_id: str
    center_id: str
    capacity: int

    def __post_init__(self):
        for key in (self.source_id, self.center_id):
            if not isinstance(key, str) or not key or key.strip() != key:
                raise ValueError("대여소·센터 식별자가 올바르지 않습니다.")
        if type(self.capacity) is not int or self.capacity <= 0:
            raise ValueError("거치대 수는 양의 정수여야 합니다.")


def _fresh(snapshot: datetime, received: datetime, cutoff: datetime) -> bool:
    # 관측도 수신도 마감 미만이어야 한다. 10분 이상 지난 자료는 사용하지 않는다.
    return cutoff - SLOT < snapshot <= received < cutoff


class StationRecord(StationInput):
    """rentals와 returns는 입력 마감 직전의 누적 실적이다."""

    received_at: Kst
    normal_inventory: Count | None


class Operations(FullAvailable):
    received_at: Kst
    current_plan: CurrentPlan | None = None


class NoOperations(FullMissing):
    current_plan: CurrentPlan | None = None


@dataclass(frozen=True, slots=True)
class Inputs:
    snapshot: NetworkSnapshot
    bands: Mapping[str, InventoryRange]
    plans: Mapping[str, CurrentPlan]
    service_ids: Mapping[str, str]
    held: Mapping[str, str] | None = None


def _request_schema(schema: dict) -> None:
    # 구 클라이언트의 값은 역직렬화 전에 버린다. 정책 입력과 회차 해시에 넣지 않는다.
    schema["properties"]["budget"] = {
        "deprecated": True,
        "description": "이전 v2 요청 호환용. 값의 형식과 관계없이 무시하므로 새 요청에서는 생략하세요.",
    }


class IndependentRequest(Round):
    """한 회차 전체 입력. 배차 현황이 없을 때도 대여소 기준판은 독립적으로 검증한다."""

    model_config = ConfigDict(json_schema_extra=_request_schema)

    bundle_version: Identifier
    plan_type: Literal["FULL_PLAN", "TRUCK_TARGETS"]
    stations: list[StationRecord] = Field(min_length=1)
    centers: list[Operations | NoOperations] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def ignore_legacy_budget(cls, value):
        """구 v2의 예산은 입력 검증과 동일 회차 재시도 판정 전에 버린다."""
        if isinstance(value, dict) and "budget" in value:
            return {k: v for k, v in value.items() if k != "budget"}
        return value

    @property
    def cutoff(self) -> datetime:
        return self.base_time - LEAD

    @model_validator(mode="after")
    def check_identifiers(self) -> Self:
        if self.tenant_id not in REGIONS:
            raise ValueError("지원하지 않는 지자체입니다.")
        unique(self.stations, "station_id")
        unique(self.centers, "center_id")
        for center in self.centers:
            if center.operations_available:
                unique(center.stations, "station_id")
            if center.current_plan:
                if self.plan_type != "TRUCK_TARGETS":
                    raise ValueError("전체 계획은 이전 재고 기준을 받지 않습니다.")
                unique(center.current_plan.stations, "station_id")
        # 유효 범위를 벗어난 연도는 시각 계산 전에 형식 오류로 처리한다.
        try:
            _ = self.cutoff - SLOT
        except OverflowError as exc:
            raise ValueError("입력 마감이 허용 범위를 벗어납니다.") from exc
        return self

    def bind(
        self,
        refs: Mapping[str, StationRef],
        *,
        split=False,
        center_map: Mapping[str, str] | None = None,
    ) -> Inputs:
        """같은 서비스 ID라도 지역을 넘나들지 않는다. 마감 뒤 재고는 0 대신 결측이다."""

        def station_ref(key: str, center: str):
            ref = refs.get(key)
            if not ref or ref.center_id != center:
                raise ValueError("소속 센터 또는 대여소가 다릅니다.")
            return ref

        service_ids = {}
        held = {}
        if split:
            # 호출 지역의 CSV에 매핑된 지점만 계산하고 센터는 현행 요청값으로 대체한다.
            valid_refs = {}
            for row in self.stations:
                key = row.station_id
                ref = refs.get(key)
                if ref is None:
                    held[key] = "STATION_NOT_FOUND"
                elif ref.capacity != row.capacity:
                    held[key] = "CAPACITY_MISMATCH"
                else:
                    valid_refs[key] = StationRef(
                        ref.source_id, row.center_id, row.capacity
                    )
            refs = valid_refs
        for row in self.stations:
            if row.station_id in held:
                continue
            ref = station_ref(row.station_id, row.center_id)
            if ref.capacity != row.capacity:
                raise ValueError("거치대 수가 기준판과 다릅니다.")
            service_ids[ref.source_id] = row.station_id

        pending = {}
        bands = {}
        plans = {}
        center_ids = {ref.center_id for ref in refs.values()}
        # 소속은 원래 요청 번호로 검증하고, 보류 지점을 제외한 뒤 학습 번호로 변환한다.
        mapping = center_map or {}
        names = {key: mapping.get(key, key) for key in center_ids}
        if len(set(names.values())) != len(names):
            raise ValueError("센터 매핑이 중복됩니다.")
        centers = {
            names[row.center_id]: CenterState(names[row.center_id])
            for row in self.stations
            if row.station_id not in held
        }
        for center in self.centers:
            name = center.center_id
            if not split and name not in center_ids:
                raise ValueError("지역 기준판에 없는 센터입니다.")
            plan = center.current_plan
            if plan is not None:
                valid = (
                    plan.valid_from < self.cutoff
                    and self.base_time < plan.valid_until
                    and plan.valid_until == next_boundary(plan.valid_from)
                )
                if valid and name in names:
                    plans[names[name]] = plan
                for band in plan.stations:
                    if split and band.station_id not in refs:
                        continue
                    ref = station_ref(band.station_id, name)
                    if band.max_inventory > ref.capacity:
                        raise ValueError("재고 상한이 거치대 수보다 큽니다.")
                    if valid and ref.source_id in service_ids:
                        bands[ref.source_id] = InventoryRange(
                            band.min_inventory,
                            band.target_inventory,
                            band.max_inventory,
                        )
            if not center.operations_available:
                continue
            valid = _fresh(center.snapshot_at, center.received_at, self.cutoff)
            for work in center.stations:
                if split and work.station_id not in refs:
                    continue
                ref = station_ref(work.station_id, name)
                if valid:
                    pending[ref.source_id] = work
            if valid and name in names:
                centers[names[name]] = CenterState(
                    names[name],
                    center.active_truck_count,
                    center.normal_load,
                    center.damaged_load,
                    center.free_capacity,
                    operations_at=center.snapshot_at,
                )

        stations = []
        for row in self.stations:
            if row.station_id in held:
                continue
            key = refs[row.station_id].source_id
            valid = (
                self.cutoff - SLOT < row.snapshot_at <= self.cutoff
                if split
                else _fresh(row.snapshot_at, row.received_at, self.cutoff)
            )
            work = pending.get(key)
            usage = tuple(
                Usage(a, b) if valid else Usage()
                for a, b in zip(row.rentals, row.returns, strict=True)
            )
            stations.append(
                StationState(
                    key,
                    names[row.center_id],
                    row.capacity,
                    row.normal_inventory if valid else None,
                    row.operating,
                    *usage,
                    pending_delivery=work.pending_delivery_qty if work else None,
                    pending_pickup=work.pending_pickup_qty if work else None,
                    in_progress=work.in_progress if work else False,
                    arrival_protected=work.arrival_protected if work else False,
                    next_eta=work.next_eta if work else None,
                )
            )
        snapshot = NetworkSnapshot(
            self.base_time,
            tuple(sorted(stations, key=lambda s: s.station_no)),
            tuple(centers[key] for key in sorted(centers)),
            lead_minutes=2,
        )
        return Inputs(snapshot, bands, plans, service_ids, held)
