"""Prediction v1.0 응답. 성공으로 전송하기 전에 요청 원본과 범위·소속·수량을 대조한다."""

from datetime import timedelta
from hashlib import sha256
from math import isclose
from typing import Annotated, Literal, Self

from pydantic import (
    Field,
    FieldSerializationInfo,
    TypeAdapter,
    field_serializer,
    model_validator,
)

from .prediction_input import (
    STORED_ID_MAX_LENGTH,
    Band,
    Count,
    Identifier,
    Kst,
    PredictRequest,
    Round,
    StoredId,
    WireModel,
    next_boundary,
    unique,
)


class Forecast(WireModel):
    rental: float = Field(ge=0)
    returned: float = Field(alias="return", ge=0)
    inventory: float


class TargetsHorizons(WireModel):
    after_30: Forecast = Field(alias="30")
    after_60: Forecast = Field(alias="60")


class FullHorizons(TargetsHorizons):
    after_120: Forecast = Field(alias="120")


class Mileage(WireModel):
    rental_mileage_enabled: bool
    rental_mileage: Count = Field(le=300)
    return_mileage_enabled: bool
    return_mileage: Count = Field(le=300)

    @model_validator(mode="after")
    def check_points(self) -> Self:
        if self.rental_mileage_enabled != (
            self.rental_mileage > 0
        ) or self.return_mileage_enabled != (self.return_mileage > 0):
            raise ValueError("마일리지 활성 여부와 제안 금액이 다릅니다.")
        return self


class StationResult(WireModel):
    station_id: Identifier
    center_id: Identifier
    prediction_available: bool
    rl_available: bool
    mileage: Mileage | None

    @model_validator(mode="after")
    def check_support(self) -> Self:
        if (
            self.prediction_available != (self.predictions is not None)
            or self.rl_available != (self.mileage is not None)
            or (self.rl_available and not self.prediction_available)
        ):
            raise ValueError("지점별 지원 여부와 결과가 다릅니다.")
        return self


class TargetsStation(StationResult):
    predictions: TargetsHorizons | None


class FullStation(StationResult):
    predictions: FullHorizons | None


class TargetsTask(WireModel):
    station_id: Identifier
    truck_action: Literal["DELIVERY", "PICKUP", "NONE"]
    truck_target_inventory: Count | None

    @model_validator(mode="after")
    def check_action(self) -> Self:
        if (self.truck_action == "NONE") != (self.truck_target_inventory is None):
            raise ValueError("트럭 행동과 목표가 다릅니다.")
        return self


class FullTask(TargetsTask, Band):
    recommended_qty: Count


class PlanResult(WireModel):
    center_id: Identifier
    plan_id: StoredId


class FullCenter(PlanResult):
    valid_from: Kst
    valid_until: Kst
    stations: list[FullTask | Band] = Field(min_length=1)


class TargetsCenter(PlanResult):
    stations: list[TargetsTask] = Field(min_length=1)


class PolicyResult(Round):
    policy_id: StoredId
    policy_version: Identifier | None
    forecast_version: Identifier | None
    policy_until: Kst

    @field_serializer("forecast_version", "policy_version", when_used="json")
    def public_version(
        self, version: str | None, info: FieldSerializationInfo
    ) -> StoredId | None:
        """Keep the original version in Python and bound its public JSON value."""
        if version is None or len(version) <= STORED_ID_MAX_LENGTH:
            return version
        prefix = "ml" if info.field_name == "forecast_version" else "rl"
        return f"{prefix}-{sha256(version.encode()).hexdigest()[:32]}"


class FullResponse(PolicyResult):
    plan_type: Literal["FULL_PLAN"]
    stations: list[FullStation]
    centers: list[FullCenter]


class TargetsResponse(PolicyResult):
    plan_type: Literal["TRUCK_TARGETS"]
    stations: list[TargetsStation]
    centers: list[TargetsCenter]


PredictResponse = Annotated[
    FullResponse | TargetsResponse, Field(discriminator="plan_type")
]
_response = TypeAdapter(PredictResponse)


def _check_forecasts(station, result):
    if result.predictions is None:
        return
    previous = (0, 0)
    for _, forecast in result.predictions:
        expected = station.normal_inventory - forecast.rental + forecast.returned
        if not isclose(expected, forecast.inventory, abs_tol=1e-8, rel_tol=0):
            raise ValueError("누적 대여·반납과 재고 전망이 다릅니다.")
        if forecast.rental < previous[0] or forecast.returned < previous[1]:
            raise ValueError("예측 길이에 따라 누적 수요가 감소합니다.")
        previous = (forecast.rental, forecast.returned)


def _check_task(task, band, station):
    target = task.truck_target_inventory
    stock = station.normal_inventory
    if task.truck_action == "DELIVERY" and not (
        band.min_inventory <= target <= band.target_inventory and target > stock
    ):
        raise ValueError("배치 목표가 유효하지 않습니다.")
    if task.truck_action == "PICKUP" and not (
        band.target_inventory <= target <= band.max_inventory and target < stock
    ):
        raise ValueError("수거 목표가 유효하지 않습니다.")
    if isinstance(task, FullTask) and task.recommended_qty != (
        0 if target is None else abs(target - stock)
    ):
        raise ValueError("초기 권장량과 목표가 다릅니다.")


def checked_response(request: PredictRequest, payload: dict) -> PredictResponse:
    """센터 결과의 순서와 무관하게 ID로 검증하고 지점별 응답은 요청 순서로 맞춘다."""
    response = _response.validate_python(payload)
    if any(
        getattr(request, key) != getattr(response, key)
        for key in (*Round.model_fields, "plan_type")
    ):
        raise ValueError("요청과 다른 지자체 또는 회차입니다.")
    if response.policy_until != request.base_time + timedelta(minutes=10):
        raise ValueError("정책 만료 시각이 다릅니다.")
    stations = unique(request.stations, "station_id")
    centers = unique(request.centers, "center_id")
    results = unique(response.stations, "station_id")
    plans = unique(response.centers, "center_id")
    if stations.keys() != results.keys() or not plans.keys() <= centers.keys():
        raise ValueError("대여소 누락 또는 요청에 없는 지점·센터입니다.")
    supported = set()
    for key, s in stations.items():
        row = results[key]
        if row.center_id != s.center_id:
            raise ValueError("지점 소속이 다릅니다.")
        _check_forecasts(s, row)
        if row.rl_available:
            if not s.operating or not centers[s.center_id].current_at(
                request.base_time
            ):
                raise ValueError(
                    "운영 중지 또는 최신 운행 현황이 없는 센터에 정책을 제안했습니다."
                )
            supported.add(key)
    if bool(supported) != (response.policy_version is not None) or any(
        row.prediction_available for row in response.stations
    ) != (response.forecast_version is not None):
        raise ValueError("모델 제공 범위와 판본이 다릅니다.")

    actions = set()
    for center_id, plan in plans.items():
        if isinstance(plan, FullCenter):
            if (
                plan.valid_from != request.base_time
                or plan.valid_until != next_boundary(request.base_time)
            ):
                raise ValueError("전체 계획 유효 기간이 다릅니다.")
            bands = tasks = unique(plan.stations, "station_id")
        else:
            current = centers[center_id].current_plan
            if plan.plan_id != current.plan_id:
                raise ValueError("갱신 요청의 계획 ID가 다릅니다.")
            bands = unique(current.stations, "station_id")
            tasks = unique(plan.stations, "station_id")
        for key, task in tasks.items():
            row = results.get(key)
            if (
                row is None
                or row.center_id != center_id
                or not row.prediction_available
            ):
                raise ValueError(
                    "계획에 미지원 지점 또는 다른 센터의 대여소가 있습니다."
                )
            band = bands.get(key)
            if band is None or band.max_inventory > stations[key].capacity:
                raise ValueError("유효한 재고 기준이 없습니다.")
            if isinstance(task, TargetsTask):
                _check_task(task, band, stations[key])
                actions.add(key)
    if actions != supported:
        raise ValueError("정책 지원 지점과 트럭 목표 목록이 다릅니다.")
    response.stations = [results[key] for key in stations]
    return response
