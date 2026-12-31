"""승인된 E0-A v5의 CPU 추론. 예측값·적정 재고·트럭 현황은 정책에 넣지 않는다."""

import logging
from calendar import monthrange
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from math import cos, sin, tau

import numpy as np

from ai_backend.api.prediction_input import PredictRequest, StationInput
from ai_backend.api.prediction_output import Mileage as WireMileage
from ai_backend.rebalancing.contracts import Mileage
from ai_backend.rebalancing.engine.citizens import OfferNetwork
from ai_backend.rebalancing.joint_policy import MILEAGE

from .artifacts import Component
from .auth import TENANT_REGIONS
from .features import FeatureInputs
from .releases import Bundle

LOG = logging.getLogger(__name__)
SLOT = timedelta(minutes=10)


@dataclass(frozen=True)
class MileageInputs:
    """같은 회차에 고정된 월 예산 스냅숏과 공개 번호 기준의 거리 후보."""

    tenant_id: str
    base_time: datetime
    station_sha256: str
    network: OfferNetwork
    month: str
    version: str
    snapshot_at: datetime
    received_at: datetime
    limit: int
    remaining: int


type MileageProvider = Callable[[PredictRequest, Bundle], MileageInputs | None]


@dataclass(frozen=True)
class Proposal:
    original: WireMileage
    display: WireMileage


@dataclass(frozen=True)
class MileageResult:
    version: str
    status: str
    budget_version: str | None = None
    offers: dict[str, Proposal] = field(default_factory=dict)


def _points(action: Mileage) -> WireMileage:
    return WireMileage(
        rentalMileageEnabled=action.rental_points > 0,
        rentalMileage=action.rental_points,
        returnMileageEnabled=action.return_points > 0,
        returnMileage=action.return_points,
    )


def _nearby(key: str, stations: dict[str, StationInput], network: OfferNetwork):
    # 고정 후보 중 이번 회차에 유효한 지점을 먼저 고른 뒤 거리·번호 순서로 자른다.
    if key in network.missing_locations:
        return (0,) * 6
    distances = {}
    for option in network.options.get(key, ()):
        other = option.station_no
        if (
            other in stations
            and other != key
            and other not in network.missing_locations
            and option.meters <= 300
        ):
            if other in distances:
                raise ValueError("E0-A 이웃이 중복되었습니다.")
            distances[other] = option.meters
    if not distances:
        return (0,) * 6
    nearest = sorted(distances, key=lambda k: (distances[k], k))[:3]
    peers = [stations[k] for k in nearest]
    recent = (-1, -1)
    if all(s.rentals[1] is not None and s.returns[1] is not None for s in peers):
        recent = (
            np.log1p(sum(s.rentals[1] for s in peers)),
            np.log1p(sum(s.returns[1] for s in peers)),
        )
    return (
        len(peers),
        distances[nearest[0]],
        sum(s.normal_inventory / s.capacity for s in peers) / len(peers),
        sum(s.normal_inventory == 0 for s in peers),
        *recent,
    )


def _observations(
    request: PredictRequest, inputs: MileageInputs, spec: dict, *, is_holiday: bool
):
    at = request.base_time
    cutoff = at - timedelta(minutes=2)
    policy = spec["policy"]
    stations = {
        s.station_id: s
        for s in request.stations
        if s.operating and cutoff - SLOT < s.snapshot_at <= cutoff
    }
    centers = {key: i for i, key in enumerate(policy["center_ids"])}
    keys = [
        k
        for k in policy["station_ids"]
        if k in stations and stations[k].center_id in centers
    ]
    minutes = at.hour * 60 + at.minute
    angle = tau * minutes / 1440
    calendar = (
        sin(angle),
        cos(angle),
        at.weekday(),
        at.weekday() >= 5,
        is_holiday,
    )
    left = 1 - ((at.day - 1) * 1440 + minutes) / (
        monthrange(at.year, at.month)[1] * 1440
    )
    rows = np.zeros((len(keys), 26), np.float32)
    for i, key in enumerate(keys):
        s = stations[key]
        stock = s.normal_inventory
        rows[i, :4] = stock, s.capacity, stock / s.capacity, stock == 0
        for j, (rental, returned) in enumerate(zip(s.rentals, s.returns, strict=True)):
            if rental is not None and returned is not None:
                rows[i, 4 + 2 * j : 6 + 2 * j] = rental, returned
                rows[i, 10 + j] = 1
        rows[i, 13:18] = calendar
        rows[i, 18:24] = _nearby(key, stations, inputs.network)
        rows[i, 24:] = inputs.remaining / inputs.limit, left
    if not np.isfinite(rows).all():
        raise ValueError("E0-A 관측값 오류")
    return keys, rows, [centers[stations[k].center_id] for k in keys]


def _actions(
    component: Component, rows: np.ndarray, centers: list[int]
) -> list[int | None]:
    """v5의 저장된 통계와 Actor만 사용한다. Critic·학습 환경은 실행하지 않는다."""
    import torch
    from torch.nn.functional import linear

    state = component.models
    policy = component.manifest["spec"]["policy"]
    columns = policy["columns"]
    transforms = policy["transforms"]

    def layer(name, x):
        return linear(x, state[name + ".weight"], state[name + ".bias"])

    with component.predict_lock, torch.inference_mode():
        x = torch.tensor(rows, device="cpu")
        valid = x[:, [columns.index(c) for c in policy["valid_if"]]].bool()
        logs = [t == "log1p_z" for t in transforms]
        x[:, logs] = x[:, logs].log1p()
        raw = x.new_tensor([t == "raw" for t in transforms], dtype=torch.bool)
        x = torch.where(raw, x, (x - state["mean"]) / state["scale"]).masked_fill(
            ~valid, 0
        )
        if not torch.isfinite(x).all():
            raise ValueError("E0-A 정규화 오류")
        encoded = layer("encoder.0", x).tanh()
        ids = x.new_tensor(centers, dtype=torch.long)
        count = len(policy["center_ids"])
        sums = encoded.new_zeros((count, encoded.shape[1])).index_add(0, ids, encoded)
        means = sums / torch.bincount(ids, minlength=count).clamp_min(1)[:, None]
        joined = torch.cat((encoded, means[ids]), dim=1)
        scores = layer("actor.2", layer("actor.0", joined).tanh()).log_softmax(dim=1)
        # 센터 평균까지 계산한 최종 점수에서 지점별로 다섯 행동이 모두 유효해야 한다.
        available = torch.isfinite(scores).all(dim=1)
        if not available.any():
            raise ValueError("E0-A 행동 점수 오류")
        return [
            index if ok else None
            for index, ok in zip(
                scores.argmax(dim=1).tolist(), available.tolist(), strict=True
            )
        ]


def predict_mileage(
    request: PredictRequest,
    bundle: Bundle,
    provider: MileageProvider | None,
    *,
    sources: FeatureInputs | None = None,
) -> MileageResult:
    """정책 장애가 유효한 수요 예측을 막지 않도록 보류와 명시적 0P를 구분한다."""
    component = bundle.mileage
    version = component.ref.version
    at = request.base_time
    cutoff = at - timedelta(minutes=2)
    try:
        inputs = provider(request, bundle) if provider else None
        if inputs is None:
            return MileageResult(version, "missing_inputs")
        spec = component.manifest["spec"]
        if (
            bundle.stations is None
            or bundle.stations.tenant != request.tenant_id
            or inputs.tenant_id != request.tenant_id
            or TENANT_REGIONS.get(request.tenant_id) != bundle.region
            or spec["region"] != bundle.region
            or inputs.station_sha256 != bundle.stations.digest
            or inputs.base_time != at
        ):
            return MileageResult(version, "input_mismatch")
        if (
            not inputs.version.strip()
            or inputs.month != at.strftime("%Y-%m")
            or not cutoff - SLOT < inputs.snapshot_at <= inputs.received_at <= cutoff
            or type(inputs.limit) is not int
            or type(inputs.remaining) is not int
            or inputs.limit <= 0
            or not 0 <= inputs.remaining <= inputs.limit
        ):
            return MileageResult(version, "invalid_budget")
        # 학습 명세의 공휴일 목록은 학습 기간에만 유효하다.
        names = (
            sources.holiday_names(at.date())
            if sources is not None
            and sources.matches(bundle.region, at, bundle.stations.digest)
            else None
        )
        if names is None:
            return MileageResult(version, "missing_calendar", inputs.version)
        keys, rows, centers = _observations(
            request, inputs, spec, is_holiday=bool(names)
        )
        if not keys:
            return MileageResult(version, "no_active_stations", inputs.version)
        actions = _actions(component, rows, centers)
        offers = {}
        for key, index in zip(keys, actions, strict=True):
            if index is None:
                continue
            action = MILEAGE[index]
            display = action if inputs.remaining >= action.points else Mileage.NONE
            offers[key] = Proposal(_points(action), _points(display))
        return MileageResult(
            version,
            "available" if inputs.remaining else "exhausted",
            inputs.version,
            offers,
        )
    except Exception as exc:  # noqa: BLE001 - 공급자·추론 오류는 마일리지만 보류한다
        LOG.warning("E0-A 추론 보류 version=%s error=%s", version, type(exc).__name__)
        return MileageResult(version, "error")
