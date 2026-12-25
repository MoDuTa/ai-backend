"""시민 제안과 동일한 정방향 후보 및 역방향 유도 기회, 센터별 수급 집계."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .city_value import city_statistics
from .contracts import PolicyInput
from .engine.citizens import MAX_OPTIONS, RADIUS_M, OfferNetwork
from .engine.network import ReturnLimit

_NO_OPTIONS = OfferNetwork({}, ReturnLimit.RACKS)


@dataclass(frozen=True, slots=True)
class _Edges:
    count: np.ndarray
    nearest: np.ndarray
    forward: np.ndarray
    source: np.ndarray
    destination: np.ndarray


@lru_cache(maxsize=4)
def _edges(network: OfferNetwork, keys: tuple[str, ...]) -> _Edges:
    """운영 지점 구성이나 기준판이 바뀔 때만 양방향 인덱스를 다시 만든다."""
    n = len(keys)
    index = {key: i for i, key in enumerate(keys)}
    count = np.zeros(n, dtype=np.int32)
    nearest = np.zeros(n)
    # 마지막 가상 행 n은 모든 값이 0이다. -1로 마지막 실제 지점을 읽지 않는다.
    forward = np.full((n, MAX_OPTIONS), n, dtype=np.int32)
    for i, key in enumerate(keys):
        # Fleet와 API가 거리·문자열 ID 순으로 정렬한 동일한 후보를 사용한다.
        for option in network.options.get(key, ()):
            if option.meters > RADIUS_M:
                break
            j = index.get(option.station_no)
            if j is None or j == i:
                continue
            if count[i] == 0:
                nearest[i] = option.meters / RADIUS_M
            if count[i] < MAX_OPTIONS:
                forward[i, count[i]] = j
            count[i] += 1
    source, slot = np.nonzero(forward != n)
    return _Edges(count, nearest, forward, source, forward[source, slot])


def valid_range(obs: PolicyInput, key: str) -> bool:
    plan = obs.range_plans.get(key)
    at = obs.snapshot.at
    return key in obs.ranges and (
        plan is None
        or (
            plan.calculated_at <= at
            and (plan.expires_at is None or at < plan.expires_at)
        )
    )


def aggregate(
    obs: PolicyInput,
    station_ids,
    center_ids,
    *,
    active,
    dispatch_open,
    reported_centers,
    include_neighbors,
):
    """정책 적용 여부와 독립적으로 마감 시점에 확인된 값만 집계한다."""
    network = obs.offer_network
    if include_neighbors and network is None:
        raise ValueError("77열 관측에는 시민 제안 기준판과 반납 조건이 필요합니다.")
    operating = sorted(
        (s for s in obs.snapshot.stations if s.operating and s.capacity > 0),
        key=lambda s: s.station_no,
    )
    keys = tuple(s.station_no for s in operating)
    if (
        include_neighbors
        and network.missing_locations
        and (missing := network.missing_locations.intersection(keys))
    ):
        raise ValueError(
            f"77열 공간 기준판에 운영 지점 {len(missing)}곳의 좌표가 없습니다: {min(missing)}"
        )
    # 56열 연결 시험은 공간 자료 없이도 가능하다. 대체 가능 여부는 미확인으로 남긴다.
    spatial = network is not None and not network.missing_locations.intersection(keys)
    edges = _edges(network if spatial else _NO_OPTIONS, keys)
    centers = {key: i for i, key in enumerate(center_ids)}
    n, c = len(keys), len(centers)
    group = np.empty(n, dtype=np.intp)
    # 미확인 값은 합에 0을 더하되 해당 분모에서는 제외한다.
    data = np.zeros((n + 1, 11))
    for i, s in enumerate(operating):
        group[i] = centers.get(s.center_id, c)
        key, stock = s.station_no, s.inventory
        if stock is not None:
            data[i, :5] = (
                stock > 0,
                network.limit.allows(stock, s.capacity) if network else False,
                stock / s.capacity,
                stock == 0,
                1,
            )
            if valid_range(obs, key):
                bounds = obs.ranges[key]
                data[i, 5:8] = (
                    max(0, bounds.minimum - stock),
                    max(0, stock - bounds.maximum),
                    1,
                )
        if forecast := obs.forecasts.get(key):
            first = forecast.first_30m
            data[i, 8:] = first.rentals, first.returns, 1

    # 정방향은 지점당 최대 3개, 역방향은 들어오는 모든 간선을 합산한다.
    (
        rent,
        back,
        ratios,
        empty,
        known,
        low,
        high,
        bounded,
        rentals,
        returns,
        predicted,
    ) = data[edges.forward].sum(axis=1).T
    bounded_centers = np.bincount(group, weights=data[:n, 7], minlength=c + 1)[:c] > 0
    by_center = np.bincount(group, weights=data[:n, 5], minlength=c + 1)[:c]
    city = city_statistics(
        obs,
        active=active,
        dispatch_open=dispatch_open,
        operating=operating,
        reported_centers=reported_centers,
        known=data[:n, 4],
        empty=data[:n, 3],
        bounded=data[:n, 7],
        shortage=data[:n, 5],
        surplus=data[:n, 6],
        predicted=data[:n, 10],
        rentals=data[:n, 8],
        center_shortage=by_center[bounded_centers],
        has_alternative=rent > 0,
        alternatives_known=spatial & (known == np.minimum(edges.count, MAX_OPTIONS)),
    )
    if not include_neighbors:
        return city, None, None

    incoming = np.column_stack(
        [
            np.bincount(edges.destination, weights=data[edges.source, col], minlength=n)
            for col in (8, 9, 10)
        ]
    )
    nearby = np.column_stack(
        (
            edges.count,
            edges.nearest,
            rent,
            back,
            ratios / np.maximum(known, 1),
            low,
            high,
            empty,
            rentals,
            returns,
            incoming[:, :2] * data[:n, :2],
            known,
            bounded,
            predicted,
            incoming[:, 2],
            edges.count > 0,
        )
    )
    # 센터 수급은 실제 유효 범위 기준이다. 정책망의 활성 지점 평균과 구분한다.
    totals = np.bincount(group, minlength=c + 1)[:c]
    supply = np.column_stack(
        (
            by_center,
            np.bincount(group, weights=data[:n, 6], minlength=c + 1)[:c],
            np.bincount(group, weights=data[:n, 4], minlength=c + 1)[:c],
        )
    )
    supply[:, 2] /= np.maximum(totals, 1)
    slots = {key: i for i, key in enumerate(station_ids)}
    ordered = np.zeros((len(slots) + 1, nearby.shape[1]))
    ordered[[slots.get(key, len(slots)) for key in keys]] = nearby
    return city, ordered[:-1], supply
