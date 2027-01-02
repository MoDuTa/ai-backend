"""독립형 정책 간 원 운행을 맞춘다. 개인별 ID와 배열은 하루 대조 뒤 폐기한다."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import date, time, timedelta
from fractions import Fraction
from math import isclose, isfinite
from types import SimpleNamespace

import numpy as np

from ..date_split import comparison_dates
from ..engine import SimulationEngine, Trip
from ..engine.citizens import SECONDS_PER_METER
from ..mileage_rules import RULES
from .day import STEPS, ratio
from .p68 import Criteria
from .request_samples import (
    DIRECTIONS,
    DISTRICTS,
    FAILED,
    PENDING,
    RENT,
    RETURN,
    SUCCESS,
    UNSEEN,
    RequestIndex,
    RequestSample,
)

POLICIES = ("B", "C", "E0-A")
MATRIX_POLICIES = (*POLICIES, "T0", "T", "T+E0-A")
BATCH_SCHEMA = 11
# 실행 코드에서 검증할 항목과 별도 민감도·시민 부담 검토가 필요한 항목이다.
SAFETY_CHECKS = (
    "registration",
    "quantity",
    "unique_approvals",
    "limits",
    "actions",
    "cutoff",
    "finite",
    "fleet",
    "peak",
    "supply",
    "p95",
    "direction",
)
SERVICE = (
    "rental_attempts",
    "rental_failures",
    "return_attempts",
    "return_failures",
    "requests",
    "abandonments",
)
COST = ("approved_points", "distance_m", "work_seconds")
BOUNDARY_MISMATCH = "두 검증 주간의 마감 정산 경계 불일치"


def weekly_boundaries_match(rows, expected):
    """공식 검증은 두 주, 단축 실행은 지정한 연속 날짜 구간의 마지막 날에 마감한다."""
    days = set(expected)
    ends = {
        (day, seed)
        for day, seed in days
        if ((date.fromisoformat(day) + timedelta(days=1)).isoformat(), seed) not in days
    }
    return bool(ends) and all(
        row.get("terminal") is ((row["day"], row["seed"]) in ends) for row in rows
    )


def settlement_status(row):
    """주중 이월은 정상이다. 주간 마감 후 명목 금액이 0이어도 운행은 남을 수 있다."""
    if not row["terminal"]:
        return "이월"
    trips, points = row["unsettled_trips"], row["unsettled_points"]
    if any(type(n) is not int or n < 0 for n in (trips, points)):
        raise ValueError("주간 마감의 미정산 운행과 금액을 확인하세요.")
    if points:
        return "금액 미정산"
    if trips:
        return "운행 미결"
    return "정산 완료"


@dataclass(frozen=True, slots=True)
class DaySample:
    meta: dict
    sample: RequestSample
    peaks: dict
    trips_hash: str
    continuing: frozenset[str] = frozenset()
    walk_tail: dict[str, float] = field(default_factory=dict)
    original_counts: dict[str, dict[str, int]] = field(default_factory=dict)


def _whole(value: float) -> int:
    result = round(value)
    if value < 0 or not isclose(value, result, rel_tol=0, abs_tol=1e-6):
        raise ValueError("거리와 작업시간은 음이 아닌 정수 m·초 단위여야 합니다.")
    return result


def report_totals(report):
    """일별 수집과 재조회에서 같은 단위로 운행·승인·정산 근거를 계산한다."""
    reward = report["reward"]
    city = reward["seoul"]
    settlement = report["settlement"]
    final = settlement["final"] if settlement else {}
    return {
        "approved_points": city["approved_points"],
        "distance_m": _whole(city["distance_km"] * 1000),
        "work_seconds": _whole(city["handling_minutes"] * 60),
        "terminal": settlement is not None,
        "unsettled_trips": final.get("unsettled_trips"),
        "unsettled_points": final.get("unsettled_points"),
        "operations_measured": reward["distance_measured"]
        and reward["handling_measured"],
        "data_coverage": ratio(report["coverage"]["initialized"], report["stations"]),
    }


class SampleCollector:
    """run_day 직전에 생성해 on_step을 연결한다. 수집 중 정책이나 원장을 변경하지 않는다."""

    def __init__(
        self,
        engine: SimulationEngine,
        *,
        signature: dict | None = None,
        originals: Mapping[str, Trip] | None = None,
        districts=None,
    ):
        self.engine = engine
        initial = engine.snapshot
        if initial.at.time() != time(
            1 if getattr(engine, "operating_day", None) else 0
        ):
            raise ValueError("운영일 초기 상태에서 수집을 시작하세요.")
        self.start = initial.at
        self.inputs = engine.input_signature() if signature is None else signature
        self.originals = dict(originals or {})
        # 전날 걸어오던 대여자는 아직 운행 중이 아니다. 실제 도착일에 결과를
        # 대조하되 어제 실패한 뒤의 재시도까지 오늘의 첫 시도로 세지 않는다.
        opening = engine.walk_opening
        walks = opening.rentals
        carry = []
        for trip in engine.in_transit.values():
            move = engine.pending_choices.get(trip.trip_id)
            destination = move.original if move else trip.destination
            # 유도 지점에서 다시 출발한 경우 move.original은 중간 지점이다.
            context = getattr(trip, "retry_context", None)
            if context:
                destination = context[0]
            carry.append(
                Trip(trip.trip_id, trip.start, trip.end, trip.origin, destination)
            )
        for walk in walks:
            trip = walk.trip
            origin = (
                walk.retry_context[0] if walk.retry_context else walk.choice.original
            )
            carry.append(
                Trip(trip.trip_id, trip.start, trip.end, origin, trip.destination)
            )
        data = SimpleNamespace(
            initial=initial,
            trips=engine.input_trips,
            carry_in=carry,
        )
        source = RequestIndex(
            data,
            carried_rental_retries=(w.trip.trip_id for w in walks if w.choice.retry),
        )
        # 주간 시작 시 이동 중인 운행은 주간 내내 반납되지 않아도 첫날에 센다.
        # 일별 표본과 겹치면 한 번만 세고, 이후 반납일에는 다시 더하지 않는다.
        self.repeated_movements = 0
        self.opening_only_movements = 0
        for trip in carry:
            key = trip.trip_id
            i = source.index[key]
            in_daily = source.group[RENT][i] >= 0 or source.group[RETURN][i] >= 0
            if key not in self.originals:
                self.originals[key] = trip
                if not in_daily:
                    self.opening_only_movements += 1
            elif in_daily:
                self.repeated_movements += 1
        # 전날 재고 미상으로 시작한 재시도는 포기율의 확정 표본에도 넣지 않는다.
        self.prior_retries = [
            source.index[w.trip.trip_id]
            for w in walks
            if w.retry_context and w.retry_context[1]
        ]
        if districts is not None:
            source.locate((*data.trips, *data.carry_in), self.originals, districts)
        self._sample = RequestSample(source)
        self.walk_tail = {}
        # 반납 재시도의 최초 시도는 전날에 있다. 오늘의 도착 사건·원 권역은 유지한다.
        self.prior_return_retries = [
            source.index[move.trip_id]
            for move in engine.pending_choices.values()
            if move.kind is RETURN and move.retry
        ]
        self._sample.collect_opening(opening, engine.pending_choices.values())
        self.peaks = {
            k: np.zeros(len(source.index), dtype=bool) for k in DIRECTIONS.values()
        }
        # 유도 목적지와 도착 시각이 달라져도 원 요청의 권역·출퇴근 구간으로 대조한다.
        for trips in (data.trips, data.carry_in):
            for trip in trips:
                original = self.originals.get(trip.trip_id, trip)
                for kind, at in ((RENT, original.start), (RETURN, original.end)):
                    self.peaks[kind][source.index[trip.trip_id]] = (
                        7 <= at.hour < 9 or 17 <= at.hour < 19
                    )
        self.steps = 0
        self.approved = 0

    def next_originals(self, rides, walks):
        """주간 경계 안에서만 이월 ID의 원 시각을 유지한다. 평가 파일에는 저장하지 않는다."""
        remaining = {r.trip_id for r in rides} | {w.trip.trip_id for w in walks.rentals}
        result = {
            key: self.originals[key] for key in remaining if key in self.originals
        }
        result.update(
            (r.trip_id, r) for r in self.engine.input_trips if r.trip_id in remaining
        )
        return result

    def on_step(self, result):
        if result.snapshot.at != self.start + timedelta(minutes=10 * (self.steps + 1)):
            raise ValueError("수집 회차가 누락되거나 중복되었습니다.")
        self.steps += 1
        # 승인 시각과 원요청일이 다를 수 있다. 비용은 지급 원장의 해당일 승인으로만 집계한다.
        self.approved += sum(p.approved for p in result.payments)
        self._sample.collect(replace(result, payments=()))
        # 자정 이후 반납 후 보행은 다음 날 ID가 사라지므로, 공통 요청용 잔여분만 보관한다.
        if result.snapshot.at == self._sample.source.end:
            for event in result.events:
                if event.post_walk_m:
                    tail = (
                        event.post_walk_m * SECONDS_PER_METER
                        - (result.snapshot.at - event.at).total_seconds()
                    )
                    if tail > 0:
                        self.walk_tail[event.event_id] = tail

    def _original_masks(self, *, terminal: bool):
        """원요청은 방향별 최초 시도일에 센다. 주간 마감에는 남은 미결도 센다."""
        sample = self._sample
        masks = {kind: group >= 0 for kind, group in sample.source.group.items()}
        masks[RETURN][self.prior_return_retries] = False
        if not terminal:
            # 첫 대여 보행이 길어지면 예정 반납까지 다음 날로 밀릴 수 있다.
            # 이미 오늘 최초 시도에 실패한 재시도는 오늘 분모에 남긴다.
            for walk in self.engine.walk_opening.rentals:
                i = sample.source.index[walk.trip.trip_id]
                if not walk.choice.retry:
                    masks[RENT][i] = False
                masks[RETURN][i] = False
            for key in self.engine.in_transit:
                i = sample.source.index[key]
                if sample.first[RETURN][i] in (UNSEEN, PENDING):
                    masks[RETURN][i] = False
        return masks

    def finish(self, report: dict, *, day: str, seed: int, policy: str) -> DaySample:
        if (
            day != self.start.date().isoformat()
            or type(seed) is not int
            or seed != self.inputs["citizen_seed"]
            or (
                policy not in MATRIX_POLICIES
                and not (
                    policy in RULES
                    and self.inputs["citizen_response"]["region"] == "seoul"
                )
                and not (policy == "C0" and self.inputs.get("seoul_campaign"))
            )
        ):
            raise ValueError("입력과 보고서 날짜·시드·정책을 확인하세요.")
        if self.steps != STEPS or report["steps"] != STEPS or report["balance_error"]:
            raise ValueError("144회 완주·수량 보존을 확인하세요.")
        settlement = report["settlement"]
        reward = report["reward"]
        city = reward["seoul"]
        # 이월 재시도 포기는 현재 보상에는 있지만 당일 원요청 공통 분모 밖이다.
        retries = self._sample.retry[RENT][self.prior_retries]
        carried = int((retries == FAILED).sum())
        original_masks = self._original_masks(terminal=settlement is not None)
        summary = self._sample.summary(
            {
                **report,
                "reward": {"seoul": {"abandonments": city["abandonments"] - carried}},
            },
            original_masks=original_masks,
        )
        summary["carried_retry_abandonments"] = carried
        summary["carried_retry_successes"] = int((retries == SUCCESS).sum())
        summary["opening_only_movements"] = self.opening_only_movements
        summary["movement_requests"] = (
            summary["requests"] - self.repeated_movements + self.opening_only_movements
        )
        mileage = report["mileage"]
        if (
            (settlement is None) != (self.engine.settlement is None)
            or self.approved != mileage["approved_points"]
            or self.approved
            + (settlement["reward"]["approved_points"] if settlement else 0)
            != mileage["episode_approved_points"]
            or city["approved_points"] != mileage["episode_approved_points"]
        ):
            raise ValueError("하루 승인액과 마감 정산 승인액이 일치하지 않습니다.")
        pending = (
            settlement[
                "operating_end" if self.inputs.get("operating_day") else "midnight"
            ]["unsettled_trips"]
            if settlement
            else len(self.engine.mileage_state.pending)
        )
        meta = {
            "day": day,
            "seed": seed,
            "policy": policy,
            "region": self.inputs["citizen_response"]["region"],
            **report_totals(report),
            "pending_trips": pending,
            "full": summary,
            "return_limit": self.inputs["return_limit"],
        }
        meta["settled"] = settlement_status(meta) == "정산 완료" if settlement else None
        continuing = frozenset()
        if settlement is None:
            continuing = frozenset(self.engine.in_transit) | frozenset(
                walk.trip.trip_id for walk in self.engine.walk_opening.rentals
            )
        # 교집합을 만들기 전에 이월·재시도를 제외한 방향별 원 요청 수를 남긴다.
        source = self._sample.source
        originals = {center: {} for center in source.centers}
        for direction, kind in DIRECTIONS.items():
            counts = np.bincount(
                source.group[kind][original_masks[kind]], minlength=len(source.centers)
            )
            for center, count in zip(source.centers, counts, strict=True):
                originals[center][direction + "_original"] = int(count)
        return DaySample(
            meta,
            self._sample,
            self.peaks,
            self.inputs["trips_sha256"],
            continuing,
            self.walk_tail if settlement is None else {},
            originals,
        )


def _policies(policies):
    names = tuple(policies)
    if names not in (POLICIES, POLICIES[1:], MATRIX_POLICIES):
        raise ValueError("기본·추가 조건 또는 T 포함 6개 정책 조합을 확인하세요.")
    return names


def _common(samples, policies):
    """원 운행 ID를 맞추고, 당일에 모든 정책이 공유하는 방향만 권역·피크를 대조한다."""
    days = list(samples)
    by_name = {s.meta["policy"]: s for s in days}
    if len(days) != len(policies) or set(by_name) != set(policies):
        raise ValueError("하루 정책이 누락·중복되었습니다.")
    days = [by_name[p] for p in policies]
    if (
        len(
            {
                (
                    s.meta["region"],
                    s.meta["day"],
                    s.meta["seed"],
                    s.meta["return_limit"],
                    s.trips_hash,
                )
                for s in days
            }
        )
        != 1
    ):
        raise ValueError("지역·날짜·시드·원 운행·반납 상한이 다릅니다.")
    indexes = [s.sample.source.index for s in days]
    ids = [k for k in indexes[0] if all(k in index for index in indexes[1:])]
    positions = [
        np.fromiter((index[k] for k in ids), dtype=np.intp) for index in indexes
    ]
    source = days[0].sample.source
    if any(day.sample.source.centers != source.centers for day in days[1:]):
        raise ValueError("원 대여·반납 권역 목록이 다릅니다.")
    bands = {}
    for kind in DIRECTIONS.values():
        # 한 정책에서만 대여 보행이 자정을 넘으면 다른 정책의 대여는 전날(-1)이다.
        # 해당 대여만 제외하고 공통 반납은 살린다. 실제 권역 차이는 계속 거부한다.
        groups = np.stack(
            [
                d.sample.source.group[kind][p]
                for d, p in zip(days, positions, strict=True)
            ]
        )
        eligible = (groups >= 0).all(axis=0)
        peaks = np.stack(
            [d.peaks[kind][p] for d, p in zip(days, positions, strict=True)]
        )
        if np.any((groups != groups[0]) & eligible) or np.any(
            (peaks != peaks[0]) & eligible
        ):
            raise ValueError("원 대여·반납 권역 또는 피크 구간이 다릅니다.")
        if source.original is not None:
            original = source.original[kind][positions[0]]
            for item, pos in zip(days, positions, strict=True):
                if item.sample.source.original is None or not np.array_equal(
                    item.sample.source.original[kind][pos][eligible], original[eligible]
                ):
                    raise ValueError("원 요청의 행정구·시각이 다릅니다.")
        bands[kind] = np.where(eligible, groups[0], -1)
    return days, positions, bands


def common_day(samples: Iterable[DaySample], *, policies=POLICIES) -> list[dict]:
    """세 정책이 모두 관찰한 첫 시도만 비교한다. 정산 시간은 서비스 분모를 늘리지 않는다."""
    return _common_rows(samples, _policies(policies))


def common_matrix(groups, movement_carry=None, *, policies=MATRIX_POLICIES):
    """조건별로 분모가 달라지지 않도록 같은 날 모든 조합의 원 요청을 한 번만 교집합한다."""
    samples = []
    keys = {}
    for condition, group in groups.items():
        for name in policies:
            keys[f"{condition}:{name}"] = (condition, name)
        for sample in group:
            samples.append(
                replace(
                    sample,
                    meta={
                        **sample.meta,
                        "policy": f"{condition}:{sample.meta['policy']}",
                    },
                )
            )
    if movement_carry is None:
        movement_carry = {}
    for row in _common_rows(samples, tuple(keys), movement_carry):
        row["condition"], row["policy"] = keys[row["policy"]]
        yield row


def _common_movement(day, positions, complete, carry, hist=None):
    """공통 대여 결말이 있는 원 운행만 한 번 세고, 이월된 이동 시간까지 합산한다."""
    sample = day.sample
    key = day.meta["policy"]
    # 공통 분모 포함 여부와 누적 이동 초를 보관해 종료 시 분포에 한 번만 넣는다.
    previous = carry.pop(key, {})
    following = {}
    eligible = np.zeros(len(sample.seconds), dtype=bool)
    eligible[positions[complete]] = True
    total = float(sample.seconds[eligible].sum())
    finished = eligible.copy() if hist is not None else None
    for trip_id in sorted(previous.keys() | day.continuing | day.walk_tail.keys()):
        i = sample.source.index[trip_id]
        counted, pending = previous.get(trip_id, (False, 0.0))
        if finished is not None:
            finished[i] = False
        if counted:
            if eligible[i]:
                raise ValueError("이월 운행이 공통 대여 요청에 중복되었습니다.")
            total += float(sample.seconds[i])
        elif eligible[i]:
            total += pending
        elif sample.first[RENT][i] == PENDING and trip_id in day.continuing:
            following[trip_id] = (False, pending + float(sample.seconds[i]))
            continue
        else:
            continue
        total += day.walk_tail.get(trip_id, 0.0)
        if trip_id in day.continuing:
            following[trip_id] = (True, pending + float(sample.seconds[i]))
        elif hist is not None:
            key_seconds = str(
                pending + float(sample.seconds[i]) + day.walk_tail.get(trip_id, 0.0)
            )
            hist[key_seconds] = hist.get(key_seconds, 0) + 1
    if hist is not None:
        for seconds, n in zip(
            *np.unique(sample.seconds[finished], return_counts=True), strict=True
        ):
            hist[str(float(seconds))] = hist.get(str(float(seconds)), 0) + int(n)
    if following:
        carry[key] = following
    return total


def _common_rows(samples, policies, movement_carry=None):
    days, positions, bands = _common(samples, policies)
    source, first = days[0].sample.source, positions[0]
    common = {}
    failures = {}
    for name, kind in DIRECTIONS.items():
        values = np.stack(
            [s.sample.first[kind][pos] for s, pos in zip(days, positions, strict=True)]
        )
        common[name] = (bands[kind] >= 0) & (values >= SUCCESS).all(axis=0)
        failures[name] = values == FAILED

    # 대여 결말만 비교한다. 예정 반납일과 반납 권역은 반납 지표에만 적용한다.
    complete = bands[RENT] >= 0
    abandoned = []
    for d, pos in zip(days, positions, strict=True):
        sample = d.sample
        complete &= sample._resolved(RENT)[pos]
        abandoned.append(~sample._successful(RENT)[pos])
    rows = []
    for i, d in enumerate(days):

        def counts(masks, policy_index=i):
            result = {}
            for name, kind in DIRECTIONS.items():
                mask = common[name] & masks[kind]
                result[name + "_attempts"] = int(mask.sum())
                result[name + "_failures"] = int(
                    (mask & failures[name][policy_index]).sum()
                )
            eligible = complete & masks[RENT]
            result["requests"] = int(eligible.sum())
            result["abandonments"] = int((eligible & abandoned[policy_index]).sum())
            return result

        row = {
            **d.meta,
            **counts({RENT: True, RETURN: True}),
            "by_center": {
                name: counts({k: v == code for k, v in bands.items()})
                for code, name in enumerate(source.centers)
            },
            "peak": counts({k: v[first] for k, v in days[0].peaks.items()}),
        }
        if source.original is not None:
            basis = {kind: source.original[kind][first] for kind in DIRECTIONS.values()}
            row["by_district"] = {
                name: counts(
                    {kind: value[:, 0] == number for kind, value in basis.items()}
                )
                for number, name in enumerate(DISTRICTS)
            }
            row["peaks"] = {
                band: counts(
                    {
                        kind: (value[:, 1] >= h) & (value[:, 1] < h + 2)
                        for kind, value in basis.items()
                    }
                )
                for band, h in (("am", 7), ("pm", 17))
            }
            row["movement_histogram"] = {}
        if movement_carry is not None:
            for center, group in row["by_center"].items():
                group.update(d.original_counts[center])
            row["common_extra_seconds"] = _common_movement(
                d, positions[i], complete, movement_carry, row.get("movement_histogram")
            )
        row["excluded_requests"] = (
            d.meta["full"]["rental"]["original"] - row["requests"]
        )
        rows.append(row)
    return rows


def _service(rows):
    totals = {key: sum(r[key] for r in rows) for key in SERVICE}
    if "rental_original" in rows[0]:
        for direction in DIRECTIONS:
            key = direction + "_original"
            totals[key] = sum(r[key] for r in rows)
    return {
        **totals,
        "rental_rate": ratio(totals["rental_failures"], totals["rental_attempts"]),
        "return_rate": ratio(totals["return_failures"], totals["return_attempts"]),
        "abandonment_rate": ratio(totals["abandonments"], totals["requests"]),
    }


def _metrics(rows):
    centers = sorted(set().union(*(row["by_center"] for row in rows)))
    movement_requests = sum(r["full"]["movement_requests"] for r in rows)
    service = _service(rows)
    if "common_extra_seconds" in rows[0]:
        service["common_seconds_per_request"] = ratio(
            sum(r["common_extra_seconds"] for r in rows), service["requests"]
        )
    if "by_district" in rows[0]:
        for field in ("by_district", "peaks"):
            service[field] = {
                name: _service([r[field][name] for r in rows])
                for name in rows[0][field]
            }
    return {
        **service,
        **{key: sum(r[key] for r in rows) for key in COST},
        "potential_points": sum(r["potential_points"] for r in rows)
        if all("potential_points" in r for r in rows)
        else None,
        "first_exhausted_at": min(
            (r["exhausted_at"] for r in rows if r.get("exhausted_at")), default=None
        ),
        "excluded_requests": sum(r["excluded_requests"] for r in rows),
        "peak": _service([r["peak"] for r in rows]),
        "by_center": {
            c: _service([r["by_center"][c] for r in rows if c in r["by_center"]])
            for c in centers
        },
        "movement_requests": movement_requests,
        "seconds_per_request": ratio(
            sum(r["full"]["extra_seconds"] for r in rows), movement_requests
        ),
        "full": {
            name: {
                key: sum(r["full"][name][key] for r in rows)
                for key in (
                    "original",
                    "known",
                    "failures",
                    "unknown",
                    "pending",
                    "not_attempted",
                )
            }
            for name in DIRECTIONS
        },
    }


def _delta(base, model):
    return {
        k + "_pp": (model[k] - base[k]) * 100
        if model[k] is not None and base[k] is not None
        else None
        for k in ("rental_rate", "return_rate", "abandonment_rate")
    }


def check_service_counts(bucket):
    if (
        not isinstance(bucket, dict)
        or any(type(bucket.get(k)) is not int or bucket[k] < 0 for k in SERVICE)
        or any(
            bucket[n] > bucket[d]
            for d, n in zip(SERVICE[::2], SERVICE[1::2], strict=True)
        )
    ):
        raise ValueError("공통 분모 또는 실패 건수가 올바르지 않습니다.")


def _validate(rows, expected, policies, *, operating=False):
    if (
        not expected
        or len(set(expected)) != len(expected)
        or any(
            type(seed) is not int
            or seed < 0
            or date.fromisoformat(day).isoformat() != day
            for day, seed in expected
        )
    ):
        raise ValueError("기대 날짜와 시드 조합을 확인하세요.")
    by_key = {}
    totals = {}
    for row in rows:
        key = (row["day"], row["seed"], row["policy"])
        if key in by_key or type(row["seed"]) is not int:
            raise ValueError("정책·날짜·시드 중복 또는 잘못된 시드입니다.")
        by_key[key] = row
        buckets = [
            row,
            row["peak"],
            *(row["by_center"][name] for name in sorted(row["by_center"])),
        ]
        if operating:
            districts = row.get("by_district", {})
            peaks = row.get("peaks", {})
            if set(districts) != set(DISTRICTS) or set(peaks) != {"am", "pm"}:
                raise ValueError("대전 구별·피크별 표본이 누락되었습니다.")
            buckets.extend(districts[name] for name in DISTRICTS)
            buckets.extend((peaks["am"], peaks["pm"]))
        for bucket in buckets:
            check_service_counts(bucket)
        if any(type(row[k]) is not int or row[k] < 0 for k in COST):
            raise ValueError("비용 입력은 음이 아닌 정수여야 합니다.")
        coverage = (row["data_coverage"], row["full"]["application_rate"])
        if any(
            v is not None and (type(v) not in (float, int) or not 0 <= v <= 1)
            for v in coverage
        ):
            raise ValueError("정책 적용률과 데이터 확보율은 0~1 사이여야 합니다.")
        if (
            not isfinite(row["full"]["extra_seconds"])
            or row["full"]["extra_seconds"] < 0
        ):
            raise ValueError("우회 시간은 음이 아닌 유한한 수여야 합니다.")
        if operating and any(
            sum(b[k] for b in districts.values()) != row[k]
            or sum(b[k] for b in peaks.values()) != row["peak"][k]
            or row["peak"][k] > row[k]
            for k in SERVICE
        ):
            raise ValueError("대전 구별·피크별 표본 합계가 다릅니다.")
        if operating or policies == MATRIX_POLICIES:
            for direction in DIRECTIONS:
                originals = [
                    center.get(direction + "_original")
                    for center in row["by_center"].values()
                ]
                if any(type(n) is not int or n < 0 for n in originals) or (
                    sum(originals) != row["full"][direction]["original"]
                ):
                    raise ValueError("권역별 원 요청 수와 전체 요청 수가 다릅니다.")
            seconds = row.get("common_extra_seconds")
            if (
                type(seconds) not in (float, int)
                or not isfinite(seconds)
                or seconds < 0
            ):
                raise ValueError("공통 요청의 추가 이동 시간을 확인하세요.")
        daily = row["full"].get("requests")
        opening = row["full"].get("opening_only_movements")
        movements = row["full"].get("movement_requests")
        if any(
            type(n) is not int or n < 0 for n in (daily, opening, movements)
        ) or not (opening <= movements <= daily + opening):
            raise ValueError("추가 이동시간 계산에 사용한 원 운행 수를 확인하세요.")
        denominators = [
            (r["rental_attempts"], r["return_attempts"], r["requests"]) for r in buckets
        ]
        signature = (denominators, set(row["by_center"]), row.get("input_hash"))
        if totals.setdefault(key[:2], signature) != signature:
            raise ValueError("같은 날짜 정책별 공통 분모 또는 입력 해시가 다릅니다.")
    if set(by_key) != {(day, seed, p) for day, seed in expected for p in policies}:
        raise ValueError("정책·날짜·시드가 누락되거나 다른 조건이 섞였습니다.")
    if (
        len({r["region"] for r in rows}) != 1
        or len({r["return_limit"] for r in rows}) != 1
        or len({r.get("condition") for r in rows}) != 1
    ):
        raise ValueError("지역·반납 상한·민감도 조건을 섞어 판정할 수 없습니다.")
    return by_key


def _within_movement_limit(rows, metrics, limit):
    # 표시용 평균을 빼면 정확히 10초인 차이가 10.000000000000002초가 될 수 있다.
    averages = {}
    for policy in ("C", "E0-A"):
        count = metrics[policy]["movement_requests"]
        if not count:
            return False
        total = sum(
            Fraction(str(row["full"]["extra_seconds"]))
            for row in rows
            if row["policy"] == policy
        )
        averages[policy] = total / count
    return averages["E0-A"] - averages["C"] <= Fraction(str(limit))


def _judge(rows, metrics, criteria, safety, expected, center_changes):
    hold = {"verdict": "보류", "A": False, "B": False}
    if not isinstance(criteria, Criteria):
        return hold | {"reason": "사전 등록 기준 없음"}
    base, model = metrics["C"], metrics["E0-A"]
    if not all(base[k] >= criteria.min_count for k in SERVICE[::2]):
        return hold | {"reason": "공통 표본 부족"}
    # 합계의 정수 비율을 직접 비교해 0.1%p 등 경계의 반올림 오차를 없앤다.
    tolerance = Fraction(str(criteria.tolerance_pp)) / 100

    def within(metric, denominator):
        return model[metric] - base[metric] <= base[denominator] * tolerance

    costs = ("approved_points", "distance_m")
    protected = (
        within("return_failures", "return_attempts")
        and model["abandonments"] <= base["abandonments"]
    )
    service = (
        protected
        and base["rental_failures"] > 0
        and model["rental_failures"]
        <= base["rental_failures"] * (1 - Fraction(str(criteria.rental_reduction)))
        and all(
            model[k] <= base[k] * (1 + Fraction(str(criteria.cost_growth)))
            for k in costs
        )
    )
    efficiency = (
        protected
        and within("rental_failures", "rental_attempts")
        and all(model[k] <= base[k] for k in costs)
        and any(
            base[k] > 0
            and model[k] <= base[k] * (1 - Fraction(str(criteria.cost_reduction)))
            for k in costs
        )
    )
    hold.update(candidate_service=service, candidate_efficiency=efficiency)
    region = rows[0]["region"]
    registered = {str(d) for d in comparison_dates(region, rows[0].get("split"))}
    if (
        len(expected) != 14
        or {d for d, _ in expected} != registered
        or len({s for _, s in expected}) != 1
    ):
        return hold | {"reason": "지역별 지정 검증 14일과 단일 시드 필요"}
    if not weekly_boundaries_match(rows, expected):
        return hold | {"reason": BOUNDARY_MISMATCH}
    if any(
        row["terminal"]
        and (settlement_status(row) != "정산 완료" or row["settled"] is not True)
        for row in rows
    ):
        return hold | {"reason": "주간 마감 후 운행 또는 금액 미정산"}
    if "B" not in metrics:
        return hold | {"reason": "추가 조건 C·E0-A는 진단 전용"}
    if not isinstance(safety, Mapping) or any(
        safety.get(k) is not True for k in SAFETY_CHECKS
    ):
        return hold | {"reason": "공통 안전 조건 미확인 또는 위반"}
    worst = max(
        (
            delta[k]
            for delta in center_changes.values()
            for k in ("rental_rate_pp", "return_rate_pp")
            if delta[k] is not None
        ),
        default=None,
    )
    if (
        worst is None
        or "unknown" in center_changes
        or any(
            r["operations_measured"] is not True
            or (r["data_coverage"] or 0) < criteria.min_data_coverage
            or (
                r["policy"] != "B"
                and (r["full"]["application_rate"] or 0) < criteria.min_application_rate
            )
            for r in rows
        )
        or any(
            m[name + "_attempts"] < criteria.min_coverage * m["full"][name]["original"]
            or m["requests"] < criteria.min_coverage * m["full"]["rental"]["original"]
            for m in metrics.values()
            for name in DIRECTIONS
        )
    ):
        return hold | {"reason": "정산·공통 표본·권역·적용률 근거 부족"}
    if (
        worst > criteria.max_center_pp + 1e-10
        or any(
            r["approved_points"] > criteria.max_points_per_day
            or not criteria.allows_distance(r["distance_m"])
            for r in rows
            if r["policy"] != "B"
        )
        or not _within_movement_limit(rows, metrics, criteria.max_extra_seconds)
    ):
        return hold | {"reason": "권역·운영량·추가 이동 허용선 초과"}
    if not protected:
        return {
            "verdict": "미통과",
            "reason": "최초 반납 실패 또는 최종 포기 악화",
            "A": False,
            "B": False,
        }
    if service or efficiency:
        return {
            "verdict": "통과",
            "reason": "서비스 개선" if service else "운영 효율",
            "A": service,
            "B": efficiency,
        }
    if not base["rental_failures"] or not any(base[k] for k in costs):
        return hold | {"reason": "기준값이 0인 상대 개선 경로는 미산출"}
    return {
        "verdict": "미통과",
        "reason": "두 경로 모두 기준 미달",
        "A": False,
        "B": False,
    }


def aggregate_days(
    rows: Iterable[dict],
    *,
    expected: Iterable[tuple[str, int]],
    policies=POLICIES,
    criteria: Criteria | None = None,
    safety: Mapping[str, bool] | None = None,
) -> dict:
    """C 대비 E0-A. 서비스 판정과 비용 민감도는 독립적이다. 확인되지 않은 조건은 보류한다."""
    policies = _policies(policies)
    rows, expected = list(rows), list(expected)
    index = _validate(rows, expected, policies)
    if any(row.get("split") != rows[0].get("split") for row in rows):
        raise ValueError("비교할 정책의 날짜표가 다릅니다.")
    if rows and rows[0].get("split") is not None:
        registered = comparison_dates(rows[0]["region"], rows[0]["split"])
        if {d for d, _ in expected} != {str(d) for d in registered}:
            raise ValueError("등록된 검증 주간과 실제 평가일이 다릅니다.")
    metrics = {
        name: _metrics([index[day, seed, name] for day, seed in expected])
        for name in policies
    }
    base, model = metrics["C"], metrics["E0-A"]
    centers = {
        c: _delta(s, model["by_center"][c]) for c, s in base["by_center"].items()
    }
    return {
        "metrics": metrics,
        "judgment": _judge(rows, metrics, criteria, safety, expected, centers),
        "change": _delta(base, model),
        "peak_change": _delta(base["peak"], model["peak"]),
        "center_changes": centers,
        "daily_changes": [
            {
                "day": day,
                "seed": seed,
                **_delta(
                    _service([index[day, seed, "C"]]),
                    _service([index[day, seed, "E0-A"]]),
                ),
            }
            for day, seed in expected
        ],
    }
