"""대전 독립형의 01시 경계. 달력일 원장과 수불 조정은 별도 사건이다."""

from dataclasses import dataclass, replace
from datetime import datetime, time, timedelta

from ..contracts import InventoryRange
from .network import ReturnLimit


@dataclass(frozen=True, slots=True)
class MidnightPlan:
    """첫 마감까지 받은 단일 성공 회차. 입력 판본은 호출자가 독립적으로 대조한다."""

    plan_id: str
    input_id: str
    conflict: str
    valid_from: datetime
    valid_until: datetime
    received_at: datetime
    rows: tuple[tuple[str, str | None, int, InventoryRange], ...]

    def restore(self, initial, input_id, conflict, planner):
        midnight = initial.at - timedelta(hours=1)
        if (
            not self.plan_id
            or not self.input_id
            or self.input_id != input_id
            or conflict != self.conflict
            or self.valid_from != midnight
            or self.valid_until != midnight + timedelta(hours=2)
            or self.received_at.tzinfo is None
            or not midnight <= self.received_at <= initial.at - timedelta(minutes=2)
            or not self.rows
        ):
            return False
        ranges = {}
        for key, center, k, value in self.rows:
            station = initial.by_station.get(key)
            if (
                not station
                or key in ranges
                or station.center_id != center
                or type(k) is not int
                or station.capacity != k
                or not isinstance(value, InventoryRange)
                or value.maximum > k
            ):
                return False
            ranges[key] = value
        planner.restore_midnight(midnight, ranges)
        return True


@dataclass(frozen=True, slots=True)
class TashuDay:
    block: str
    policy: str
    mode: str = "independent"
    dj: int = 5
    conflict: str = "I00"
    terminal: bool = True
    preparing: bool = False

    def __post_init__(self):
        if (
            not self.block
            or not self.policy
            or self.mode not in ("independent", "basic", "full")
            or type(self.dj) is not int
            or self.dj not in (3, 5, 7)
            or self.conflict not in ("I00", "I02")
            or type(self.terminal) is not bool
            or type(self.preparing) is not bool
            or (self.mode == "independent" and not self.terminal)
        ):
            raise ValueError("대전 블록·정책·이월·DJ·재고 판본을 확인하세요.")

    def end(self, initial, region, lead, limit, minutes):
        if (
            region != "daejeon"
            or lead != 2
            or limit != ReturnLimit.UNLIMITED
            or initial.at.time() != time(0 if self.preparing else 1)
            or minutes != 120
            or not initial.stations
            or any(s.inventory is None or not s.capacity for s in initial.stations)
        ):
            raise ValueError("대전 운영일의 최초 상태·시각·반납·정산 설정이 다릅니다.")
        return initial.at + timedelta(hours=1 if self.preparing else 24)

    def adjust(self, snapshot, *, first):
        """주 첫날과 기본 이월은 정상 재고만 바꾼다. 파손·운행·차량은 보존한다."""
        if snapshot.at.time() != time(1) or (not first and self.mode == "independent"):
            raise ValueError("대전 01시 이월 조건이 다릅니다.")
        rows = []
        changes = {}
        for s in snapshot.stations:
            if s.inventory is None:
                raise ValueError("DJ 조정 전 재고가 없습니다.")
            target = self.dj if first or self.mode == "basic" else s.inventory
            changes[s.station_no] = target - s.inventory
            rows.append(replace(s, inventory=target))
        added = sum(max(delta, 0) for delta in changes.values())
        removed = sum(max(-delta, 0) for delta in changes.values())
        return replace(snapshot, stations=tuple(rows)), {
            "stations": changes,
            "before": {s.station_no: s.inventory for s in snapshot.stations},
            "after": {s.station_no: s.inventory for s in rows},
            "added": added,
            "removed": removed,
            "net": added - removed,
            "gross": added + removed,
        }


def capacity_basis(signature):
    """구판은 단일 구성 해시, 월별 입력은 선정표 전체 해시로 판본을 비교한다."""
    import re

    actual = signature["operating_basis_sha256"]
    if "capacity_evidence" not in signature:
        return actual
    item = signature["capacity_evidence"]
    if (
        not isinstance(item, dict)
        or set(item) != {"month", "plan", "stations", "snapshot"}
        or item["month"] != signature["operating_day"]["start"][:7]
        or item["stations"] != actual
        or any(
            not isinstance(item[k], str) or not re.fullmatch("[a-f0-9]{64}", item[k])
            for k in ("plan", "stations", "snapshot")
        )
    ):
        raise ValueError("대전 편성·충돌 조건·K의 월별 기준판이 다릅니다.")
    return item["plan"]


def capacity_months(*groups):
    """같은 운영 월에는 학습·검산·비교에서 같은 기준판만 허용한다."""
    months = {}
    for days in groups:
        for day, row in days.items():
            if "capacity_evidence" in row:
                capacity_basis(row)
                item = row["capacity_evidence"]
                key = str(day)[:7]
                if item["month"] != key or months.setdefault(key, item) != item:
                    raise ValueError("대전 같은 월의 기준판 또는 K가 다릅니다.")
    return months


def training_basis(days):
    """모든 학습일과 검산일에 한 가지 편성·충돌 처리·K 선정표를 적용한다."""
    try:
        capacity_months(days)
        basis = {
            (
                r["routes"]["schedule"]["roster"],
                r["operating_day"]["conflict"],
                capacity_basis(r),
                "capacity_evidence" in r,
            )
            for r in days.values()
        }
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError("대전 운영일의 편성·충돌 조건·K 근거가 없습니다.") from exc
    if len(basis) != 1:
        raise ValueError("학습 편성·충돌 조건·K가 혼합됐습니다.")
    roster, conflict, digest, _ = basis.pop()
    if (
        roster not in ("TRK-01", "TRK-02")
        or conflict not in ("I00", "I02")
        or not digest
    ):
        raise ValueError("선정한 대전 편성·충돌 조건·K를 확인하세요.")
    return roster, conflict, digest


def operating_basis(stations):
    """학습과 로컬 API 대조에서 같은 지점·센터·K·운영 여부를 확인한다."""
    from hashlib import sha256

    digest = sha256()
    for row in sorted(
        (s.station_no, s.center_id, s.capacity, s.operating) for s in stations
    ):
        digest.update(repr(row).encode("utf8") + b"\n")
    return digest.hexdigest()


def rental_allowed(at: datetime) -> bool:
    """대여 요청·제안의 달력이다. 반납과 운영일의 판단 횟수는 줄이지 않는다."""
    if at.utcoffset() != timedelta(hours=9):
        raise ValueError("타슈 영업 달력은 KST 기준입니다.")
    return not (at.month in (12, 1, 2) and at.hour < 5)


def available_offers(at, actions):
    from ..contracts import Mileage

    if rental_allowed(at):
        return actions
    return {
        k: replace(a, mileage=Mileage.NONE) if a.mileage.rental_points else a
        for k, a in actions.items()
    }
