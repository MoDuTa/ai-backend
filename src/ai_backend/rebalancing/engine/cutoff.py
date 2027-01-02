"""정책용 시계. 실제 환경의 10분 경계와 2분 먼저 닫는 사건 창을 분리한다."""

from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime, timedelta

from ..contracts import CenterState, NetworkSnapshot, StationState, Usage
from .events import EventKind

LEAD = timedelta(minutes=2)
WINDOW = timedelta(minutes=10)
HISTORICAL_OPENING = "historical-defer-midnight-v1"


@dataclass(frozen=True, slots=True)
class PriorTrade:
    """전날 성공한 거래 한쪽만 전달한다. 대여 시점에는 미래 반납을 알 수 없다."""

    station_no: str
    kind: EventKind
    at: datetime
    received_at: datetime


@dataclass(frozen=True, slots=True)
class Opening:
    """첫 관측용 원자료. 자정 환경의 재고와 10분 집계에서 역산하지 않는다."""

    trades: tuple[PriorTrade, ...] = ()
    # 해당 기간 수집이 확인된 지점만 사건 없음 = 0건으로 해석한다.
    covered: frozenset[str] = frozenset()
    observed_at: datetime | None = None
    received_at: datetime | None = None
    stations: tuple[StationState, ...] = ()
    centers: tuple[CenterState, ...] = ()
    assumed_receipt: bool = False
    # 과거 운행 파일을 확인한 독립 실험만 사용한다. 실측 시각을 만들지 않는다.
    replay_cutoff: datetime | None = None
    # 직전 6칸과 마감 후 꼬리(6)의 양방향 수집이 확인된 경우만 지정한다.
    observed_slots: frozenset[tuple[str, int]] | None = None

    def __post_init__(self):
        if self.replay_cutoff is None:
            return
        if (
            self.assumed_receipt is not True
            or self.observed_at is not None
            or self.received_at is not None
            or self.stations
            or self.centers
            or self.covered
            or self.observed_slots is not None
            or not self.trades
            or any(
                t.at != t.received_at
                or not self.replay_cutoff - 6 * WINDOW
                <= t.at
                < self.replay_cutoff + LEAD
                for t in self.trades
            )
        ):
            raise ValueError(
                "과거 실험은 전날 거래만 사용하고 첫 재고와 수신 시각을 비워야 합니다."
            )

    def evidence(self) -> dict:
        """첫 관측의 수신 근거만 남긴다. 재고 0대도 관측한 지점이다."""
        return {
            **(
                {
                    "mode": HISTORICAL_OPENING,
                    "replay_cutoff": self.replay_cutoff.isoformat(),
                    "prior_trade_count": len(self.trades),
                }
                if self.replay_cutoff is not None
                else {}
            ),
            "assumed_receipt": self.assumed_receipt,
            "first_stock_count": sum(s.inventory is not None for s in self.stations),
            "observed_at": self.observed_at.isoformat() if self.observed_at else None,
            "received_at": self.received_at.isoformat() if self.received_at else None,
        }


def opening_issues(evidence: dict, cutoff: datetime, *, historical=False) -> list[str]:
    """실행 전 검사와 저장된 판정표에 같은 첫 관측 조건을 적용한다."""
    if historical:
        count = evidence.get("prior_trade_count")
        if (
            evidence.get("mode") != HISTORICAL_OPENING
            or evidence.get("replay_cutoff") != cutoff.isoformat()
            or evidence.get("assumed_receipt") is not True
            or type(evidence.get("first_stock_count")) is not int
            or evidence["first_stock_count"] != 0
            or evidence.get("observed_at", False) is not None
            or evidence.get("received_at", False) is not None
            or type(count) is not int
            or count <= 0
        ):
            return ["과거 실험의 전날 거래 또는 자정 보류 근거 미확인"]
        return []
    issues = []
    if evidence.get("assumed_receipt") is not False:
        issues.append("전날 거래 수신 시각 미확인")
    count = evidence.get("first_stock_count")
    if type(count) is not int or count <= 0:
        issues.append("전날 23:58 재고 미확인")
    for field in ("observed_at", "received_at"):
        try:
            timestamp = datetime.fromisoformat(evidence.get(field))
        except (TypeError, ValueError):
            timestamp = None
        if timestamp != cutoff:
            issues.append("전날 23:58 관측·수신 시각 미확인")
            break
    return issues


class CutoffWindow:
    """[이전 마감, T) 꼬리와 [T, 다음 마감) 성공 실적을 합쳐 한 칸씩 전진한다."""

    def __init__(self, initial: NetworkSnapshot, opening: Opening):
        boundary = initial.at - LEAD
        if opening.replay_cutoff is not None and opening.replay_cutoff != boundary:
            raise ValueError("과거 실험의 전날 거래 마감일이 다릅니다.")
        if (opening.stations or opening.centers) and (
            opening.observed_at != boundary or opening.received_at != boundary
        ):
            raise ValueError("첫 관측 시각과 수신 시각은 첫 마감과 일치해야 합니다.")
        stations = {s.station_no: s for s in opening.stations}
        centers = {c.center_id: c for c in opening.centers}
        if (
            len(stations) != len(opening.stations)
            or len(centers) != len(opening.centers)
            or stations.keys() - initial.by_station.keys()
            or centers.keys() - {c.center_id for c in initial.centers}
        ):
            raise ValueError("첫 관측에 중복되거나 미등록인 대여소·센터가 있습니다.")

        # 0~5는 마감 직전 60분, 6은 그 뒤 2분이다. 마지막 칸은 다음 결정에서만 쓴다.
        if opening.observed_slots is not None and any(
            key not in initial.by_station or type(i) is not int or not 0 <= i <= 6
            for key, i in opening.observed_slots
        ):
            raise ValueError("첫 관측의 지점 또는 수집 구간이 잘못되었습니다.")
        start = boundary - 6 * WINDOW
        counts = Counter()
        self._late = []
        for trade in opening.trades:
            if trade.kind not in (EventKind.RENTAL, EventKind.RETURN):
                raise ValueError("시민 대여·반납만 이전 실적에 사용할 수 있습니다.")
            if trade.received_at < trade.at:
                raise ValueError("거래 발생 전에 수신할 수 없습니다.")
            if not start <= trade.at < initial.at:
                continue
            index = (trade.at - start) // WINDOW
            if (
                opening.observed_slots is not None
                and (trade.station_no, index) not in opening.observed_slots
            ):
                continue
            # 발생 시각과 수신 시각 모두 마감 미만이어야 이번 관측에 포함한다.
            if trade.received_at < (boundary if index < 6 else boundary + WINDOW):
                counts[trade.station_no, index, trade.kind] += 1
            else:
                self._late.append(trade)

        def usage(key, index):
            rentals = counts[key, index, EventKind.RENTAL]
            returns = counts[key, index, EventKind.RETURN]
            if opening.observed_slots is not None:
                return (
                    Usage(rentals, returns)
                    if (key, index) in opening.observed_slots
                    else Usage()
                )
            if rentals or returns or key in opening.covered:
                return Usage(rentals, returns)
            return Usage()

        def first(s):
            key = s.station_no
            # 정적 기준판만 재사용한다. 자정 재고, 차량 잔량과 최근 합계는 복사하지 않는다.
            row = stations.get(key)
            if row is None:
                row = StationState(key, s.center_id, s.capacity, None, s.operating)
            elif row.center_id != s.center_id:
                raise ValueError("첫 관측의 담당 센터가 다릅니다.")
            return replace(
                row,
                neighbor_ids=s.neighbor_ids,
                usage_history=tuple(usage(key, i) for i in range(6)),
            )

        self.snapshot = NetworkSnapshot(
            initial.at,
            tuple(first(s) for s in initial.stations),
            tuple(
                centers.get(c.center_id, CenterState(c.center_id))
                for c in initial.centers
            ),
            lead_minutes=2,
        )
        self._first_stop = initial.at + WINDOW
        self._mixed_start = boundary
        self._simulated = {}
        self.tail = {key: usage(key, 6) for key in initial.by_station}

    def capture(self, interval, stop):
        """큐가 stop−2분을 넘기 전에 재고·센터·실적을 함께 고정한다."""
        self.snapshot = interval.finish(stop, previous=self.snapshot, prefix=self.tail)
        if self._late:
            if stop == self._first_stop:
                # 전날 꼬리가 미확인이면 합계도 미확인이다. 지연 수신 후 복원할
                # 자정~00:08의 모의 성공 건수만 관측과 별도로 남겨 둔다.
                for trade in self._late:
                    key = trade.station_no
                    if trade.at >= self._mixed_start and key in self.tail:
                        row = self.snapshot.by_station[key]
                        if row.operating and row.inventory is not None:
                            self._simulated[key] = Usage(
                                interval.rentals[key], interval.returns[key]
                            )
            self._apply_received(stop - LEAD)
        self._rentals = interval.rentals.copy()
        self._returns = interval.returns.copy()

    def _apply_received(self, cutoff):
        # 늦게 들어온 거래는 수신 후에도 원래 발생한 칸에만 넣는다. 이전 관측은 불변이다.
        start = cutoff - 6 * WINDOW
        waiting = []
        updates = {}
        for trade in self._late:
            if trade.at < start or trade.station_no not in self.snapshot.by_station:
                continue
            if trade.received_at >= cutoff:
                waiting.append(trade)
                continue
            row = self.snapshot.by_station[trade.station_no]
            history = updates.setdefault(trade.station_no, list(row.usage_history))
            index = (trade.at - start) // WINDOW
            previous = history[index]
            if previous == Usage():
                if trade.at >= self._mixed_start:
                    if trade.station_no not in self._simulated:
                        continue
                    previous = self._simulated[trade.station_no]
                else:
                    previous = Usage(0, 0)
            history[index] = Usage(
                previous.rentals + int(trade.kind == EventKind.RENTAL),
                previous.returns + int(trade.kind == EventKind.RETURN),
            )
        self._late = waiting
        if updates:
            self.snapshot = replace(
                self.snapshot,
                stations=tuple(
                    replace(s, usage_history=tuple(updates[s.station_no]))
                    if s.station_no in updates
                    else s
                    for s in self.snapshot.stations
                ),
            )

    def close(self, interval):
        self.tail = {
            s.station_no: Usage(
                interval.rentals[s.station_no] - self._rentals[s.station_no],
                interval.returns[s.station_no] - self._returns[s.station_no],
            )
            if s.operating and s.inventory is not None
            else Usage()
            for s in self.snapshot.stations
        }
