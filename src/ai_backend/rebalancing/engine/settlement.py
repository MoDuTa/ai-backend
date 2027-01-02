"""독립 실행의 자정 원본과 마감 결과. 개인 원장과 사건 ID는 집계 보고서에서 제외한다."""

from collections import Counter
from dataclasses import asdict, dataclass

from ..contracts import NetworkSnapshot, TruckTask
from .balance import BikeBalance
from .citizens import CitizenChoice
from .events import EventKind, EventResult, Outcome, Trip, TruckCompletion
from .mileage import MileageState, Payment
from .rewards import REWARD_WEIGHTS, StepReward, WalkOpening

# P46 실측 전 임시 비교 조건. 두 지역·모든 정책에 동일하게 적용한다.
DEFAULT_SETTLEMENT_MINUTES = 120


@dataclass(frozen=True, slots=True)
class ClosingState:
    snapshot: NetworkSnapshot
    balance: BikeBalance
    ledger: MileageState
    riding: tuple[Trip, ...]
    held: tuple[Trip, ...]
    moves: tuple[CitizenChoice, ...]
    trucks: dict[str, dict]
    scheduled: tuple[TruckCompletion, ...]
    walk_opening: WalkOpening

    def summary(self) -> dict:
        claims = self.ledger.pending.values()
        return {
            "at": self.snapshot.at.isoformat(),
            "balance": {**asdict(self.balance), "total": self.balance.total},
            "pending_rentals": sum(m.kind is EventKind.RENTAL for m in self.moves),
            "pending_returns": sum(m.kind is EventKind.RETURN for m in self.moves),
            "unsettled_trips": len(self.ledger.pending),
            # 약속된 명목 금액이다. 개인 한도·예산 심사 전에는 비용으로 더하지 않는다.
            "unsettled_points": sum(
                c.rental.points + (c.returned.points if c.returned else 0)
                for c in claims
            ),
            "pending_units": sum(
                n for t in self.trucks.values() for _, _, n in t["visits"]
            )
            + sum(
                e.task.pickup + e.task.delivery + e.task.damaged for e in self.scheduled
            ),
            "returning": sum(t["returning"] for t in self.trucks.values()),
            "remaining_m_to_depot": sum(
                t["remaining_m_to_depot"] for t in self.trucks.values()
            ),
            "remaining_service_seconds": sum(
                t["service_left_seconds"] or 0 for t in self.trucks.values()
            ),
        }


@dataclass(frozen=True, slots=True)
class DaySettlement:
    midnight: ClosingState
    final: ClosingState
    reward: StepReward
    events: tuple[EventResult, ...]
    payments: tuple[Payment, ...]
    completed_tasks: tuple[TruckTask, ...]

    def summary(self, weights=REWARD_WEIGHTS) -> dict:
        """정산 구간의 추가분만 제공한다. 정책·일일 서비스 분모는 늘리지 않는다."""
        terms = self.reward.seoul
        return {
            "minutes": int(
                (self.final.snapshot.at - self.midnight.snapshot.at).total_seconds()
                // 60
            ),
            (
                "operating_end" if self.midnight.snapshot.at.hour == 1 else "midnight"
            ): self.midnight.summary(),
            "final": self.final.summary(),
            "deferred_units": sum(
                n for t in self.midnight.trucks.values() for _, _, n in t["visits"][1:]
            ),
            "returns": dict(
                Counter(
                    e.outcome.value for e in self.events if e.kind is EventKind.RETURN
                )
            ),
            "completed_pickup": sum(t.pickup for t in self.completed_tasks),
            "completed_delivery": sum(t.delivery for t in self.completed_tasks),
            "completed_damaged": sum(t.damaged for t in self.completed_tasks),
            "reward": {**asdict(terms), "score": terms.score(weights=weights)},
            "by_center": [
                {"center_id": key, **asdict(row)}
                for key, row in self.reward.by_center.items()
            ],
        }


def check_seoul_settlement(settlement: DaySettlement, *, campaign=False):
    """다음 날 신규 요청과 같은 운행·방향의 중복 승인을 차단한다."""
    opened = settlement.midnight
    eligible = {t.trip_id for t in opened.riding}
    returned = set()
    for event in settlement.events:
        if event.kind is EventKind.TRUCK:
            continue
        if (
            event.kind is not EventKind.RETURN
            or event.event_id not in eligible
            or event.event_id in returned
        ):
            raise ValueError("정산 중 신규 요청 또는 중복 반납")
        if event.outcome is Outcome.APPLIED:
            returned.add(event.event_id)
    seen = set()
    for p in settlement.payments:
        key = p.trip_id, p.kind
        # C0에서 자정 직전에 반납한 운행은 5분 재대여 심사만 남을 수 있다.
        claim = opened.ledger.pending.get(p.trip_id) if campaign else None
        deferred = (
            claim is not None
            and claim.returned is not None
            and p.returned_at == claim.returned.at
            and p.rider_id == claim.rider
            and key not in opened.ledger.paid
        )
        if key in seen or (p.trip_id not in returned and not deferred):
            raise ValueError("정산 중 중복 지급 또는 미등록 거래")
        seen.add(key)
