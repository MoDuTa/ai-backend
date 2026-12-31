"""서울 시민참여 재배치 C0. 사전 지정 지점과 독립일·주간 적립 심사."""

import json
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, fields
from datetime import date, datetime, time, timedelta, timezone
from hashlib import sha256

from ..contracts import Mileage, PolicyInput, StationAction
from .events import EventKind, Outcome
from .mileage import MileageLedger, MileageLimits, MileageState

KST = timezone(timedelta(hours=9))
SEOUL_LIMITS = MileageLimits(per_event=100, per_trip=200, daily=400, monthly=5000)
YEAR_LIMIT = 30_000
WAIT = timedelta(minutes=5)


def campaign_period(day: date) -> tuple[date, date] | None:
    """공개된 사업 월과 3개월 재선정 주기로 가정한 구간. 양 끝 포함."""
    if day.year not in (2025, 2026):
        raise ValueError("서울 C0 운영 기간은 2025·2026년만 지원합니다.")
    first = date(day.year, 5, 4 if day.year == 2026 else 1)
    if not first <= day <= date(day.year, 11, 30):
        return None
    if day.month < 8:
        return first, date(day.year, 7, 31)
    if day.month < 11:
        return date(day.year, 8, 1), date(day.year, 10, 31)
    return date(day.year, 11, 1), date(day.year, 11, 30)


@dataclass(frozen=True)
class SeoulCampaign:
    day: date
    holiday: bool
    excess: frozenset[str]
    shortage: frozenset[str]
    source: str
    pass_minutes: int | None = None

    def __post_init__(self):
        campaign_period(self.day)
        if self.excess & self.shortage:
            raise ValueError("서울 C0 과다·부족 명단이 중복됩니다.")
        if self.pass_minutes not in (None, 60, 120, 180):
            raise ValueError("이용권 기본시간을 확인하세요.")

    def active(self, at: datetime) -> bool:
        return (
            at.date() == self.day
            and campaign_period(self.day) is not None
            and not self.holiday
            and self.day.weekday() < 5
            and at.hour in (7, 8, 17, 18)
        )

    def decide(self, observation: PolicyInput) -> dict[str, StationAction]:
        if observation.region != "seoul" or observation.snapshot.at.date() != self.day:
            raise ValueError("서울 C0의 적용 지역·날짜가 일치하지 않습니다.")
        active = self.active(observation.snapshot.at)
        actions = {}
        for s in observation.snapshot.stations:
            if not s.operating or s.inventory is None or not s.capacity:
                continue
            amount = Mileage.NONE
            if active and s.station_no in self.excess:
                amount = Mileage.RENTAL_100
            elif active and s.station_no in self.shortage:
                amount = Mileage.RETURN_100
            actions[s.station_no] = StationAction(amount)
        return actions

    def signature(self) -> dict:
        targets = json.dumps([sorted(self.excess), sorted(self.shortage)]).encode()
        return {
            "policy": "C0-seoul-v1",
            "day": str(self.day),
            "holiday": self.holiday,
            "source": self.source,
            "excess": len(self.excess),
            "shortage": len(self.shortage),
            "targets_sha256": sha256(targets).hexdigest(),
            "pass_minutes": self.pass_minutes,
            "annual_limit": YEAR_LIMIT,
            "credit_at": str(
                datetime.combine(self.day + timedelta(days=1), time(1), tzinfo=KST)
            ),
        }


@dataclass(frozen=True, slots=True)
class CampaignState(MileageState):
    """정책 비교 중 같은 주의 다음 날에만 전달한다. 심사 ID는 메모리에만 둔다."""

    waiting: tuple[tuple[datetime, str, bool, bool], ...] = ()
    earlier: tuple[tuple[str, int], ...] = ()

    def to_dict(self):
        data = MileageState.to_dict(self)
        data["campaign_waiting"] = [
            (at.isoformat(), key, eligible, blocked)
            for at, key, eligible, blocked in self.waiting
        ]
        data["campaign_prior"] = self.earlier
        return data


class SeoulLedger(MileageLedger):
    """성공한 다음 대여를 관측할 때까지 유상 운행 심사를 최대 5분 보류한다."""

    def __init__(self, *args, campaign: SeoulCampaign, prior_months=None, **kwargs):
        kwargs.setdefault("limits", SEOUL_LIMITS)
        super().__init__(*args, **kwargs)
        if (
            self.region != "seoul"
            or self.limits != SEOUL_LIMITS
            or self.at.date() != campaign.day
        ):
            raise ValueError("서울 C0 원장의 지역·날짜·한도를 확인하세요.")
        self.campaign = campaign
        opening = kwargs.get("opening")
        if isinstance(opening, CampaignState):
            prior_months = dict(opening.earlier)
        self._earlier = tuple(sorted((prior_months or {}).items()))
        self._annual = Counter(prior_months or {})
        if any(type(v) is not int or v < 0 for v in self._annual.values()):
            raise ValueError("연간 누적액을 확인하세요.")
        self._annual.update(self._monthly)
        if any(v > YEAR_LIMIT for v in self._annual.values()):
            raise ValueError("서울 C0 연간 한도를 초과한 초기 적립액입니다.")
        self._waiting = deque()
        self._recent = defaultdict(set)
        self._rerented = set()
        if isinstance(opening, CampaignState):
            for deadline, key, recent, blocked in opening.waiting:
                claim = self._pending[key]
                if (
                    not claim.returned
                    or claim.returned.at + WAIT != deadline
                    or deadline < self.at
                ):
                    raise ValueError("C0 이월 심사 기한 불일치")
                self._waiting.append((deadline, key))
                if recent:
                    self._recent[claim.rider].add(key)
                if blocked:
                    self._rerented.add(key)
        self.assumptions.update(
            campaign=campaign.signature(),
            prior_months="provided" if prior_months is not None else "assumed_zero",
            eligibility="duration_proxy"
            if campaign.pass_minutes
            else "normal_member_on_time_assumed",
        )

    def snapshot(self):
        state = super().snapshot()
        return CampaignState(
            **{f.name: getattr(state, f.name) for f in fields(state)},
            waiting=tuple(
                (
                    deadline,
                    key,
                    key in self._recent.get(self._pending[key].rider, ()),
                    key in self._rerented,
                )
                for deadline, key in self._waiting
            ),
            earlier=self._earlier,
        )

    def settle(self, event, requested, **kwargs):
        if event.kind is EventKind.TRUCK or event.outcome is not Outcome.APPLIED:
            return ()
        key = event.event_id
        due = self.release_before(event.at)
        if (
            event.kind is EventKind.RENTAL
            and key not in self._pending
            and key not in self._finished
        ):
            self._rerented.update(self._recent.get(self._riders[key], ()))
        return due + super().settle(event, requested, **kwargs)

    def _review(self, key):
        claim = self._pending[key]
        last = claim.returned
        if not (claim.rental.points or last.points):
            return super()._review(key)
        self._waiting.append((last.at + WAIT, key))
        if last.station_no in self.campaign.shortage:
            self._recent[claim.rider].add(key)
        return ()

    def release_before(self, stop):
        payments = []
        # 정확히 5분인 대여도 제외하므로 경계 시각의 모든 사건 처리 뒤 확정한다.
        while self._waiting and self._waiting[0][0] < stop:
            deadline, key = self._waiting.popleft()
            self.advance(deadline)
            claim = self._pending[key]
            rider = claim.rider
            if rider in self._recent:
                self._recent[rider].discard(key)
                if not self._recent[rider]:
                    del self._recent[rider]
            reason = None
            minutes = self.campaign.pass_minutes
            if minutes and claim.returned.at - claim.rental.at > timedelta(
                minutes=minutes
            ):
                reason = "extra_fee"
            elif key in self._rerented:
                reason = "rerental_5min"
            self._rerented.discard(key)
            paid = self._approve(
                key,
                minimum_minutes=0,
                exclusion=reason,
                annual_remaining=YEAR_LIMIT - self._annual[rider],
            )
            self._annual[rider] += sum(p.approved for p in paid)
            payments.extend(paid)
        return tuple(payments)
