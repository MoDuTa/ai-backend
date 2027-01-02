"""시뮬레이션에 주입하는 가상 수요와 과거 평균 수요. 파일과 실제 운행은 읽지 않는다."""

from collections.abc import Iterable, Mapping
from datetime import date, timedelta

from .contracts import Demand, NetworkSnapshot, StationForecast, StationState

SLOTS_PER_DAY = 24 * 6
# 23:50 기준 120분 전망에는 다음 날 00:00~01:50의 11칸이 더 필요하다.
NEXT_DAY_SLOTS = 12 - 1


def _eligible(station: StationState) -> bool:
    return station.operating and station.inventory is not None and station.capacity > 0


class FixedDemandPredictor:
    """손계산용 고정 수요. 지점별 값이 공통값보다 우선하며, 기본값은 미제공이다."""

    def __init__(
        self,
        default: StationForecast | None = None,
        *,
        by_station: Mapping[str, StationForecast] | None = None,
    ) -> None:
        self._default = default
        self._by_station = dict(by_station or {})

    def covered_slots(self, ready):
        """준비 검사에서는 센터 배정 전의 자정 재고를 예측기에 넘기지 않는다."""
        forecasts = [self._by_station.get(key, self._default) for key in ready]
        return (
            SLOTS_PER_DAY * sum(f is not None for f in forecasts),
            12 * sum(f is not None and f.last_60m is not None for f in forecasts),
        )

    def predict(
        self, snapshot: NetworkSnapshot, *, full_plan: bool
    ) -> dict[str, StationForecast]:
        forecasts = {}
        for station in snapshot.stations:
            if not _eligible(station):
                continue
            value = self._by_station.get(station.station_no, self._default)
            if value is not None:
                forecasts[station.station_no] = (
                    value
                    if full_plan
                    else StationForecast(value.first_30m, value.next_30m)
                )
        return forecasts


def _sum_slots(slots: list[Demand | None], start: int, count: int) -> Demand | None:
    """같은 요일·시간대의 평균 건수를 더한다. 한 칸이라도 비면 구간 전체가 미확인이다."""
    rentals = returns = 0.0
    for index in range(start, start + count):
        value = slots[index]
        if value is None:
            return None
        rentals += value.rentals
        returns += value.returns
    return Demand(rentals, returns)


class HistoricalAveragePredictor:
    """하루 동안 재사용할 대여소별 10분 평균. 입력 행은 번호, ISO 요일, 칸 번호, 수요 순이다."""

    def __init__(
        self,
        day: date,
        rows: Iterable[tuple[str, int, int, Demand]],
        *,
        next_day_slots=NEXT_DAY_SLOTS,
    ) -> None:
        self.day = day
        today = day.isoweekday()
        tomorrow = (day + timedelta(days=1)).isoweekday()
        self._profiles: dict[str, list[Demand | None]] = {}
        for number, weekday, slot, demand in rows:
            if not 1 <= weekday <= 7 or not 0 <= slot < SLOTS_PER_DAY:
                raise ValueError(f"잘못된 요일 또는 10분 칸: {weekday}, {slot}")
            if weekday == tomorrow and slot < next_day_slots:
                slot += SLOTS_PER_DAY
            elif weekday != today:
                continue
            if number not in self._profiles:
                self._profiles[number] = [None] * (SLOTS_PER_DAY + next_day_slots)
            profile = self._profiles[number]
            if profile[slot] is not None:
                raise ValueError(
                    f"대여소별 평균이 중복되었습니다: {number}, {weekday}, {slot % SLOTS_PER_DAY}"
                )
            profile[slot] = demand

    def covered_slots(self, stations: set[str], *, lead_minutes=0) -> tuple[int, int]:
        """실제 예측을 144번 반복하지 않고 연속된 6칸과 전체 계획의 12칸을 센다."""
        # 월초 첫 마감만 전월에 걸친다. 이후 칸의 연속성은 그대로 유지한다.
        skip_first = self.day.day == 1 and lead_minutes > 0
        return self.covered_range(stations, int(skip_first), SLOTS_PER_DAY)

    def covered_range(self, stations, start, stop):
        """[start, stop) 판단의 완전한 전망만 센다. 전체 계획은 자정 격자다."""
        short = full = 0
        for key in stations:
            consecutive = 0
            for end, value in enumerate(self._profiles.get(key, ()), 1):
                consecutive = 0 if value is None else consecutive + 1
                if consecutive >= 6 and start <= end - 6 < stop:
                    short += 1
                if consecutive >= 12 and end % 12 == 0 and start <= end - 12 < stop:
                    full += 1
        return short, full

    @property
    def profiles_sha256(self) -> str:
        """첫 관측에 보이지 않는 시간대의 과거 평균도 재개 전에 대조한다."""
        from hashlib import sha256

        h = sha256()
        for key in sorted(self._profiles):
            h.update(repr((key, self._profiles[key])).encode())
        return h.hexdigest()

    def predict(
        self, snapshot: NetworkSnapshot, *, full_plan: bool
    ) -> dict[str, StationForecast]:
        if snapshot.at.date() != self.day:
            raise ValueError(
                f"과거 평균 적용 날짜가 다릅니다: {self.day}, {snapshot.at.date()}"
            )
        # 월초 자정에는 이번 달 평균의 전월 말 두 분이 아직 마감되지 않았다.
        if snapshot.observation_cutoff.month != self.day.month:
            return {}
        start = snapshot.at.hour * 6 + snapshot.at.minute // 10
        return self.forecasts_at(snapshot, start, full_plan=full_plan)

    def forecasts_at(self, snapshot, start, *, full_plan):
        """어댑터가 마감 월을 검증한 뒤 기준일 자정부터의 칸 번호로 조회한다."""
        forecasts = {}
        for station in snapshot.stations:
            slots = self._profiles.get(station.station_no)
            if slots is None or not _eligible(station):
                continue
            first = _sum_slots(slots, start, 3)
            second = _sum_slots(slots, start + 3, 3)
            # 공통 계약의 앞 두 구간은 필수다. 120분만 없을 때는 60분 전망을 살린다.
            if first is None or second is None:
                continue
            last = _sum_slots(slots, start + 6, 6) if full_plan else None
            forecasts[station.station_no] = StationForecast(first, second, last)
        return forecasts
