"""한국 시각 기준 합성 근무표. 차량 보유 대수와 운전 가능한 인원은 별개다."""

from dataclasses import dataclass
from datetime import datetime, timedelta

from ai_backend.features.regions import DAEJEON, SEOUL

from ..contracts.state import _count
from ..engine.events import _check_time


@dataclass(frozen=True)
class Shift:
    start: int
    end: int
    drivers: int | None = None  # 미지정 시 센터 보유 차량마다 기사 한 명을 가정한다.

    def __post_init__(self):
        if (
            not all(type(n) is int for n in (self.start, self.end))
            or not 0 <= self.start < self.end <= 24
        ):
            raise ValueError(
                "근무 시작·종료는 0~24시 범위의 순서가 있는 정수여야 합니다."
            )
        if self.drivers is not None:
            _count(self.drivers)

    def capacity(self, at: datetime, size: int) -> int:
        if not self.start <= at.hour < self.end:
            return 0
        return size if self.drivers is None else min(size, self.drivers)

    def deadline(self, at: datetime) -> datetime:
        return at.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(
            hours=self.end
        )


@dataclass(frozen=True)
class Schedule:
    name: str
    morning: Shift
    afternoon: Shift

    def __post_init__(self):
        if (
            not self.morning.start
            < self.afternoon.start
            <= self.morning.end
            < self.afternoon.end
        ):
            raise ValueError("오전·오후조 시작과 종료 순서를 확인하세요.")

    def roster(self, at: datetime, ids: list[str]) -> dict[str, datetime]:
        """오전조는 앞에서, 오후조는 뒤에서 배정해 교대 전 같은 차량을 중복 투입하지 않는다."""
        _check_time(at)
        size = len(ids)
        am = self.staffed(self.morning, at, size)
        pm = self.staffed(self.afternoon, at, size)
        return {
            **dict.fromkeys(ids[size - pm :], self.afternoon.deadline(at)),
            **dict.fromkeys(ids[:am], self.morning.deadline(at)),
        }

    def staffed(self, shift, at, size):
        return shift.capacity(at, size)

    def operating(self, at: datetime) -> bool:
        return any(
            self.staffed(shift, at, 1) for shift in (self.morning, self.afternoon)
        )

    def opens(self, at: datetime) -> bool:
        return at.hour == self.morning.start and at.minute == 0

    def overlaps(self, at: datetime) -> bool:
        return (
            at.hour == self.afternoon.start
            and at.minute == 0
            and at.hour < self.morning.end
        )


@dataclass(frozen=True)
class OvernightShift(Shift):
    """종료는 근무 시작일 기준 시각이다. 자정 뒤에도 전날 마감을 유지한다."""

    def __post_init__(self):
        Shift(self.start, 24, self.drivers)
        if type(self.end) is not int or not 24 < self.end < 24 + self.start:
            raise ValueError("익일 종료 시각을 확인하세요.")

    def capacity(self, at: datetime, size: int) -> int:
        if self.end - 24 <= at.hour < self.start:
            return 0
        return size if self.drivers is None else min(size, self.drivers)

    def deadline(self, at: datetime) -> datetime:
        start = at if at.hour >= self.start else at - timedelta(days=1)
        return super().deadline(start)


TASHU_LIMITS = {"TRK-01": 2, "TRK-02": 4, "TRK-03": 6}


@dataclass(frozen=True)
class TashuSchedule(Schedule):
    teams: int = 3
    drivers_per_team: int = 7
    lunch: int = 12
    dinner: int = 18

    @property
    def breaks(self):
        return self.lunch, self.dinner

    def paused(self, at):
        return at.hour in self.breaks

    def staffed(self, shift, at, size):
        if self.paused(at):
            return 0
        return min(self.drivers_per_team, shift.capacity(at, size))

    def work_until(self, at, end):
        # 휴게 전 마지막 상하차 시한과 조별 센터 복귀 시한은 다르다.
        return min(
            [end]
            + [
                at.replace(hour=h, minute=0, second=0, microsecond=0)
                for h in self.breaks
                if h > at.hour
            ]
        )


def tashu_schedule(roster="TRK-02"):
    if not isinstance(roster, str) or roster not in TASHU_LIMITS:
        raise ValueError("대전 TRK 편성을 확인하세요.")
    cap = TASHU_LIMITS[roster]
    return TashuSchedule(roster, Shift(7, 16, cap), OvernightShift(15, 25, cap))


# 긴급 수거 우선순위에만 사용한다. 시민 반납 상한이나 과잉 보상 기준과 구분한다.
DEFAULT_EMERGENCY_PERCENT = 400
EMERGENCY_PERCENT = {
    SEOUL: DEFAULT_EMERGENCY_PERCENT,
    DAEJEON: DEFAULT_EMERGENCY_PERCENT,
}

# 대전 근무표 미확인. None은 기존 24시간 모의 배차를 명시적으로 유지한다.
REGIONAL_SHIFTS = {
    SEOUL: Schedule("seoul-synthetic-v1", Shift(7, 16), Shift(13, 22)),
    DAEJEON: None,
}
