"""지역별 강화학습 날짜표. 날짜는 한국 시간의 달력일이다."""

import re
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from typing import ClassVar

from .regions import get_region


class DateRole(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"
    EXCLUDED = "excluded"


@dataclass(frozen=True, slots=True)
class SplitDay:
    day: date
    role: DateRole
    exclusion_reason: str | None = None

    def __post_init__(self) -> None:
        if type(self.day) is not date:
            raise ValueError("분할표에는 시각을 제외한 날짜가 필요합니다.")
        object.__setattr__(self, "role", DateRole(self.role))
        if self.role == DateRole.EXCLUDED:
            if (
                not isinstance(self.exclusion_reason, str)
                or not self.exclusion_reason.strip()
            ):
                raise ValueError(f"{self.day}의 제외 사유가 필요합니다.")
        elif self.exclusion_reason is not None:
            raise ValueError(f"{self.day}은 제외일에만 제외 사유를 지정할 수 있습니다.")


@dataclass(frozen=True, slots=True)
class DateSplit:
    """한 지역의 고정된 날짜 범위와 날짜별 역할을 한 판본으로 관리한다."""

    SCHEMA_VERSION: ClassVar[int] = 1

    region: str
    version: str
    first: date
    last: date
    days: tuple[SplitDay, ...]

    def __post_init__(self) -> None:
        get_region(self.region)
        if not isinstance(self.version, str) or not re.fullmatch(
            r"v[0-9]{3,}", self.version
        ):
            raise ValueError("날짜 분할 판본은 v001 형식이어야 합니다.")
        if (
            type(self.first) is not date
            or type(self.last) is not date
            or self.first > self.last
        ):
            raise ValueError("날짜 분할의 시작일과 종료일을 확인하세요.")

        days = tuple(sorted(self.days, key=lambda row: row.day))
        seen: set[date] = set()
        for row in days:
            if not self.first <= row.day <= self.last:
                raise ValueError(f"{row.day}은 날짜 분할 범위를 벗어났습니다.")
            if row.day in seen:
                raise ValueError(f"{row.day}의 분할 행이 중복되었습니다.")
            seen.add(row.day)
        if len(seen) != (self.last - self.first).days + 1:
            raise ValueError("날짜 분할 범위에 역할이 누락된 날이 있습니다.")
        object.__setattr__(self, "days", days)

        test = self.dates(DateRole.TEST)
        for role in (DateRole.TRAIN, DateRole.VALIDATION):
            dates = self.dates(role)
            if test and dates and test[0] <= dates[-1]:
                raise ValueError(
                    "최종 시험일은 모든 학습일과 검증일보다 늦어야 합니다."
                )

    def dates(self, role: DateRole) -> tuple[date, ...]:
        """선택한 역할에 해당하는 날짜를 오름차순으로 반환한다."""
        role = DateRole(role)
        return tuple(row.day for row in self.days if row.role == role)
