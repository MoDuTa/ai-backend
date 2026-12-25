"""지역별 강화학습 날짜표. 날짜는 한국 시간의 달력일이다."""

import json
import re
import tomllib
from collections.abc import Collection, Iterator
from dataclasses import dataclass
from datetime import date, timedelta
from enum import StrEnum
from hashlib import sha256
from importlib.resources import files
from typing import ClassVar

from .regions import get_region


def check_split_version(version: str) -> None:
    if not isinstance(version, str) or not re.fullmatch(r"v[0-9]{3,}", version):
        raise ValueError("날짜 분할 판본은 v001 형식이어야 합니다.")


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
        check_split_version(self.version)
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

    def require_training_days(self, days: Collection[date]) -> None:
        self.require_days(days, DateRole.TRAIN)

    def require_days(self, days: Collection[date], role: DateRole) -> None:
        purpose = {
            DateRole.TRAIN: "학습",
            DateRole.VALIDATION: "검증",
            DateRole.TEST: "최종 시험",
            DateRole.EXCLUDED: "제외",
        }[role]
        if not days or any(type(day) is not date for day in days):
            raise ValueError(f"{purpose} 날짜가 필요합니다.")
        if len(set(days)) != len(days):
            raise ValueError(f"{purpose} 날짜가 중복되었습니다.")
        roles = {row.day: row.role for row in self.days}
        for day in days:
            actual = roles.get(day)
            if actual != role:
                label = actual.value if actual is not None else "날짜표 범위 밖"
                raise ValueError(f"{day}은 {purpose}에 사용할 수 없습니다. ({label})")

    def records(self) -> list[dict]:
        return [
            {
                "region": self.region,
                "date": row.day,
                "split": row.role.value,
                "exclusion_reason": row.exclusion_reason,
            }
            for row in self.days
        ]

    def identity(self) -> dict:
        """저장 형식과 무관하게 공유 날짜표와 체크포인트가 대조할 값이다."""
        identity = {
            "schema_version": self.SCHEMA_VERSION,
            "region": self.region,
            "version": self.version,
        }
        contents = json.dumps(
            {**identity, **self.coverage(), "days": self.records()},
            sort_keys=True,
            default=date.isoformat,
        ).encode("utf-8")
        return {**identity, "split_id": sha256(contents).hexdigest()}

    def coverage(self) -> dict:
        return {
            "first": self.first.isoformat(),
            "last": self.last.isoformat(),
            "counts": {role.value: len(self.dates(role)) for role in DateRole},
        }


def check_resume_dates(spec: dict, identity: dict, days: Collection[date]) -> None:
    """현재 판본과 저장 지점의 학습일이 모두 같아야 재개할 수 있다."""
    if spec.get("date_split") != identity:
        raise ValueError("체크포인트의 날짜표 판본 또는 내용이 현재 날짜표와 다릅니다.")
    if sorted(spec["inputs"]["days"]) != sorted(day.isoformat() for day in days):
        raise ValueError("체크포인트의 학습일과 재개할 학습일이 다릅니다.")


def _calendar_days(first: date, last: date) -> Iterator[date]:
    if type(first) is not date or type(last) is not date or first > last:
        raise ValueError("시작일과 종료일이 유효한 날짜 범위를 지정하세요.")
    return (first + timedelta(days=offset) for offset in range((last - first).days + 1))


def load_registered_split(region: str, version: str = "v001") -> DateSplit:
    """저장소에 등록된 과거 정책 실험 일정을 날짜별 역할로 읽는다."""
    get_region(region)
    path = files("ai_backend").joinpath("config", "rl_date_splits.toml")
    with path.open("rb") as stream:
        config = tomllib.load(stream)
    if config.get("schema_version") != DateSplit.SCHEMA_VERSION:
        raise ValueError("지원하지 않는 날짜 분할 스키마입니다.")

    plan = config.get(region, {}).get(version)
    if plan is None:
        raise ValueError(f"등록된 날짜 분할이 없습니다. {region} {version}")
    first, last = plan["first"], plan["last"]
    assigned = [
        SplitDay(day, DateRole.VALIDATION)
        for start, end in plan["validation_weeks"]
        for day in _calendar_days(start, end)
    ]
    assigned.extend(
        SplitDay(row["day"], DateRole.EXCLUDED, row["reason"])
        for row in plan["excluded"]
    )
    assigned.extend(
        SplitDay(day, DateRole.TEST) for day in _calendar_days(plan["test_from"], last)
    )
    # 명시된 역할끼리 겹치면 행을 보존해 DateSplit에서 중복으로 검출한다.
    assigned_dates = {row.day for row in assigned}
    assigned.extend(
        SplitDay(day, DateRole.TRAIN)
        for day in _calendar_days(first, last)
        if day not in assigned_dates
    )
    return DateSplit(region, version, first, last, tuple(assigned))
