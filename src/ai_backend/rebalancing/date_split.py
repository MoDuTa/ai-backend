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

from .regions import DAEJEON, get_region

DAEJEON_CALENDAR = "daejeon-01h-v1"
DAY = timedelta(days=1)
FORMAL_STARTS = {
    "seoul": (date(2025, 1, 13), date(2025, 9, 4)),
    DAEJEON: (date(2026, 1, 12), date(2026, 8, 8)),
}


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
class WeekReplacement:
    original: date
    start: date
    reason: str

    def __post_init__(self):
        if (
            type(self.original) is not date
            or type(self.start) is not date
            or not isinstance(self.reason, str)
            or not self.reason.strip()
        ):
            raise ValueError("대체할 주간·시작일·사유가 필요합니다.")
        season = {1, 2} if self.original.month == 1 else {6, 7, 8}
        if (
            self.original not in FORMAL_STARTS[DAEJEON]
            or self.start.year != self.original.year
            or abs((self.original - self.start).days) < 7
            or any((self.start + i * DAY).month not in season for i in range(7))
        ):
            raise ValueError("정식 검증 주 전체를 같은 계절의 다른 7일로 대체하세요.")

    def record(self):
        return {
            "original": str(self.original),
            "start": str(self.start),
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class DateSplit:
    """한 지역의 고정된 날짜 범위와 날짜별 역할을 한 판본으로 관리한다."""

    SCHEMA_VERSION: ClassVar[int] = 1

    region: str
    version: str
    first: date
    last: date
    days: tuple[SplitDay, ...]
    calendar: str | None = None
    replacements: tuple[WeekReplacement, ...] = ()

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

        if self.calendar is not None:
            if (
                self.region != DAEJEON
                or self.calendar != DAEJEON_CALENDAR
                or self.version == "v001"
                or (self.version == "v002" and self.replacements)
            ):
                raise ValueError("대전 운영일과 날짜표 판본을 확인하세요.")
            if len({r.original for r in self.replacements}) != len(self.replacements):
                raise ValueError("같은 검증 주간을 중복 대체할 수 없습니다.")
            self.require_days(self.comparison_days(), DateRole.VALIDATION)
        elif self.replacements or (self.region == DAEJEON and self.version == "v002"):
            raise ValueError("대전 01시 달력 근거가 없습니다.")

        test = self.dates(DateRole.TEST)
        for role in (DateRole.TRAIN, DateRole.VALIDATION):
            dates = self.dates(role)
            if test and dates and test[0] <= dates[-1]:
                raise ValueError(
                    "최종 시험일은 모든 학습일과 검증일보다 늦어야 합니다."
                )

    def usage_days(self, day: date) -> tuple[date, ...]:
        """01시 종료와 추가 정산을 읽는 달력일도 사용 원장에 남긴다."""
        return (day, day + DAY) if self.calendar else (day,)

    def comparison_days(self) -> tuple[date, ...]:
        changes = {r.original: r.start for r in self.replacements}
        return tuple(
            changes.get(start, start) + i * DAY
            for start in FORMAL_STARTS[self.region]
            for i in range(7)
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
                if actual == DateRole.EXCLUDED:
                    label += " · " + self.days[(day - self.first).days].exclusion_reason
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
        if self.calendar:
            identity.update(
                calendar=self.calendar,
                comparison_days=[str(d) for d in self.comparison_days()],
                replacements=[r.record() for r in self.replacements],
            )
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
    if not isinstance(identity, dict) or spec.get("date_split") != identity:
        raise ValueError("체크포인트의 날짜표 판본 또는 내용이 현재 날짜표와 다릅니다.")
    if identity.get("calendar") or (
        identity.get("region") == DAEJEON and identity.get("version") != "v001"
    ):
        registered_identity(DAEJEON, identity).require_training_days(days)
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
    calendar, changes, guards = None, (), {}
    weeks = list(plan["validation_weeks"])
    if region == DAEJEON and version != "v001":
        calendar = DAEJEON_CALENDAR
        weeks, changes, guards = _operating_weeks(plan, config[region]["v001"])
    first, last = plan["first"], plan["last"]
    assigned = [
        SplitDay(day, DateRole.VALIDATION)
        for start, end in weeks
        for day in _calendar_days(start, end)
    ]
    assigned.extend(
        SplitDay(day, DateRole.EXCLUDED, reason) for day, reason in guards.items()
    )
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
    return DateSplit(region, version, first, last, tuple(assigned), calendar, changes)


def _operating_weeks(plan, original):
    """원래 8주를 해제하지 않고 추가 예약과 정산 경계를 전체 기간에서 계산한다."""
    if plan.get("calendar") != DAEJEON_CALENDAR or any(
        plan[key] != original[key]
        for key in ("first", "last", "test_from", "validation_weeks")
    ):
        raise ValueError("대전 검증 8주와 시험 기간을 유지하세요.")
    first, test = plan["first"], plan["test_from"]
    changes = tuple(WeekReplacement(**item) for item in plan["replacements"])
    weeks = list(plan["validation_weeks"])
    for change in changes:
        week = [change.start, change.start + 6 * DAY]
        if week not in weeks:
            weeks.append(week)
    reserved = set()
    excluded = {}
    for start, end in weeks:
        week = set(_calendar_days(start, end))
        if len(week) != 7 or reserved & week or start < first or end >= test - DAY:
            raise ValueError("검증 주간 중복 또는 시험일 정산 경계 침범입니다.")
        reserved.update(week)
        if start > first:
            excluded[start - DAY] = "검증 직전일 · 다음 날 운행·정산 중첩"
        excluded[end + DAY] = "검증 다음 날 · 03시까지 정산 중첩"
    excluded[test - DAY] = "독립 시험 직전일 · 다음 날 운행·정산 중첩"
    for day in reserved:
        excluded.pop(day, None)
    return weeks, changes, excluded


def registered_identity(region: str, identity: dict) -> DateSplit:
    """날짜 수가 같아도 사유나 대체 이력이 바뀌면 다른 실행이다."""
    if not isinstance(identity, dict) or identity.get("region") != region:
        raise ValueError("날짜표 지역과 판본이 필요합니다.")
    split = load_registered_split(region, identity.get("version"))
    if split.identity() != identity:
        raise ValueError("등록 날짜표의 판본 또는 내용이 다릅니다.")
    return split


def comparison_dates(region, identity=None):
    split = (
        registered_identity(region, identity)
        if identity is not None
        else load_registered_split(region)
    )
    return split.comparison_days()


def registered_versions(region: str) -> tuple[str, ...]:
    get_region(region)
    with (
        files("ai_backend")
        .joinpath("config", "rl_date_splits.toml")
        .open("rb") as stream
    ):
        return tuple(tomllib.load(stream)[region])


def check_calendar_inputs(spec: dict) -> None:
    """정규화와 체크포인트 검사 모두 실제 입력일을 등록표와 대조한다."""
    identity = spec.get("date_split") or {}
    calendar = (spec.get("execution") or {}).get("calendar")
    if (
        not calendar
        and not identity.get("calendar")
        and not (
            identity.get("region") == DAEJEON and identity.get("version") != "v001"
        )
    ):
        return
    split = registered_identity(spec.get("region"), identity)
    if not split.calendar or split.calendar != calendar:
        raise ValueError("실행 환경과 날짜표의 운영일이 다릅니다.")
    split.require_training_days(
        tuple(date.fromisoformat(k) for k in spec["inputs"]["days"])
    )
