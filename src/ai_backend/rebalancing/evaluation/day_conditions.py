"""회고 평가 날짜를 공휴일, 요일과 실제 강수 관측으로 묶는다."""

from datetime import date
from pathlib import Path

import pandas as pd

from ai_backend.features.dataset_catalog import holiday_page
from ai_backend.features.registry import CATALOG_SOURCES, HOLIDAY_FILES
from ai_backend.storage.inputs import input_path

from ..regions import SEOUL, get_region

DAY_TYPES = ("holiday", "weekday", "weekend", "calendar_unknown")
WEATHER_TYPES = ("wet", "dry", "weather_unknown")
KEYS = ["observed_at_kst", "nx", "ny"]
AMOUNT, TYPE = "precipitation_1h_mm", "precipitation_type"


def _holidays(drive: Path, year: int) -> tuple[set[date], bool]:
    path = input_path(drive, HOLIDAY_FILES.format(year=year))
    rows, body = holiday_page(path)
    days = set()
    for row in rows:
        day = date.fromisoformat(str(row["locdate"]))
        if day.year != year or row["isHoliday"] not in ("Y", "N"):
            raise ValueError(f"{year}년 공휴일 날짜표를 확인할 수 없습니다.")
        if row["isHoliday"] == "Y":
            days.add(day)

    # 같은 날짜에 공휴일이 여럿일 수 있어 중복 제거 전 응답 건수를 비교한다.
    # 일부만 받은 경우에도 확인된 공휴일은 보존하되 나머지를 평일로 단정하지 않는다.
    size = str(body.get("numOfRows"))
    complete = (
        bool(days)
        and str(body.get("pageNo")) == "1"
        and str(body.get("totalCount")) == str(len(rows))
        and size.isdecimal()
        and int(size) >= len(rows)
    )
    return days, complete


def _observation_column(drive: Path, pattern: str, year: int, column: str):
    try:
        path = input_path(drive, pattern.format(year=year))
        frame = pd.read_csv(path, usecols=[*KEYS, column])
    except (OSError, ValueError):
        return None
    frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def _weather(drive: Path, region: str, year: int):
    sources = CATALOG_SOURCES[region]
    pattern = sources["weather"].pattern.replace("20??", "{year}")
    if region != SEOUL:
        observations = input_path(drive, pattern.format(year=year))
        return pd.read_parquet(observations, columns=[*KEYS, AMOUNT, TYPE])

    weather = _observation_column(drive, pattern, year, AMOUNT)
    kinds = _observation_column(drive, sources["precipitation"].pattern, year, TYPE)
    if weather is None and kinds is None:
        raise ValueError(f"{year}년 강수 관측을 확인할 수 없습니다.")
    if weather is None:
        return kinds.assign(**{AMOUNT: float("nan")})
    if kinds is None:
        return weather.assign(**{TYPE: float("nan")})
    return weather.merge(kinds, how="outer", on=KEYS, validate="one_to_one")


def _precipitation_days(frame, days: set[date]) -> dict[date, str]:
    stamps = pd.to_datetime(frame["observed_at_kst"])
    if stamps.dt.tz is not None:
        stamps = stamps.dt.tz_convert("Asia/Seoul")
    grid_count = len(frame[["nx", "ny"]].dropna().drop_duplicates())
    frame = frame.assign(day=stamps.dt.date, hour=stamps.dt.hour)
    result = {}
    for day, rows in frame.loc[frame.day.isin(days)].groupby("day"):
        amount = rows[AMOUNT]
        kind = rows[TYPE]
        if (amount.gt(0) | kind.between(1, 7)).any():
            result[day] = "wet"
            continue
        dry = rows.loc[amount.eq(0) & kind.eq(0), ["nx", "ny", "hour"]]
        if grid_count and len(dry.dropna().drop_duplicates()) == 24 * grid_count:
            result[day] = "dry"
    return result


def day_conditions(drive: Path | None, region: str, days: set[date]) -> dict:
    """비·눈 관측이 하나라도 있으면 강수일로, 관측이 불완전하면 미확인으로 분류한다."""
    get_region(region)
    results = {}
    for year in sorted({day.year for day in days}):
        selected = {day for day in days if day.year == year}
        holidays, complete, weather = set(), False, {}
        if drive is not None:
            try:
                holidays, complete = _holidays(drive, year)
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                pass
            try:
                weather = _precipitation_days(_weather(drive, region, year), selected)
            except (OSError, ValueError, KeyError, TypeError):
                pass
        for day in selected:
            if day in holidays:
                day_type = "holiday"
            elif not complete:
                day_type = "calendar_unknown"
            else:
                day_type = "weekend" if day.weekday() >= 5 else "weekday"
            results[day] = (day_type, weather.get(day, "weather_unknown"))
    return results
