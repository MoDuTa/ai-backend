"""회고 평가 날짜를 공휴일, 요일과 실제 강수 관측으로 묶는다."""

from datetime import date
from pathlib import Path

import pandas as pd

from ai_backend.features.dataset_catalog import holiday_items
from ai_backend.features.registry import CATALOG_SOURCES, HOLIDAY_FILES
from ai_backend.storage.inputs import input_path

from ..regions import SEOUL, get_region

DAY_TYPES = ("holiday", "weekday", "weekend", "calendar_unknown")
WEATHER_TYPES = ("wet", "dry", "weather_unknown")
KEYS = ["observed_at_kst", "nx", "ny"]
AMOUNT, TYPE = "precipitation_1h_mm", "precipitation_type"


def _holidays(drive: Path, year: int) -> set[date]:
    path = input_path(drive, HOLIDAY_FILES.format(year=year))
    days = {
        date.fromisoformat(str(row["locdate"]))
        for row in holiday_items(path)
        if row["isHoliday"] == "Y"
    }
    if not days or any(day.year != year for day in days):
        raise ValueError(f"{year}년 공휴일 날짜표를 확인할 수 없습니다.")
    return days


def _weather(drive: Path, region: str, year: int):
    sources = CATALOG_SOURCES[region]
    pattern = sources["weather"].pattern.replace("20??", "{year}")
    observations = input_path(drive, pattern.format(year=year))
    if region != SEOUL:
        return pd.read_parquet(observations, columns=[*KEYS, AMOUNT, TYPE])
    weather = pd.read_csv(observations, usecols=[*KEYS, AMOUNT])
    precipitation = input_path(
        drive, sources["precipitation"].pattern.format(year=year)
    )
    if not precipitation.exists():
        return weather.assign(**{TYPE: None})
    kinds = pd.read_csv(precipitation, usecols=[*KEYS, TYPE])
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
        holidays, weather = None, {}
        if drive is not None:
            try:
                holidays = _holidays(drive, year)
            except (OSError, ValueError, KeyError, TypeError):
                pass
            try:
                weather = _precipitation_days(_weather(drive, region, year), selected)
            except (OSError, ValueError, KeyError, TypeError):
                pass
        for day in selected:
            if holidays is None:
                day_type = "calendar_unknown"
            elif day in holidays:
                day_type = "holiday"
            else:
                day_type = "weekend" if day.weekday() >= 5 else "weekday"
            results[day] = (day_type, weather.get(day, "weather_unknown"))
    return results
