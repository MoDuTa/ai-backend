from dataclasses import replace
from datetime import date, datetime, timedelta

import pytest

from ai_backend.rebalancing.date_split import DateRole, DateSplit, SplitDay
from ai_backend.rebalancing.regions import DAEJEON, SEOUL

FIRST = date(2025, 1, 30)
LAST = date(2025, 2, 3)
ROWS = (
    SplitDay(FIRST, DateRole.TRAIN),
    SplitDay(date(2025, 1, 31), DateRole.VALIDATION),
    SplitDay(date(2025, 2, 1), DateRole.TRAIN),
    SplitDay(date(2025, 2, 2), DateRole.EXCLUDED, "자정 재고 누락"),
    SplitDay(LAST, DateRole.TEST),
)


@pytest.mark.parametrize("region", [SEOUL, DAEJEON])
def test_regional_split_accepts_validation_between_training_days(region):
    split = DateSplit(region, "v001", FIRST, LAST, ROWS[::-1])

    assert split.region == region
    assert split.days == ROWS
    assert split.dates(DateRole.TRAIN) == (ROWS[0].day, ROWS[2].day)
    assert split.dates(DateRole.VALIDATION) == (ROWS[1].day,)
    assert split.dates(DateRole.TEST) == (LAST,)
    assert split.dates(DateRole.EXCLUDED) == (ROWS[3].day,)


@pytest.mark.parametrize(
    ("rows", "error"),
    [
        (ROWS[:2] + ROWS[3:], "누락"),
        (ROWS[1:], "누락"),
        (ROWS + (replace(ROWS[1], role=DateRole.TRAIN),), "중복"),
        (ROWS + (SplitDay(LAST + timedelta(days=1), DateRole.TEST),), "범위"),
        ((replace(ROWS[0], role=DateRole.TEST),) + ROWS[1:], "최종 시험일"),
    ],
)
def test_split_rejects_invalid_calendar(rows, error):
    with pytest.raises(ValueError, match=error):
        DateSplit(SEOUL, "v001", FIRST, LAST, rows)


def test_split_rejects_invalid_region_and_version():
    with pytest.raises(ValueError, match="지원하지 않는 지역"):
        DateSplit("busan", "v001", FIRST, LAST, ROWS)
    with pytest.raises(ValueError, match="판본"):
        DateSplit(DAEJEON, "../v001", FIRST, LAST, ROWS)


def test_split_day_rejects_timestamps_and_invalid_roles_or_reasons():
    with pytest.raises(ValueError, match="날짜"):
        SplitDay(datetime(2025, 1, 30), DateRole.TRAIN)
    with pytest.raises(ValueError):
        SplitDay(FIRST, "unknown")
    with pytest.raises(ValueError, match="제외 사유"):
        SplitDay(FIRST, DateRole.EXCLUDED)
    with pytest.raises(ValueError, match="제외 사유"):
        SplitDay(FIRST, DateRole.VALIDATION, "자정 재고 누락")
