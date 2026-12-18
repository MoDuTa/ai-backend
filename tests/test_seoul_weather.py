from datetime import datetime, timedelta

import pytest

from ai_backend.features.registry import GROUP_OUTPUT_COLUMNS
from ai_backend.preprocessing.seoul_weather import repair_grid_hours

T = datetime(2025, 7, 8)
HOUR = timedelta(hours=1)


def test_outage_and_ordinary_negative_temperatures():
    grids = {(x, 125) for x in range(32)}
    rows = [
        (at, x, y, *values)
        for x, y in grids
        for at, values in [
            (T - HOUR, (23, 0, 90, 2)),
            (T, (-1, None, None, None)),
            (T + HOUR, (-1, 0, 50, 0)),
        ]
    ]
    output, report = repair_grid_hours(
        rows, GROUP_OUTPUT_COLUMNS["weather"], T, T + 2 * HOUR, grids, set()
    )
    assert report["invalid_counts"] == {"temperature_c": 32}
    assert len(report["fills"]) == 32 * 4
    assert all(row[3:7] == (23, 0, 90, 2) for row in output if row[0] == T)
    assert all(row[3:7] == (-1, 0, 50, 0) for row in output if row[0] > T)


def test_precipitation_mode_missing_rows_and_non_recursive_sources():
    rows = [
        (T - HOUR, 60, 127, 0),
        (T, 59, 127, 1),
        (T, 61, 127, 3),
        (T, 60, 128, 3),
        (T, 60, 126, 4),
        (T, 59, 128, 1),
        (T, 58, 127, -1),
        (T + HOUR, 60, 127, 0.5),
    ]
    output, report = repair_grid_hours(
        rows, ("precipitation_type",), T, T + 2 * HOUR, {(60, 127), (57, 127)}, set()
    )
    by_key = {row[:3]: row[3] for row in output}
    assert by_key[T, 60, 127] == 3  # 대각선과 직전 0은 투표에서 제외
    assert by_key[T, 60, 126] == 4  # 검토 중인 실제 코드는 유지
    assert by_key[T, 58, 127] == 1
    assert by_key[T, 57, 127] is None  # 옆 격자에서 방금 채운 값은 사용할 수 없음
    assert by_key[T + HOUR, 60, 127] is None
    assert report["invalid_counts"] == {"precipitation_type": 2}
    with pytest.raises(ValueError, match="중복"):
        repair_grid_hours(
            rows + rows, ("precipitation_type",), T, T + HOUR, set(), set()
        )


def test_precipitation_mode_tie_and_missing_neighbor():
    rows = [(T, 59, 127, 2), (T, 61, 127, 1), (T, 60, 128, None)]
    output, _ = repair_grid_hours(
        rows, ("precipitation_type",), T, T + HOUR, {(60, 127)}, set()
    )
    assert next(row[3] for row in output if row[1:3] == (60, 127)) == 1
