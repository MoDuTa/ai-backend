from datetime import date, datetime, timedelta

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ai_backend.preprocessing.daejeon_rental_profile import history, known_gaps, profile


def test_gap_at_profile_cutoff():
    start, end = date(2024, 12, 1), date(2025, 1, 1)
    for hour in ("01:00", "12:00"):
        assert not known_gaps([["2024-12-31 18:00", "2025-01-01 " + hour]], start, end)
    assert known_gaps([["2024-12-31 12:00", "2025-01-01 01:00"]], start, end) == [
        ["2024-12-31 12:00:00", "2025-01-01 00:00:00"]]


def trips(rows):
    return pa.Table.from_pylist(
        [
            {
                "station_no": station,
                "bucket_start_kst": datetime.fromisoformat(stamp),
                "rental_count": r,
                "return_count": t,
            }
            for station, stamp, r, t in rows
        ]
    )


def test_profile_b_ratio_counts_only_complete_windows():
    # 두 주의 첫 세 칸 중 두 칸만 추정 0건이다. 셋째 주는 한 칸뿐이다.
    data = trips([
        ("ST0007", f"2024-01-{day:02} 01:{minute*10:02}", r, 0)
        for day, counts in [(1,[1,0,2]),(8,[0,3,4]),(15,[0])]
        for minute,r in enumerate(counts)
    ])
    marked = data.append_column("estimated",pa.array([False,True,False,True,False,False,True]))
    start,end = date(2024,1,1),date(2024,1,22)
    rows = {row["slot_10min"]:row for row in profile(marked,start,end).to_pylist()}
    assert rows[6]["sample_count"] == 3
    assert rows[6]["estimated_zero_ratio_10min"] == pytest.approx(2/3)
    for slot, name in [(6,"0_30"),(3,"30_60"),(0,"60_90")]:
        assert rows[slot][f"sample_count_{name}"] == 2
        assert rows[slot][f"avg_rental_{name}"] == 5
        assert rows[slot][f"estimated_zero_ratio_{name}"] == pytest.approx(2/6)
    assert rows[7]["sample_count_0_30"] == 0
    assert rows[7]["estimated_zero_ratio_0_30"] is None
    with pytest.raises(ValueError):
        profile(data,start,end)


def test_b_120m_uses_six_slots_from_one_date_and_preserves_v1():
    # 세 번째 월요일은 00:40이 비어 있어 60~90분 표본으로만 쓸 수 있다.
    data = trips([
        ("ST0007", f"2024-01-{day:02} 00:{i * 10:02}", r, t)
        for day, counts in [
            (8, [(1, 0), (0, 0), (0, 2), (0, 0), (1, 3), (2, 0)]),
            (15, [(0, 0)] * 6),
            (22, [(3, 0), (0, 1), (3, 3), (1, 0), None, (9, 0)]),
        ]
        for i, pair in enumerate(counts) if pair is not None
        for r, t in [pair]
    ])
    zeros = [not (row["rental_count"] or row["return_count"]) for row in data.to_pylist()]
    marked = data.append_column("estimated", pa.array(zeros))
    start, end = date(2024, 1, 1), date(2024, 2, 1)
    old = profile(marked, start, end)
    result = profile(marked, start, end, include_120m=True)
    assert result.select(old.column_names).equals(old)
    assert len(result.column_names) == len(old.column_names) + 5
    rows = {(r["weekday"], r["slot_10min"]): r for r in result.to_pylist()}
    sunday = rows[7, 138]  # 일요일 23시 기준 → 월요일 00:00~01:00
    assert sunday["sample_count_60_90"] == 3
    assert sunday["sample_count_60_120"] == 2
    assert sunday["avg_rental_60_120"] == 2
    assert sunday["avg_return_60_120"] == 2.5
    assert sunday["avg_net_inflow_60_120"] == 0.5
    assert sunday["estimated_zero_ratio_60_120"] == pytest.approx(8 / 12)
    assert rows[7, 139]["sample_count_60_120"] == 0
    for name in ("avg_rental", "avg_return", "avg_net_inflow", "estimated_zero_ratio"):
        assert rows[7, 139][f"{name}_60_120"] is None


def test_b_120m_does_not_cross_history_cutoff_or_station(tmp_path):
    path = tmp_path / "history.parquet"
    end = datetime(2024, 2, 1)
    data = trips([
        ("ST0003", str(end + timedelta(minutes=i * 10)), 1, 0)
        for i in range(-5, 1)
    ] + [("ST0007", "2024-01-01 00:00", 1, 0)])
    pq.write_table(data, path)
    start = date(2024, 1, 1)
    with duckdb.connect() as db:
        past = history(db, [path], start, end.date(), [])
    marked = past.append_column("estimated", pa.array([False] * len(past)))
    result = profile(marked, start, end.date(), include_120m=True)
    assert max(result["sample_count_60_90"].to_pylist()) == 1
    assert max(result["sample_count_60_120"].to_pylist()) == 0


def test_complete_samples_week_rollover_and_gaps():
    rows = []
    for start in ("2024-01-08 00:00", "2024-01-15 00:00"):
        for i in range(3):
            rows.append(
                (
                    "ST0007",
                    str(datetime.fromisoformat(start) + timedelta(minutes=10 * i)),
                    i,
                    2,
                )
            )
    rows.append(("ST0007", "2024-01-22 00:00", 3, 0))
    data = profile(trips(rows), date(2024, 1, 1), date(2024, 2, 1))
    slots = {(r["weekday"], r["slot_10min"]): r for r in data.to_pylist()}
    monday = slots[1, 0]
    assert monday["sample_count"] == 3 and monday["avg_rental_10min"] == 1
    assert monday["sample_count_0_30"] == 2 and monday["avg_rental_0_30"] == 3
    assert monday["avg_return_0_30"] == 6 and monday["avg_net_inflow_0_30"] == 3
    assert monday["avg_return_30_60"] is None
    assert slots[7, 141]["avg_rental_30_60"] == 3
    assert slots[7, 138]["avg_return_60_90"] == 6
    assert slots[7, 138]["avg_rental_10min"] is None


def test_cutoff_and_outage(tmp_path):
    path = tmp_path / "sample.parquet"
    pq.write_table(
        trips(
            [
                ("ST0003", stamp, 1, 0)
                for stamp in (
                    "2024-01-01 00:00",
                    "2024-01-01 00:10",
                    "2024-01-01 00:20",
                    "2024-01-31 23:40",
                    "2024-01-31 23:50",
                    "2024-02-01 00:00",
                )
            ]
        ),
        path,
    )
    start, end = date(2024, 1, 1), date(2024, 2, 1)
    with duckdb.connect() as db:
        data = history(
            db, [path], start, end, [["2024-01-01 00:10", "2024-01-01 00:20"]]
        )
    assert len(data) == 4
    result = profile(data, start, end)
    assert result["avg_rental_0_30"].null_count == 4
    assert result["sample_count_30_60"].to_pylist() == [0] * 4


def test_station_boundary_and_peak_weight():
    data = trips(
        [
            ("ST0003", "2024-01-01 07:00", 1, 3),
            ("ST0003", "2024-01-01 07:10", 2, 0),
            ("ST0003", "2024-01-08 07:00", 0, 3),
            ("ST0003", "2024-01-31 23:50", 1, 0),
            ("ST0007", "2024-01-01 00:00", 1, 0),
            ("ST0007", "2024-01-01 00:10", 1, 0),
        ]
    )
    result = profile(data, date(2024, 1, 1), date(2024, 2, 1))
    assert result["avg_rental_0_30"].null_count == len(result)
    assert result["commute_net_inflow"].to_pylist()[:2] == [1, 1]
    assert result["station_no"].to_pylist()[-1] == "ST0007"


@pytest.mark.parametrize("station, copies", [("ST0001", 1), ("7", 1), ("ST0007", 2)])
def test_internal_invalid_or_duplicate(station, copies):
    row = (station, "2024-01-01 00:00", 1, 0)
    with pytest.raises(ValueError):
        profile(trips([row] * copies), date(2024, 1, 1), date(2024, 2, 1))
