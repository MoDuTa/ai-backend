"""임시 Drive의 서울 기준판·실적·월 경계 운행을 함께 읽는다."""

import json
import shutil
import sys
from datetime import date, timedelta

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ai_backend.features.registry import (
    RENTAL_PROFILE,
    STATION_CAPACITY,
    STATION_SNAPSHOTS,
)
from ai_backend.rebalancing.adapters.seoul import (
    KST,
    load_hourly_inventory,
    load_seoul_day,
    return_options,
)
from ai_backend.rebalancing.benchmark import main
from ai_backend.rebalancing.contracts import CenterState, Usage
from ai_backend.rebalancing.engine import ReturnLimit
from ai_backend.rebalancing.regions import get_region
from ai_backend.simulation.seoul import HISTORY, INVENTORY

DAY = date(2025, 1, 1)


@pytest.fixture
def drive(tmp_path):
    stations = tmp_path / STATION_SNAPSHOTS
    stations.parent.mkdir(parents=True)
    stations.write_text(
        "snapshot_month,portal_modified_date,station_no,latitude,longitude\n"
        "2024-06,2024-07-12,001,37.5,127\n"
        "2024-06,2024-07-12,002,37.5005,127\n"
        "2024-06,2024-07-12,003,37.51,127\n"
        "2024-06,2024-07-12,004,,\n"
        "2024-12,2025-01-01,005,37.52,127\n",
        encoding="utf-8",
    )
    (tmp_path / STATION_CAPACITY).write_text(
        "snapshot_month,portal_modified_date,station_no,rack_count\n"
        "2024-06,2024-07-12,1,2\n"
        "2024-06,2024-07-12,2,2\n"
        "2024-06,2024-07-12,3,3\n"
        "2024-06,2024-07-13,4,4\n",
        encoding="utf-8",
    )
    inventory = tmp_path / INVENTORY / "2025-01.parquet"
    inventory.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "station_no": ["1", "2", "1", "3"],
            "stock_count": [3, 0, 100, 1],
            "observed_at_kst": pd.to_datetime(
                ["2025-01-01 00:00"] * 2 + ["2025-01-01 01:00"] * 2
            ),
        }
    ).to_parquet(inventory)
    slots = tmp_path / "processed/bike/seoul/rental_10min/2024-12.parquet"
    slots.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "station_no": ["001"] * 6 + ["2"],
            "bucket_start_kst": list(
                pd.date_range("2024-12-31 23:00", periods=6, freq="10min")
            )
            + [pd.Timestamp("2024-12-31 23:50")],
            "rental_count": [1] * 6 + [0],
            "return_count": [2] * 6 + [1],
        }
    ).to_parquet(slots)
    header = "대여일시,대여 대여소번호,반납일시,반납 대여소번호,자전거번호\n"
    carry = "2024-12-31 23:55:00,1,2025-01-01 00:00:00,2,X\n"
    for month, rows in [
        ("2412", carry),
        (
            "2501",
            carry + "2025-01-01 00:00:00,2,2025-01-01 00:04:00,1,Y\n"
            "2025-01-01 00:01:00,77,2025-01-01 00:05:00,2,Z\n"
            "2025-01-01 00:03:00,3,2025-01-01 00:06:00,1,A\n"
            "2025-01-01 00:12:00,1,2025-01-01 00:13:00,,B\n",
        ),
    ]:
        path = tmp_path / HISTORY / f"20{month[:2]}" / f"서울_{month}.csv"
        path.parent.mkdir(parents=True)
        path.write_text(header + rows, encoding="utf-8")
    return tmp_path


@pytest.mark.parametrize("regional", [False, True])
def test_benchmark_cli_report_and_cache(drive, monkeypatch, regional):
    monkeypatch.chdir(drive)
    path = drive / RENTAL_PROFILE.format(month="2025-01")
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = pa.table(
        {
            "station_no": ["1"] * 6,
            "weekday": [3] * 6,
            "slot_10min": list(range(6)),
            "sample_count": [1] * 6,
            "avg_rental_10min": [0.0] * 6,
            "avg_return_10min": [1.0] * 6,
        }
    )
    info = {"start": "2024-12-01", "end_exclusive": "2025-01-01", "basis": "recorded"}
    pq.write_table(
        profile.replace_schema_metadata({"rental_profile": json.dumps(info)}), path
    )
    if regional:
        migrated = drive / "migrated"
        for kind in ("raw", "processed"):
            shutil.copytree(
                drive / kind / "bike/seoul", migrated / "regions/seoul" / kind / "bike"
            )
        drive = migrated
    datasets = (drive / "regions/seoul" if regional else drive) / "training_sets"
    datasets.mkdir(parents=True)
    assert get_region("seoul").inputs().datasets(drive) == datasets
    output = drive / "result.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark",
            "--ortools",
            "--date",
            str(DAY),
            "--drive-root",
            str(drive),
            "--cache-dir",
            str(drive / "cache"),
            "--mock-centers",
            "2",
            "--output",
            str(output),
        ],
    )
    main()
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["inputs"]["missing_inventory_rate"] == 1 / 3
    assert report["inputs"]["excluded_trip_rate"] == 2 / 5
    assert (
        report["cost"]["cache_initially_empty"]
        and report["cost"]["process_peak_bytes"] > 0
    )
    assert report["scenarios"]["no_truck"]["trucks"] == 0
    assert report["scenarios"]["mock_dispatch"]["trucks"] == 2
    routed = report["scenarios"]["ortools"]
    assert routed["steps"] == 144 and len(routed["centers"]) == 288
    assert routed["balance_error"] == 0 and routed["trucks"] == 2
    assert routed["settings"]["distance_factor"] == 1.3
    assert report["hourly_60m"]["common_samples"] == 1
    assert report["hourly_60m"]["metrics"]["historical_average"]["mae"] == 91
    with pytest.raises(SystemExit):
        main()


def test_hourly_targets_include_next_month_midnight_and_reject_duplicates(drive):
    day = DAY - timedelta(days=1)
    midnight = pd.Timestamp("2025-01-01", tz=KST)
    assert load_hourly_inventory(drive, day) == {midnight: {"1": 3, "2": 0}}
    path = drive / INVENTORY / "2025-01.parquet"
    rows = pd.read_parquet(path)
    pd.concat([rows, rows.iloc[:1].assign(station_no="001")]).to_parquet(path)
    with pytest.raises(ValueError, match="중복"):
        load_hourly_inventory(drive, day)


def test_seoul_full_join_as_of_midnight_and_previous_month(drive):
    inputs = load_seoul_day(drive, DAY, drive / "cache")
    assert inputs.basis_month == "2024-06"
    stations = inputs.initial.by_station
    assert set(stations) == {"1", "2", "3", "4"}
    assert stations["1"].inventory == 3 and stations["2"].inventory == 0
    assert stations["3"].inventory is None
    assert not stations["4"].operating
    assert inputs.issues["invalid_capacity"] == ("4",)
    assert inputs.issues["over_capacity"] == ("1",)
    assert inputs.issues["missing_coordinates"] == ("4",)
    assert stations["1"].recent_60m == Usage(6, 12)
    assert stations["1"].recent_30m == Usage(3, 6)
    assert stations["2"].recent_10m == Usage(0, 1)
    assert stations["2"].recent_30m == Usage()
    assert len(inputs.carry_in) == 1 and len(inputs.trips) == 2
    assert inputs.excluded == {"invalid_trip": 1, "unregistered": 1}
    from ai_backend.rebalancing.evaluation.preflight import coverage

    report = coverage(inputs, "seoul")
    # 초과 거치와 0대 모두 실측이다. 이월과 오류는 빼고 매핑 누락만 분모에 포함한다.
    assert report["measured"]["stations"] == {"count": 2, "total": 4, "rate": 0.5}
    assert report["measured"]["trips"] == {"count": 1, "total": 3, "rate": 1 / 3}
    assert report["previous_hour"]["count"] == report["unmapped"] == 1
    assert report["unjudgeable"]["count"] == 2
    assert inputs.affected_trips == 1
    assert inputs.summary()["initialized"] == 2
    assert inputs.missing_history_months == ("2025-02",)
    engine = inputs.engine()
    assert engine.balance.total == 4
    result = engine.step()
    assert result.balance.total == 4 and result.balance.incoming == 0
    assert inputs.return_limit is ReturnLimit.UNLIMITED
    assert not any(e.retry for e in result.events)
    assert result.snapshot.by_station["1"].inventory == 4
    assert result.snapshot.by_station["1"].recent_30m == Usage(2, 5)
    assert result.snapshot.by_station["1"].recent_60m == Usage(5, 11)
    assert result.snapshot.neighbor_10m["1"] == Usage(1, 1)
    assert inputs.engine(radius_m=0).snapshot.neighbor_10m["1"] == Usage(0, 1)
    assert not inputs.engine(neighbor_radius_m=0).snapshot.neighbor_10m


def test_return_limit_comparison_uses_same_inputs_without_forecasts(drive, monkeypatch):
    monkeypatch.chdir(drive)
    output = drive / "limits.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark",
            "--compare-return-limits",
            "--drive-root",
            str(drive),
            "--date",
            str(DAY),
            "--output",
            str(output),
        ],
    )
    main()
    rows = json.loads(output.read_text(encoding="utf-8"))["scenarios"]
    assert set(rows) == {"100%", "150%", "200%", "unlimited"}
    for limit, row in rows.items():
        assert row["steps"] == 144 and row["balance_error"] == 0
        assert row["return_capacity"]["limit"] == limit
        assert row["initial"] == rows["100%"]["initial"]
        assert row["trucks"] == row["mileage"]["approved_points"] == 0
    assert rows["100%"]["retry"]["attempts"] == 1
    assert rows["150%"]["first_return"]["failures"] == 1
    for limit in ("200%", "unlimited"):
        assert rows[limit]["first_return"]["failures"] == 0
        assert rows[limit]["return_capacity"]["first_above_racks"] == 1
        assert rows[limit]["return_capacity"]["over_rack_station_slots"] == 144
        assert rows[limit]["return_capacity"]["excess_bike_slots"] == 287


def test_explicit_external_and_optional_center_state(drive):
    inputs = load_seoul_day(
        drive,
        DAY,
        drive / "cache",
        centers=[CenterState("east", 1, 1, 0, 10, 3, 0)],
        assignments={"001": "east"},
        external_stations={"77"},
        closed_stations={"003"},
    )
    assert "unregistered" not in inputs.excluded
    assert inputs.initial.by_station["1"].center_id == "east"
    assert not inputs.initial.by_station["3"].operating
    result = inputs.engine().step()
    assert result.balance.incoming == 1
    assert result.balance.total == 9


def test_duplicate_station_ids_and_assignments_rejected(drive):
    with pytest.raises(ValueError, match="담당 센터"):
        load_seoul_day(drive, DAY, drive / "cache", assignments={"1": "a", "001": "b"})
    with (drive / STATION_SNAPSHOTS).open("a", encoding="utf-8") as f:
        f.write("2024-06,2024-07-12,1,37,127\n")
    with pytest.raises(ValueError, match="기준판 대여소 번호 중복"):
        load_seoul_day(drive, DAY, drive / "cache")


def test_alternatives_ordered_by_distance_then_id():
    locations = {"1": (37, 127), "3": (37, 127), "2": (37, 127), "4": (37.6, 127)}
    options = return_options(locations, 300)
    assert [o.station_no for o in options["1"]] == ["2", "3"]
    assert options["1"][0].delay == timedelta(seconds=1)
    assert not return_options(locations, 0)


@pytest.mark.parametrize(
    "flag", ["", "--ortools", "--compare-return-limits", "--compare-policies"]
)
def test_benchmark_protects_final_dates_before_read(tmp_path, monkeypatch, flag):
    from ai_backend.rebalancing.evaluation import holdout

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["benchmark", "--drive-root", str(tmp_path), "--date", str(DAY)]
        + ([flag] if flag else []),
    )
    claims = holdout._claims()
    claims.mkdir(parents=True)
    lock = claims / f"{DAY}.lock"
    lock.touch()
    with pytest.raises(ValueError, match="최종 시험"):
        main()
    assert not (claims / "usage.json").exists()

    lock.unlink()

    def stop(*args, **kwargs):
        assert str(DAY) in holdout._usage(claims)
        raise RuntimeError("loader called")

    monkeypatch.setattr("ai_backend.rebalancing.adapters.seoul.load_seoul_day", stop)
    with pytest.raises(RuntimeError, match="loader called"):
        main()
