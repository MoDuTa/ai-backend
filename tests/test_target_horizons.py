"""월 경계와 자료 공백에서 모델 C 정답을 30분 구간별로 검증한다."""

import json
from datetime import date, datetime, timedelta

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ai_backend.features.build_monthly_dataset import build_monthly_dataset
from ai_backend.features.registry import RENTAL_COUNTS, STATION_SNAPSHOTS
from ai_backend.preprocessing.daejeon_targets import build_month
from ai_backend.training.build_targets import write_targets
from ai_backend.training.prediction_horizons import PredictionHorizon

STEP = timedelta(minutes=10)
START = datetime(2024, 12, 31, 23, 50)
FULL = PredictionHorizon(120)


def save(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(records), path)
    return path


def bucket(at, i, station="1"):
    return {
        "station_no": station,
        "bucket_start_kst": at,
        "rental_count": i,
        "return_count": 12 - i,
    }


def read_at(path, at):
    rows = pq.read_table(path, filters=[("prediction_at_kst", "=", at)]).to_pylist()
    assert len(rows) == 1
    return tuple(rows[0][key] for key in rows[0] if key.startswith("target_"))


@pytest.mark.parametrize("minutes", [30, 60, 90, 120])
@pytest.mark.parametrize("confirmed", [False, True])
def test_seoul_last_slot_intervals_do_not_overlap(tmp_path, minutes, confirmed):
    horizon = PredictionHorizon(minutes)
    first = save(tmp_path / "2024-12.parquet", [bucket(START, 0)])
    following = save(
        tmp_path / "2025-01.parquet",
        [bucket(START + i * STEP, i) for i in range(1, 13)],
    )
    period = {"start_kst": START, "end_kst": START + 13 * STEP}
    evidence = (
        (
            save(tmp_path / "operation.parquet", [dict(station_no="1", **period)]),
            save(tmp_path / "coverage.parquet", [period]),
        )
        if confirmed
        else ()
    )
    target = tmp_path / "targets.parquet"
    with duckdb.connect() as db:
        write_targets(
            db,
            (first, following),
            date(2024, 12, 1),
            date(2025, 1, 1),
            target,
            evidence=evidence,
            horizon=horizon,
        )
    assert pq.read_schema(target).names == [
        "station_no",
        "prediction_at_kst",
        *horizon.target_columns,
    ]
    # 23:50~00:20에는 0,1,2번 칸만 들어가며 01:50의 12번 칸은 제외한다.
    assert (
        read_at(target, START) == (3, 33, 12, 24, 21, 15, 30, 6)[: horizon.model_count]
    )
    assert max(pq.read_table(target)["prediction_at_kst"].to_pylist()) == START


@pytest.mark.parametrize("zero", [None, "estimated_zero", "confirmed_zero"])
def test_missing_slot_only_affects_its_interval(tmp_path, zero):
    at = datetime(2024, 12, 1)
    counts = save(
        tmp_path / "2024-12.parquet",
        [bucket(at + i * STEP, i) for i in range(12) if i != 7],
    )
    statuses = ()
    if zero:
        statuses = (
            save(
                tmp_path / "status.parquet",
                [
                    {
                        "station_no": "1",
                        "bucket_start_kst": at + 7 * STEP,
                        "usage_status": zero,
                        "experiment_rental_count": 0,
                        "experiment_return_count": 0,
                        "inventory_pair": True,
                        "city_hour_ok": True,
                        "station_bracketed": True,
                        "net_matches": True,
                    }
                ],
            ),
        )
    out = tmp_path / "targets.parquet"
    with duckdb.connect() as db:
        write_targets(
            db,
            (counts,),
            at.date(),
            date(2025, 1, 1),
            out,
            status_files=statuses,
            horizon=FULL,
        )
    third = (14, 10) if zero else (None, None)
    assert read_at(out, at) == (3, 33, 12, 24, *third, 30, 6)


def test_seoul_monthly_discovers_late_next_month_buckets_and_keeps_default(tmp_path):
    drive, out = tmp_path / "drive", tmp_path / "out"
    snapshot = drive / STATION_SNAPSHOTS
    snapshot.parent.mkdir(parents=True)
    snapshot.write_text(
        "snapshot_month,portal_modified_date,station_no,nx,ny\n2024-11,2024-11-30,001,60,127\n",
        encoding="utf-8",
    )
    save(
        drive / RENTAL_COUNTS / "2024-12.parquet",
        [bucket(START - (3 - i) * STEP, i) for i in range(3)],
    )
    # 다음 달 첫 50분에는 관측이 없어도 01:20~01:50은 네 번째 구간의 실적이다.
    save(
        drive / RENTAL_COUNTS / "2025-01.parquet",
        [bucket(START + i * STEP, i) for i in range(9, 12)],
    )
    build_monthly_dataset(drive, out, "2024-12", ())
    old = out / "features-base/2024-12/targets.parquet"
    before = old.read_bytes()
    build_monthly_dataset(drive, out, "2024-12", (), horizon=FULL)
    assert old.read_bytes() == before
    folder = out / "horizon-120m/features-base/2024-12"
    assert read_at(folder / "targets.parquet", START) == (None,) * 6 + (30, 6)
    report = json.loads((folder / "quality.json").read_text(encoding="utf-8"))
    assert tuple(report["target_coverage"]) == FULL.target_columns
    assert report["target_coverage"]["target_return_90_120"]["count"] > 0
    assert (
        json.loads((folder / "manifest.json").read_text(encoding="utf-8"))[
            "max_minutes"
        ]
        == 120
    )


@pytest.mark.parametrize(
    "month,carry",
    [("2025-05", True), ("2025-06", False), ("2025-12", False), ("2026-06", False)],
)
def test_daejeon_late_labels_stay_inside_split(tmp_path, month, carry):
    end = (datetime.fromisoformat(month + "-01") + timedelta(days=32)).replace(day=1)
    current = save(
        tmp_path / f"{month}.parquet",
        [bucket(end + (i - 12) * STEP, i, "ST0003") for i in range(12)],
    )
    following = save(
        tmp_path / f"{end:%Y-%m}.parquet",
        [bucket(end + i * STEP, i + 1, "ST0003") for i in range(11)],
    )
    folder = tmp_path / "out"
    with duckdb.connect() as db:
        db.execute("CREATE TABLE gaps(lo TIMESTAMP,hi TIMESTAMP)")
        meta = {path.stem: {"sha256": "sample"} for path in (current, following)}
        report, coverage = build_month(
            db, month, current, following, None, folder, meta, horizon=FULL
        )
    target = folder / "targets.parquet"
    assert read_at(target, end - 12 * STEP) == (3, 33, 12, 24, 21, 15, 30, 6)
    assert read_at(target, end - 11 * STEP)[-2:] == (
        (22, 14) if carry else (None, None)
    )
    if carry:
        assert read_at(target, end - STEP)[-2:] == (30, 6)
    assert (following.name in report["sources"]) == carry
    assert report["all_intervals"] == (12 if carry else 1)
    assert tuple(report["targets"]) == FULL.target_columns
    if coverage:
        assert (
            sum(row["valid_fourth"] for row in coverage)
            == report["targets"]["target_rental_90_120"]["valid"]
        )


def test_confirmed_window_does_not_fill_missing_coverage(tmp_path):
    at = datetime(2024, 12, 1)
    path = save(tmp_path / "2024-12.parquet", [bucket(at, 0)])
    period = {"start_kst": at, "end_kst": at + 12 * STEP}
    # 운영은 두 시간 내내 확인되지만 수집은 01:10~01:20만 확인되지 않는다.
    evidence = (
        save(tmp_path / "operation.parquet", [{"station_no": "1", **period}]),
        save(
            tmp_path / "coverage.parquet",
            [
                {**period, "end_kst": at + 7 * STEP},
                {**period, "start_kst": at + 8 * STEP},
            ],
        ),
    )
    out = tmp_path / "targets.parquet"
    with duckdb.connect() as db:
        write_targets(
            db,
            (path,),
            at.date(),
            date(2025, 1, 1),
            out,
            evidence=evidence,
            horizon=FULL,
        )
    assert read_at(out, at) == (0, 12, 0, 0, None, None, 0, 0)
