"""월 경계와 자료 공백에서 모델 C 정답을 예측 구간별로 검증한다."""

import json
from datetime import date, datetime, timedelta

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ai_backend.features.build_monthly_dataset import build_monthly_dataset
from ai_backend.features.monthly_quality import inspect_quality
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


def test_complete_120m_rows_across_batches(tmp_path, monkeypatch):
    monkeypatch.setenv("MODUTA_STATION_BATCH_SIZE", "1")
    keys = [{"station_no": number, "prediction_at_kst": START} for number in ("1", "2", "3", "4")]
    features = save(tmp_path / "features.parquet", keys)
    rows = [{**key, **dict.fromkeys(FULL.target_columns, 0)} for key in keys[:3]]
    # 네 번째 대여소는 정답과 매칭되는 행이 없는 빈 배치다.
    rows[1][FULL.target_columns[-1]] = None
    targets = save(tmp_path / "targets.parquet", rows)
    with duckdb.connect() as db:
        report = inspect_quality(
            db, features, targets, date(2024, 12, 31), date(2025, 1, 1), horizon=FULL
        )
    assert report["feature_rows"] == 4
    assert report["complete_120m_rows"] == 2
    assert report["matched_target_rows"] == 3
    assert [entry["count"] for entry in report["target_coverage"].values()] == [3] * 5 + [2]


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


@pytest.mark.parametrize("minutes", [30, 60, 120])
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
    assert read_at(target, START) == (3, 33, 12, 24, 51, 21)[: horizon.model_count]
    assert max(pq.read_table(target)["prediction_at_kst"].to_pylist()) == START


@pytest.mark.parametrize("zero", [None, "estimated_zero", "confirmed_zero"])
@pytest.mark.parametrize("gap", [6, 7, 8, 9, 10, 11])
def test_missing_slot_only_affects_its_interval(tmp_path, zero, gap):
    at = datetime(2024, 12, 1)
    counts = save(
        tmp_path / "2024-12.parquet",
        [bucket(at + i * STEP, i) for i in range(12) if i != gap],
    )
    statuses = ()
    if zero:
        statuses = (
            save(
                tmp_path / "status.parquet",
                [
                    {
                        "station_no": "1",
                        "bucket_start_kst": at + gap * STEP,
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
    third = (51 - gap, 21 - (12 - gap)) if zero else (None, None)
    assert read_at(out, at) == (3, 33, 12, 24, *third)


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
    # 다음 달 첫 50분에는 관측이 없어도 00:50~01:50은 세 번째 구간의 실적이다.
    save(
        drive / RENTAL_COUNTS / "2025-01.parquet",
        [bucket(START + i * STEP, i) for i in range(6, 12)],
    )
    build_monthly_dataset(drive, out, "2024-12", ())
    old = out / "features-base/2024-12/targets.parquet"
    before = old.read_bytes()
    build_monthly_dataset(drive, out, "2024-12", (), horizon=FULL)
    assert old.read_bytes() == before
    folder = out / "horizon-120m-v2/features-base/2024-12"
    assert read_at(folder / "targets.parquet", START) == (None,) * 4 + (51, 21)
    report = json.loads((folder / "quality.json").read_text(encoding="utf-8"))
    assert tuple(report["target_coverage"]) == FULL.target_columns
    assert report["target_coverage"]["target_return_60_120"]["count"] > 0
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
    assert read_at(target, end - 12 * STEP) == (3, 33, 12, 24, 51, 21)
    assert read_at(target, end - 11 * STEP)[-2:] == (
        (46, 26) if carry else (None, None)
    )
    if carry:
        assert read_at(target, end - STEP)[-2:] == (51, 21)
    assert (following.name in report["sources"]) == carry
    assert report["all_intervals"] == (12 if carry else 1)
    assert tuple(report["targets"]) == FULL.target_columns
    if coverage:
        assert (
            sum(row["valid_third"] for row in coverage)
            == report["targets"]["target_rental_60_120"]["valid"]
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
    assert read_at(out, at) == (0, 12, 0, 0, None, None)


@pytest.mark.parametrize("basis", ["recorded", "estimated", "evidence"])
def test_station_batches_keep_all_target_intervals(tmp_path, monkeypatch, basis):
    stations = ["1", "10", "2"]
    records = [
        bucket(START + i * STEP, i, station)
        for station in stations
        for i in range(12)
        if not (station == "2" and (basis == "evidence" or i == 7))
    ]
    counts = tuple(
        save(
            tmp_path / f"{month}.parquet",
            [
                row
                for row in records
                if row["bucket_start_kst"].strftime("%Y-%m") == month
            ],
        )
        for month in ("2024-12", "2025-01")
    )
    options = {}
    if basis == "estimated":
        options["status_files"] = (
            save(
                tmp_path / "status.parquet",
                [
                    {
                        "station_no": "2",
                        "bucket_start_kst": START + 7 * STEP,
                        "usage_status": "estimated_zero",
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
    elif basis == "evidence":
        period = {"start_kst": START, "end_kst": START + 12 * STEP}
        options["evidence"] = (
            save(
                tmp_path / "operation.parquet",
                [dict(station_no=s, **period) for s in stations],
            ),
            save(tmp_path / "coverage.parquet", [period]),
        )
    results = []
    for size in (100, 1):
        monkeypatch.setenv("MODUTA_STATION_BATCH_SIZE", str(size))
        path = tmp_path / f"{size}.parquet"
        events = []
        with duckdb.connect() as db:
            write_targets(
                db,
                counts,
                date(2024, 12, 1),
                date(2025, 1, 1),
                path,
                horizon=FULL,
                batch_progress=events.append,
                **options,
            )
        results.append(pq.read_table(path))
    assert results[0].equals(results[1])
    assert [event.completed for event in events] == [0, 1, 2, 3]
    last = [row for row in results[1].to_pylist() if row["prediction_at_kst"] == START]
    assert [row["station_no"] for row in last] == stations
    expected = {"recorded": None, "estimated": 44, "evidence": 0}
    assert last[-1][FULL.target_columns[4]] == expected[basis]
