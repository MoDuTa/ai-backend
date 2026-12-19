"""기존 월별 피처와 정답을 보존한 채 예측 구간을 늘리는 회귀 테스트."""

import json
import sys
from datetime import datetime, timedelta

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ai_backend.features import upgrade_targets as upgrade
from ai_backend.features.build_monthly_dataset import build_monthly_dataset
from ai_backend.features.data_versions import checksum, dataset_checksum
from ai_backend.features.registry import (
    RENTAL_COUNTS,
    STATION_SNAPSHOTS,
    TARGET_EVIDENCE_FILES,
)
from ai_backend.preprocessing import daejeon_targets
from ai_backend.training.build_targets import RECORDED_TARGET_BASIS
from ai_backend.training.prediction_horizons import PredictionHorizon

MONTH = "2024-12"
END = datetime(2025, 1, 1)
STEP = timedelta(minutes=10)


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path


def save(path, info):
    path.write_text(json.dumps(info), encoding="utf-8")


def read(path):
    return json.loads(path.read_bytes())


def buckets(station, start, size):
    return [
        {
            "station_no": station,
            "bucket_start_kst": start + i * STEP,
            "rental_count": i + 1,
            "return_count": 0,
        }
        for i in range(size)
    ]


def evidence(drive):
    op, coverage = (drive / name for name in TARGET_EVIDENCE_FILES)
    period = {"start_kst": END - 6 * STEP, "end_kst": END + 12 * STEP}
    write(op, [{"station_no": "1", **period}])
    write(coverage, [period])
    return op


def seoul(tmp_path, confirmed=False):
    drive = tmp_path / "drive"
    snapshot = drive / STATION_SNAPSHOTS
    snapshot.parent.mkdir(parents=True)
    snapshot.write_text(
        "snapshot_month,portal_modified_date,station_no,nx,ny\n2024-11,2024-11-30,001,60,127\n",
        encoding="utf-8",
    )
    write(drive / RENTAL_COUNTS / "2024-12.parquet", buckets("1", END - 6 * STEP, 6))
    write(drive / RENTAL_COUNTS / "2025-01.parquet", buckets("1", END + 5 * STEP, 6))
    if confirmed:
        evidence(drive)
    out = tmp_path / "sets"
    build_monthly_dataset(drive, out, MONTH, ())
    source = out / "features-base" / MONTH
    # 1단계 이전에 생성된 manifest와 같은 형태로도 확장할 수 있어야 한다.
    info = read(source / "manifest.json")
    del info["max_minutes"], info["target_columns"]
    save(source / "manifest.json", info)
    return drive, source, out


@pytest.mark.parametrize("confirmed", [False, True])
def test_upgrade_uses_only_target_inputs_and_preserves_parent(tmp_path, confirmed):
    drive, source, out = seoul(tmp_path, confirmed)
    parent = read(source / "manifest.json")
    before = {p.name: checksum(p) for p in source.iterdir()}
    (drive / STATION_SNAPSHOTS).unlink()
    if not confirmed:
        # 뒤늦게 운영·수집 근거가 생겨도 기존 기록 기준은 유지한다.
        evidence(drive)
    folder = upgrade.upgrade_targets(drive, source, out)
    assert folder == out / "horizon-120m-v2/features-base" / MONTH
    assert {p.name: checksum(p) for p in source.iterdir()} == before
    assert checksum(folder / "features.parquet") == before["features.parquet"]
    assert not (source / "features.parquet").samefile(folder / "features.parquet")
    info = read(folder / "manifest.json")
    quality = read(folder / "quality.json")
    assert info["target_upgrade"]["parent_dataset_id"] == parent["dataset_id"]
    assert info["target_basis"] == parent["target_basis"]
    assert (
        info["dataset_id"]
        == quality["dataset_id"]
        == dataset_checksum((folder / "features.parquet", folder / "targets.parquet"))
    )
    assert info["dataset_id"] != parent["dataset_id"]
    assert (
        f"{RENTAL_COUNTS}/2025-01.parquet" in info["target_upgrade"]["target_sources"]
    )
    assert tuple(quality["target_coverage"]) == PredictionHorizon(120).target_columns
    row = pq.read_table(
        folder / "targets.parquet", filters=[("prediction_at_kst", "=", END - STEP)]
    ).to_pylist()[0]
    assert row["target_rental_60_120"] == 21
    assert row["target_rental_30_60"] == (0 if confirmed else None)
    with pytest.raises(FileExistsError):
        upgrade.upgrade_targets(drive, source, out)


@pytest.mark.parametrize(
    "issue", ["parent", "counts", "basis", "overlap", "during_write"]
)
def test_drift_never_leaves_a_published_month(tmp_path, monkeypatch, issue):
    drive, source, out = seoul(tmp_path, issue == "basis")
    if issue == "parent":
        info = read(source / "manifest.json")
        info["dataset_id"] = "0" * 64
        save(source / "manifest.json", info)
        match = "체크섬"
    if issue == "counts":
        write(
            drive / RENTAL_COUNTS / "2024-12.parquet", buckets("1", END - 6 * STEP, 5)
        )
        match = "입력 버전"
    if issue == "basis":
        (drive / TARGET_EVIDENCE_FILES[0]).unlink()
        match = "운영·수집"
    if issue == "overlap":
        # 새로 확보한 다음 달 파일로 과거에 결측인 60분 정답까지 달라지는 경우.
        write(drive / RENTAL_COUNTS / "2025-01.parquet", buckets("1", END, 11))
        match = "60분 정답"
    if issue == "during_write":
        checked = upgrade.inspect_quality

        def change(*args, **kwargs):
            report = checked(*args, **kwargs)
            path = source / "manifest.json"
            path.write_bytes(path.read_bytes() + b" ")
            return report

        monkeypatch.setattr(upgrade, "inspect_quality", change)
        match = "확장 중"
    with pytest.raises(ValueError, match=match):
        upgrade.upgrade_targets(drive, source, out)
    assert not (out / "horizon-120m-v2/features-base" / MONTH).exists()
    assert not list(out.rglob(".upgrade-*"))


def test_restricted_parent_stays_private(tmp_path):
    drive, source, out = seoul(tmp_path)
    source = source.parent.rename(out / "features-elevation") / MONTH
    with pytest.raises(ValueError, match="로컬 전용"):
        upgrade.upgrade_targets(drive, source, drive / "training_sets")
    assert not (drive / "training_sets").exists()
    result = upgrade.upgrade_targets(drive, source, out, horizon=PredictionHorizon(120))
    info = read(result / "manifest.json")
    assert info["local_only"] and info["max_minutes"] == 120
    assert len(info["target_columns"]) == 6


def test_daejeon_upgrade_uses_split_checked_targets(tmp_path):
    drive = tmp_path / "drive"
    trips = tmp_path / "trips"
    path = write(trips / f"{MONTH}.parquet", buckets("ST0003", END - 12 * STEP, 12))
    save(
        trips / "manifest.json",
        {
            "region": "daejeon",
            "range": [MONTH, MONTH],
            "excluded_if_either_station": list(daejeon_targets.INTERNAL),
            "outputs": {MONTH: {"sha256": checksum(path), "rows": 12}},
            "citywide_no_rentals_12h_kst_half_open": [],
        },
    )
    old = daejeon_targets.run(trips, tmp_path / "features-base")
    source = tmp_path / "features-base" / MONTH
    prior = (
        drive
        / "regions/daejeon/processed/bike/targets/model_c_recorded_v1"
        / MONTH
        / "manifest.json"
    )
    prior.parent.mkdir(parents=True)
    save(prior, read(source / "manifest.json"))
    features = write(
        source / "features.parquet",
        [{"station_no": "ST0003", "prediction_at_kst": END - 12 * STEP, "weekday": 2}],
    )
    save(
        source / "manifest.json",
        {
            "region": "daejeon",
            "target_horizon_minutes": 60,
            "target_windows": ["0_30", "30_60"],
            "source_versions": [
                {"path": prior.relative_to(drive).as_posix(), "sha256": checksum(prior)}
            ],
            "month": MONTH,
            "target_basis": RECORDED_TARGET_BASIS,
            "dataset_id": dataset_checksum((features, source / "targets.parquet")),
        },
    )
    root = drive / "regions/daejeon/processed/bike/targets/model_c_recorded_v1_120m-v2"
    daejeon_targets.run(trips, root, max_minutes=120)
    result = upgrade.upgrade_targets(drive, source, tmp_path / "sets")
    assert (
        result.relative_to(tmp_path / "sets").as_posix()
        == f"horizon-120m-v2/regions/daejeon/features-base/{MONTH}"
    )
    assert checksum(result / "targets.parquet") == checksum(
        root / MONTH / "targets.parquet"
    )
    upgraded = read(result / "manifest.json")
    assert upgraded["target_horizon_minutes"] == 120
    assert upgraded["target_windows"] == ["0_30", "30_60", "60_120"]
    assert checksum(source / "targets.parquet") == old["outputs"][MONTH]["sha256"]
    meta = root / MONTH / "manifest.json"
    actual = read(meta)
    save(meta, {**actual, "sources": {path.name: "different"}})
    with pytest.raises(ValueError, match="실적 판본"):
        upgrade.upgrade_targets(drive, source, tmp_path / "other")
    save(meta, {**actual, "split": "validation"})
    with pytest.raises(ValueError, match="기간 분할"):
        upgrade.upgrade_targets(drive, source, tmp_path / "other")


def test_cli_produces_distinct_months_from_one_profile(tmp_path, monkeypatch):
    drive, source, out = seoul(tmp_path)
    build_monthly_dataset(drive, out, "2025-01", ())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "upgrade_targets",
            "--drive-root",
            str(drive),
            "--source-dir",
            str(source),
            str(source.parent / "2025-01"),
            "--output-dir",
            str(out),
            "--max-minutes",
            "120",
        ],
    )
    upgrade.main()
    for month in (MONTH, "2025-01"):
        folder = out / "horizon-120m-v2/features-base" / month
        assert read(folder / "manifest.json")["month"] == month
        assert checksum(folder / "features.parquet") == checksum(
            source.parent / month / "features.parquet"
        )


@pytest.mark.parametrize("copied_location", [True, False])
def test_upgrade_refreshes_only_reread_locations_after_rollback(tmp_path, copied_location):
    drive, source, out = seoul(tmp_path)
    parent = read(source / "manifest.json")
    rental = f"{RENTAL_COUNTS}/{MONTH}.parquet"
    old = "processed/bike/seoul/"
    new = "regions/seoul/processed/bike/"
    keep = {STATION_SNAPSHOTS: STATION_SNAPSHOTS.replace(old, new)} if copied_location else {}
    parent["source_locations"] = {**keep, rental: rental.replace(old, new)}
    save(source / "manifest.json", parent)

    folder = upgrade.upgrade_targets(drive, source, out)
    assert read(folder / "manifest.json").get("source_locations", {}) == keep
    assert read(source / "manifest.json") == parent
