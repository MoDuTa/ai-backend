import json

import duckdb
import pandas as pd
import pytest

from ai_backend.features.data_versions import checksum
from ai_backend.preprocessing.daejeon_dc import validate_history
from ai_backend.preprocessing.daejeon_demand_hourly import HOURLY_SQL, run


def slots(hours=4):
    times = pd.date_range("2024-02-01", periods=hours * 6, freq="10min")
    frame = pd.DataFrame({"station_no": "ST0003", "bucket_start_kst": times})
    for v in ("v3", "v4"):
        frame[f"status_{v}"] = "unknown"
        frame[f"rental_count_{v}"] = pd.array([None] * len(times), dtype="Int32")
        frame[f"return_count_{v}"] = pd.array([None] * len(times), dtype="Int32")
        cols = [f"status_{v}", f"rental_count_{v}", f"return_count_{v}"]
        frame.loc[:5, cols] = ["observed", 1, 0]
        frame.loc[6, cols] = ["observed", 0, 2]
        frame.loc[7 : 11 if v == "v3" else 10, cols] = ["estimated_zero", 0, 0]
        frame.loc[12:17, cols] = ["estimated_zero", 0, 0]
        frame.loc[18, cols] = ["observed", 2, 1]
    return frame


def test_same_hour_keys_zero_and_partial_counts(tmp_path):
    path = tmp_path / "slots.parquet"
    slots().sample(frac=1, random_state=5).to_parquet(path, index=False)
    with duckdb.connect() as db:
        result = db.sql(HOURLY_SQL, params=[str(path)]).df()
    assert result.hour_start_kst.dt.hour.tolist() == [0, 1, 2, 3]
    assert result.recorded_slots.tolist() == [6, 1, 0, 1]
    for version in ("v0", "v3", "v4"):
        assert result[f"rental_count_{version}"][0] == 6
        assert result[f"return_count_{version}"][0] == 0
        assert pd.isna(result[f"rental_count_{version}"][3])
        assert pd.isna(result[f"return_count_{version}"][3])
    assert result.return_count_v3[1] == 2 and result.rental_count_v3[1] == 0
    assert result.unknown_slots_v4[1] == 1 and pd.isna(result.return_count_v4[1])
    assert pd.isna(result.return_count_v0[1])
    assert result.estimated_zero_slots_v4[2] == 6
    assert result.return_count_v4[2] == result.rental_count_v4[2] == 0
    assert pd.isna(result.rental_count_v0[2])


@pytest.mark.parametrize(
    "error", ["duplicate", "missing", "minute", "count", "unknown"]
)
def test_invalid_slot_is_not_silently_dropped(tmp_path, error):
    frame = slots()
    if error == "duplicate":
        frame.loc[1, "bucket_start_kst"] = frame.loc[0, "bucket_start_kst"]
    elif error == "missing":
        frame = frame.drop(index=1)
    elif error == "minute":
        frame.loc[1, "bucket_start_kst"] += pd.Timedelta(minutes=1)
    elif error == "count":
        frame.loc[2, "return_count_v4"] = 1
    else:
        frame.loc[19, "rental_count_v3"] = 0
    path = tmp_path / "bad.parquet"
    frame.to_parquet(path, index=False)
    with duckdb.connect() as db, pytest.raises(duckdb.Error, match="10분"):
        db.sql(HOURLY_SQL, params=[str(path)]).fetchall()


def test_monthly_manifest_and_stage_three_check(tmp_path):
    source = tmp_path / "2024-02.parquet"
    frame = slots(29 * 24)
    frame.to_parquet(source, index=False)
    comparison = tmp_path / "comparison.csv"
    comparison.write_text(
        "month,version,complete_hours\n2024-02,V0,1\n2024-02,V3,3\n2024-02,V4,2\n",
        encoding="utf8",
    )
    entry = {
        "sha256": checksum(source),
        "cutoff_exclusive_kst": "2024-03-01T00:00:00",
        "rows": len(frame),
        "stations": 1,
    }
    info = {
        "region": "daejeon",
        "timezone": "Asia/Seoul",
        "range": ["2023-10", "2024-03"],
        "reports": {"comparison.csv": checksum(comparison)},
        # 구형 보고서의 inputs에는 다른 출력 월이 사용한 거래도 들어 있다.
        "inputs": {
            "2023-10": "old",
            "2023-11": "boundary",
            "2023-12": "dec",
            "2024-01": "jan",
            "2024-02": "trip",
            "2024-03": "future",
        },
        "outputs": {source.name: entry},
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(info), encoding="utf8")
    dest = tmp_path / "hourly"
    dest.mkdir()
    (dest / ".publish.lock").touch()
    (dest / ".daejeon_hourly.lock").touch()
    report = run(tmp_path, dest, "2024-02", "2024-02")
    result = report["outputs"][source.name]
    assert result["rows"] == 696
    # 2월 1일에서 84일 전은 11월 9일이다. 11월 원본 전체의 해시를 검증한다.
    expected = {
        "2023-11": "boundary",
        "2023-12": "dec",
        "2024-01": "jan",
        "2024-02": "trip",
    }
    assert result["trip_checksums"] == expected
    trips = {"outputs": {m: {"sha256": h} for m, h in info["inputs"].items()}}
    trips["outputs"]["2023-10"]["sha256"] = "changed"
    assert validate_history(report, trips, ["2024-02"]) == expected
    trips["outputs"]["2023-11"]["sha256"] = "changed"
    with pytest.raises(ValueError, match="2023-11 거래 판본 불일치"):
        validate_history(report, trips, ["2024-02"])
    assert result["all_estimated_hours"] == {"V3": 1, "V4": 1}
    assert result["sha256"] == checksum(dest / source.name)
    with pytest.raises(FileExistsError):
        run(tmp_path, dest, "2024-02", "2024-02")
    comparison.write_text(
        comparison.read_text().replace("V3,3", "V3,4"), encoding="utf8"
    )
    with pytest.raises(ValueError, match="해시"):
        run(tmp_path, tmp_path / "invalid", "2024-02", "2024-02")
    info["reports"][comparison.name] = checksum(comparison)
    manifest.write_text(json.dumps(info), encoding="utf8")
    with pytest.raises(ValueError, match="유효 시간"):
        run(tmp_path, tmp_path / "invalid", "2024-02", "2024-02")
    assert not (tmp_path / "invalid").exists()
