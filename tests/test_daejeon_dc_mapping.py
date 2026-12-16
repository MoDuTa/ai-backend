import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from ai_backend.features.data_versions import checksum
from ai_backend.preprocessing.daejeon_dc_mapping import mapping, run, validate
from ai_backend.preprocessing.tashu_10min import INTERNAL


def test_fixed_19_excludes_only_joint_zeros_and_preserves_empty_schema():
    ids = np.array(["ST0003", "ST0004"])
    rentals = np.tile(np.arange(169) % 4, (2, 1))
    valid = np.ones_like(rentals, dtype=bool)
    full = np.zeros_like(valid)
    full[:, 0] = True
    full[0, 4] = True
    data = (
        {"rental": rentals, "return": np.zeros_like(rentals)},
        {"V4": valid},
        {"V4": full},
    )
    pairs, summary = mapping("2026-10", ids, data)
    validate(pairs, ids)
    assert summary.links.tolist() == [2, 0]
    assert pairs.common_hours.tolist() == [168, 168]
    assert pairs.case.eq(19).all() and pairs.is_default.all()
    with pytest.raises(ValueError, match="순위"):
        validate(pairs.assign(rank=2), ids)
    full[1, 4] = True
    empty, summary = mapping("2026-10", ids, data)
    assert empty.empty and summary.links.sum() == 0
    assert empty.dtypes.equals(pairs.dtypes)


def test_split_inputs_month_boundary_and_checksums(tmp_path):
    trips = tmp_path / "trips"
    trips.mkdir()
    tm = {
        "region": "daejeon",
        "outputs": {},
        "citywide_no_rentals_12h_kst_half_open": [],
        "excluded_if_either_station": list(INTERNAL),
    }
    folders = []
    ids = ["ST0003", "ST0004"]
    for i, m in enumerate(pd.period_range("2022-08", "2022-09", freq="M")):
        folder = tmp_path / str(m)
        folders.append(folder)
        folder.mkdir()
        times = pd.date_range(m.start_time, periods=m.days_in_month * 24, freq="h")
        name = f"{m}.parquet"
        frame = pd.MultiIndex.from_product(
            [ids, times], names=["station_no", "hour_start_kst"]
        ).to_frame(index=False)
        frame["recorded_slots"] = 6
        for version in ("v0", "v3", "v4"):
            frame["rental_count_" + version] = 6 + i * frame.hour_start_kst.dt.hour
            frame["return_count_" + version] = 0
            if version != "v0":
                frame["estimated_zero_slots_" + version] = 0
        if i == 0:
            # 첫 달 두 번째 대여소는 공백 중 반납 한 건만 있어 모든 시간 합계가 미확인입니다.
            mask = frame.station_no == ids[1]
            frame.loc[mask, "recorded_slots"] = 0
            frame.loc[mask, frame.columns.str.contains("_count_")] = np.nan
        frame.to_parquet(folder / name, index=False)
        hm = {
            "region": "daejeon",
            "timezone": "Asia/Seoul",
            "outputs": {
                name: {
                    "rows": len(frame),
                    "sha256": checksum(folder / name),
                    "cutoff_exclusive_kst": (m + 1).start_time.isoformat(),
                }
            },
        }
        pd.DataFrame(
            {
                "station_no": ids,
                "bucket_start_kst": m.start_time,
                "rental_count": [1, 0] if i == 0 else 1,
                "return_count": [0, 1] if i == 0 else 0,
            }
        ).to_parquet(trips / name, index=False)
        tm["outputs"][str(m)] = {"rows": 2, "sha256": checksum(trips / name)}
        hm["outputs"][name]["trip_checksums"] = {str(m): checksum(trips / name)}
        (folder / "manifest.json").write_text(json.dumps(hm), encoding="utf8")
    (trips / "manifest.json").write_text(json.dumps(tm), encoding="utf8")
    out = tmp_path / "out"
    report = run(folders, trips, out, "2022-09", "2022-10")
    assert report.links.tolist() == [0, 0, 2, 0]
    first = out / "2022-09/neighbors.parquet"
    second = out / "2022-10/neighbors.parquet"
    assert pq.read_schema(first) == pq.read_schema(second)
    assert pd.read_parquet(second).apply_month.eq("2022-10").all()
    meta = json.loads((out / "2022-09/manifest.json").read_text("utf8"))
    assert list(meta["hourly_sha256"]) == ["2022-08"]
    assert meta["outputs"]["neighbors.parquet"] == checksum(first)
    with pytest.raises(FileExistsError):
        run(folders, trips, out, "2022-09", "2022-10")
    with pytest.raises(ValueError, match="중복"):
        run(folders * 2, trips, tmp_path / "dup", "2022-09", "2022-10")
    with pytest.raises(ValueError, match="누락"):
        run(folders[:1], trips, tmp_path / "bad", "2022-09", "2022-10")
    tm["outputs"]["2022-08"]["sha256"] = "corrected"
    (trips / "manifest.json").write_text(json.dumps(tm), encoding="utf8")
    with pytest.raises(ValueError, match="거래 판본"):
        run(folders, trips, tmp_path / "stale", "2022-09", "2022-10")
    tm["outputs"]["2022-08"]["sha256"] = checksum(trips / "2022-08.parquet")
    (trips / "manifest.json").write_text(json.dumps(tm), encoding="utf8")
    (folders[1] / "2022-09.parquet").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="해시"):
        run(folders, trips, tmp_path / "error", "2022-09", "2022-10")
    assert not (tmp_path / "error").exists()
