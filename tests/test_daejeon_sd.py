import json

import pandas as pd
import pytest

from ai_backend.features.data_versions import checksum
from ai_backend.preprocessing.daejeon_sd import distance_map, run


def snapshot(ids, latitudes):
    return pd.DataFrame(
        {
            "station_no": ids,
            "snapshot_month": "2024-12",
            "month_end_exclusive_kst": pd.Timestamp("2025-01-01"),
            "has_location": [x is not None for x in latitudes],
            "excluded_from_trips": [s == "ST0000" for s in ids],
            "latitude": latitudes,
            "longitude": 127.4,
        }
    )


MONTH = pd.Period("2025-01", freq="M")


def test_sd_distance_exclusions_and_missing_location():
    data = snapshot(
        ["ST0003", "ST0000", "ST0004", "ST0005", "ST0006", "ST0002"],
        [36.3, 36.3, 36.305, 36.315, 36.4, None],
    )
    edges, report = distance_map(data, MONTH)
    origin = edges.loc[edges.station_no == "ST0003"]
    assert origin.neighbor_station_no.tolist() == ["ST0004", "ST0005"]
    assert origin.distance_m.tolist() == pytest.approx([555.98, 1667.93], abs=0.1)
    assert origin.is_default.tolist() == [True, False]
    assert "ST0000" not in set(edges.station_no) | set(edges.neighbor_station_no)
    assert report["missing_location_ids"] == ["ST0002"]
    assert report["no_candidate_ids"] == ["ST0006"]
    assert report["no_default_ids"] == ["ST0005", "ST0006"]


def test_sd_ties_and_rank_limits():
    ids = [f"ST{i:04d}" for i in range(25, 2, -1)]
    edges, _ = distance_map(snapshot(ids, [36.3] * len(ids)), MONTH)
    assert not edges.station_no.eq(edges.neighbor_station_no).any()
    assert edges.distance_m.eq(0).all()
    assert edges.groupby("station_no").size().eq(20).all()
    assert edges.groupby("station_no").is_default.sum().eq(10).all()
    assert (
        edges.loc[edges.station_no == "ST0003", "neighbor_station_no"].tolist()
        == sorted(ids)[1:21]
    )


def test_sd_reject_invalid_input():
    data = snapshot(["ST0003", "ST0004"], [36.3, 36.31])
    with pytest.raises(ValueError, match="직전"):
        distance_map(data, MONTH - 1)
    with pytest.raises(ValueError, match="중복"):
        distance_map(pd.concat([data, data]), MONTH)
    with pytest.raises(ValueError, match="좌표"):
        distance_map(data.assign(latitude=0), MONTH)


def test_sd_publication_uses_previous_month_only(tmp_path):
    base = tmp_path / "station_basics"
    path = base / "monthly/monthly.parquet"
    path.parent.mkdir(parents=True)
    previous = snapshot(["ST0003", "ST0004"], [36.3, 36.31])
    current = previous.assign(
        snapshot_month="2025-01",
        month_end_exclusive_kst=pd.Timestamp("2025-02-01"),
        latitude=[36.3, 36.4],
    )
    pd.concat([previous, current]).to_parquet(path, index=False)
    info = {
        "region": "daejeon",
        "range": ["2024-12", "2025-01"],
        "outputs": {"monthly/monthly.parquet": {"sha256": checksum(path)}},
    }
    (base / "manifest.json").write_text(json.dumps(info), encoding="utf-8")
    output = tmp_path / "sd"
    report = run(base, output, "2024-12", "2025-01")
    assert report["no_history"] == ["2024-12"]
    assert not (output / "2024-12.parquet").exists()
    result = pd.read_parquet(output / "2025-01.parquet")
    assert len(result) == 2
    assert result.snapshot_month.eq("2024-12").all()
    assert result.apply_month.eq("2025-01").all()
    with pytest.raises(FileExistsError):
        run(base, output, "2025-01", "2025-01")
    current.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="해시"):
        run(base, tmp_path / "other", "2025-01", "2025-01")
