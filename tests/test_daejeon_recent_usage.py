import json
from datetime import datetime, timedelta

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ai_backend.features.data_versions import checksum
from ai_backend.preprocessing.daejeon_recent_usage import run
from ai_backend.preprocessing.tashu_10min import INTERNAL

START = datetime(2024, 12, 31, 23)


def sample(tmp_path, duplicate=False):
    report = {
        "region": "daejeon",
        "range": ["2024-12", "2025-01"],
        "excluded_if_either_station": INTERNAL,
        "citywide_no_rentals_12h_kst_half_open": [
            ["2025-01-01 00:10:00", "2025-01-01 00:20:00"]
        ],
        "outputs": {},
    }
    for month, ticks in [("2024-12", range(6)), ("2025-01", range(6, 12))]:
        rows = [
            {
                "station_no": s,
                "bucket_start_kst": START + timedelta(minutes=10 * i),
                "rental_count": i,
                "return_count": 1,
            }
            for i in ticks
            for s in ("ST0003", "ST0007")
            if not (s == "ST0007" and i == 3)
        ]
        if duplicate:
            rows.append(rows[0])
        path = tmp_path / f"{month}.parquet"
        pq.write_table(pa.Table.from_pylist(rows), path)
        report["outputs"][month] = {"sha256": checksum(path), "rows": len(rows)}
    (tmp_path / "manifest.json").write_text(json.dumps(report), encoding="utf8")


def test_empty_first_month_still_supplies_midnight_features(tmp_path):
    sample(tmp_path)
    source = tmp_path / "2024-12.parquet"
    table = pq.read_table(source)
    last = table.slice(table.num_rows - 1)
    pq.write_table(last, source)
    manifest = tmp_path / "manifest.json"
    meta = json.loads(manifest.read_text("utf8"))
    meta["outputs"]["2024-12"] = {"rows": 1, "sha256": checksum(source)}
    manifest.write_text(json.dumps(meta), encoding="utf8")

    output = tmp_path / "recent"
    report = run(tmp_path, output)
    empty = report["outputs"]["2024-12"]
    assert empty["rows"] == empty["stations"] == 0
    assert empty["first"] is None and empty["last"] is None
    assert pq.read_metadata(output / "2024-12.parquet").num_rows == 0
    assert empty["sha256"] == checksum(output / "2024-12.parquet")
    midnight = pq.read_table(
        output / "2025-01.parquet",
        filters=[
            ("station_no", "=", "ST0007"),
            ("prediction_at_kst", "=", datetime(2025, 1, 1)),
        ],
    ).to_pylist()
    assert len(midnight) == 1 and midnight[0]["rental_last_10m"] == 5


def test_prior_only_cross_year_missing_and_outage(tmp_path):
    sample(tmp_path)
    output = tmp_path / "recent"
    report = run(tmp_path, output)
    assert not report["outputs"]["2024-12"]["previous_month_available"]
    assert report["outputs"]["2025-01"]["previous_month_available"]
    first = pq.read_table(output / "2024-12.parquet").to_pylist()[0]
    assert first["rental_last_10m"] == 0 and first["return_last_10m"] == 1
    assert first["rental_last_30m"] is None
    rows = {
        (
            r["station_no"],
            (r["prediction_at_kst"] - datetime(2025, 1, 1)) // timedelta(minutes=1),
        ): r
        for r in pq.read_table(output / "2025-01.parquet").to_pylist()
    }
    midnight = rows["ST0003", 0]
    assert midnight["rental_last_10m"] == 5
    assert midnight["rental_last_30m"] == 12
    assert midnight["rental_last_60m"] == 15 and midnight["return_last_60m"] == 6
    assert rows["ST0007", 0]["rental_last_30m"] is None
    assert rows["ST0007", 10]["rental_last_30m"] == 15
    assert rows["ST0007", 10]["rental_last_60m"] is None
    assert rows["ST0003", 20]["return_last_10m"] == 1
    assert rows["ST0003", 40]["return_last_30m"] == 3
    assert rows["ST0003", 50]["return_last_30m"] == 3
    assert rows["ST0003", 60]["rental_last_10m"] == 11
    with pytest.raises(FileExistsError):
        run(tmp_path, output)


@pytest.mark.parametrize("invalid", ["duplicate", "hash", "missing"])
def test_invalid_input_not_published(tmp_path, invalid):
    sample(tmp_path, duplicate=invalid == "duplicate")
    if invalid == "hash":
        (tmp_path / "2025-01.parquet").write_bytes(b"changed")
    if invalid == "missing":
        path = tmp_path / "manifest.json"
        meta = json.loads(path.read_text(encoding="utf8"))
        del meta["outputs"]["2024-12"]
        path.write_text(json.dumps(meta), encoding="utf8")
    with pytest.raises(ValueError):
        run(tmp_path, tmp_path / "recent")
    assert not (tmp_path / "recent").exists()
