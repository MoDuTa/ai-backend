import csv
import gzip
import json
from datetime import datetime
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from ai_backend.features.dataset_catalog import list_datasets, preview_row
from ai_backend.preprocessing.inventory_recent import write_inventory


def test_recent_inventory_unifies_formats_and_displays_gaps(tmp_path: Path):
    raw = tmp_path / "raw/bike/seoul/inventory_recent"
    page = raw / "2026-11-28/1200/page_0001.json.gz"
    page.parent.mkdir(parents=True)
    row = {
        "stationDt": "2026112812",
        "stationName": "0102. 대여소",
        "parkingBikeTotCnt": "0",
    }
    page_only = dict(row, stationName="0103. 별도 대여소", parkingBikeTotCnt="7")
    with gzip.open(page, "wt", encoding="utf-8") as stream:
        json.dump(
            {
                "getStationListHist": {
                    "RESULT": {"CODE": "INFO-000"},
                    "row": [row, page_only],
                }
            },
            stream,
        )
    export = raw / "seoul_bike_inventory_hourly_2026120210_2026120210.csv"
    with export.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=row)
        writer.writeheader()
        writer.writerow(dict(row, stationDt="2026120210", parkingBikeTotCnt="3"))
    overlap = raw / "seoul_bike_inventory_hourly_2026112812_2026112812.csv"
    with overlap.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=row)
        writer.writeheader()
        writer.writerow(row)
    out = (
        tmp_path
        / "processed/bike/seoul/inventory_recent/station_inventory_recent.parquet"
    )
    out.parent.mkdir(parents=True)
    write_inventory(raw, out)
    result = pq.read_table(out).to_pydict()
    assert result["station_no"] == ["102", "103", "102"]
    assert result["stock_count"] == [0, 7, 3]
    assert result["observed_at_kst"][1] == datetime(2026, 11, 28, 12)
    entries = list_datasets(tmp_path, tmp_path / "sets")
    for name in ("따릉이 시간별 재고 API 원본", "따릉이 시간별 재고 API 통합본"):
        entry = next(item for item in entries if item.name == name)
        assert entry.registered
        assert entry.period == (
            "2026-11-28 12:00 ~ 2026-11-28 12:00 / 2026-12-02 10:00 ~ 2026-12-02 10:00"
        )
    assert preview_row(page)[1] == row
    assert not any(item.registered is False and page in item.files for item in entries)
    with overlap.open("a", encoding="utf-8", newline="") as stream:
        csv.DictWriter(stream, fieldnames=row).writerow(
            dict(row, parkingBikeTotCnt="2")
        )
    with pytest.raises(ValueError, match="재고값이 서로 다릅니다"):
        write_inventory(raw, out)
    assert pq.read_table(out).to_pydict() == result
