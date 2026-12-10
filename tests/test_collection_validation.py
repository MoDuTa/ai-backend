import json
from datetime import datetime
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from ai_backend.collection import realtime, sources
from ai_backend.preprocessing.realtime_month import convert

NOW = datetime.fromisoformat("2026-12-10T11:52:00+09:00")
GRIDS = Path(realtime.__file__).with_name("grids.csv")


def test_missing_station_name_is_reported_and_retry_converts(tmp_path, monkeypatch):
    row = {"stationId": "ST-4", "parkingBikeTotCnt": "0", "rackTotCnt": ""}
    page = {
        "collected_at": NOW.isoformat(),
        "response": {"rentBikeStatus": {"RESULT": {"CODE": "INFO-000"}, "row": [row]}},
    }
    monkeypatch.setenv("SEOUL_API_KEY", "dummy")
    monkeypatch.setattr(sources, "fetch", lambda url: page)
    seoul, daejeon = dict(realtime.tasks("inventory", NOW, GRIDS))
    assert not realtime.collect("inventory", NOW, tmp_path, {daejeon}, GRIDS)
    assert not (tmp_path / seoul).exists()
    (report,) = tmp_path.glob("metadata/failures/inventory/*/*.json")
    (failed,) = json.loads(report.read_text(encoding="utf-8"))["failed"]
    assert failed["key"] == seoul and "stationName" in failed["error"]

    row["stationName"] = "102. 대여소"
    assert realtime.collect("inventory", NOW, tmp_path, {daejeon}, GRIDS)
    output, count = convert(
        tmp_path, "seoul/inventory", "2026-12", tmp_path / "processed"
    )
    (result,) = pq.read_table(output).to_pylist()
    assert count == 1 and result["bike_count"] == 0
    assert result["station_no"] == "102" and result["rack_count"] is None


@pytest.mark.parametrize(
    ("source", "response"),
    [
        (
            "seoul/inventory",
            {
                "rentBikeStatus": {
                    "row": [
                        {
                            "stationId": "ST1",
                            "stationName": "대여소",
                            "parkingBikeTotCnt": str(2**63),
                        }
                    ]
                }
            },
        ),
        (
            "daejeon/inventory",
            {"results": [{"id": 123, "name": "대여소", "parking_count": 0}]},
        ),
        (
            "daejeon/station_info",
            {
                "body": {
                    "item": [
                        {"rntstnId": "ST1", "rntstnNm": "대여소", "lat": "invalid"}
                    ]
                }
            },
        ),
        (
            "weather/short_forecast",
            {
                "response": {
                    "body": {
                        "items": {
                            "item": [
                                {
                                    "nx": 60,
                                    "ny": 127,
                                    "category": "TMP",
                                    "baseDate": "20261210",
                                    "baseTime": "1100",
                                    "fcstDate": "20261210",
                                    "fcstTime": "1200",
                                }
                            ]
                        }
                    }
                }
            },
        ),
    ],
)
def test_nonconvertible_page_is_never_published(tmp_path, source, response):
    path = tmp_path / "snapshot.json.gz"
    pages = [{"collected_at": NOW.isoformat(), "response": response}]
    with pytest.raises(sources.SourceError):
        realtime.save_snapshot(path, lambda: pages, NOW, source)
    assert not path.exists()
