import gzip
import json
from datetime import datetime
from pathlib import Path

import pytest

from ai_backend.collection import realtime, sources

GRIDS = Path(realtime.__file__).with_name("grids.csv")
NOW = datetime.fromisoformat("2026-12-10T11:52:00+09:00")


def test_schedule_boundaries_and_grid_keys():
    products = {
        "observation": "1100",
        "ultra_short_forecast": "1100",
        "short_forecast": "1100",
    }
    for product, expected in products.items():
        assert realtime.latest_base(product, NOW).strftime("%H%M") == expected
    midnight = NOW.replace(hour=0, minute=5)
    expected = "202612092300"
    for product in products:
        assert (
            realtime.latest_base(product, midnight).strftime("%Y%m%d%H%M") == expected
        )
    keys = [k for k, _ in realtime.tasks("weather", NOW, GRIDS)]
    assert len(keys) == len(set(keys)) == 106
    assert "weather/ultra_short_forecast/2026-12-10/1100/66_99.json.gz" in keys
    daily = dict(realtime.tasks("daily", NOW, GRIDS))
    assert "seoul/hourly_inventory/2026-12-04/0000.json.gz" in daily
    assert "seoul/hourly_inventory/2026-12-10/0900.json.gz" not in daily


def test_seoul_fetches_every_page_despite_page_local_count(monkeypatch):
    calls = []

    def fetch(url):
        calls.append(url)
        start = int(url.rstrip("/").split("/")[-2])
        n = 1000 if start == 1 else 1
        rows = [
            {"stationId": str(i), "parkingBikeTotCnt": "0"}
            for i in range(start, start + n)
        ]
        return {
            "collected_at": NOW.isoformat(),
            "response": {
                "rentBikeStatus": {
                    "RESULT": {"CODE": "INFO-000"},
                    "list_total_count": n,
                    "row": rows,
                }
            },
        }

    monkeypatch.setenv("SEOUL_API_KEY", "test")
    monkeypatch.setattr(sources, "fetch", fetch)
    assert len(sources.seoul_pages()) == len(calls) == 2


def test_incomplete_unit_is_retryable_and_complete_peers_are_preserved(
    tmp_path, monkeypatch
):
    pages = [
        {
            "collected_at": NOW.isoformat(),
            "response": {
                "rentBikeStatus": {
                    "row": [
                        {
                            "stationId": "ST-1",
                            "stationName": "1. 대여소",
                            "parkingBikeTotCnt": "0",
                        }
                    ]
                }
            },
        }
    ]
    tashu_page = {
        "collected_at": NOW.isoformat(),
        "response": {"results": [{"id": "ST1", "name": "대여소", "parking_count": 0}]},
    }

    def failing():
        raise sources.SourceError("HTTP 503")

    monkeypatch.setattr(realtime, "seoul_pages", lambda: pages)
    monkeypatch.setattr(realtime, "tashu_pages", failing)
    assert not realtime.collect("inventory", NOW, tmp_path, set(), GRIDS)
    seoul, daejeon = [key for key, _ in realtime.tasks("inventory", NOW, GRIDS)]
    assert not (tmp_path / daejeon).exists()
    with gzip.open(tmp_path / seoul, "rt", encoding="utf-8") as stream:
        assert json.load(stream)["pages"] == pages
    monkeypatch.setattr(realtime, "tashu_pages", lambda: [tashu_page])
    monkeypatch.setattr(
        realtime, "seoul_pages", lambda: pytest.fail("should skip existing remote")
    )
    assert realtime.collect("inventory", NOW, tmp_path / "retry", {seoul}, GRIDS)
    assert (tmp_path / "retry" / daejeon).is_file()
    assert not (tmp_path / "retry" / seoul).exists()
