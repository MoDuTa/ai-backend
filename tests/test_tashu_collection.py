from datetime import datetime

import pytest

from ai_backend.collection import sources
from ai_backend.preprocessing.realtime_month import page_rows


def test_tashu_stock_fields_and_origin(monkeypatch):
    monkeypatch.setenv("TASHU_API_KEY", "dummy")
    row = {
        "id": "ST0003",
        "name": "대여소",
        "x_pos": "36.3",
        "y_pos": "127.3",
        "parking_count": 0,
    }

    def fetch(request, opener):
        assert request.get_header("Api-token") == "dummy"
        assert request.full_url == sources.TASHU
        return {
            "collected_at": "2026-12-10T12:21:00+09:00",
            "response": {"count": 1, "next": None, "results": [row]},
        }

    monkeypatch.setattr(sources, "fetch", fetch)
    (result,) = page_rows("daejeon/inventory", sources.tashu_pages()[0])
    assert (result["source"], result["station_no"], result["bike_count"]) == (
        "tashu",
        "ST0003",
        0,
    )
    assert result["observed_at"] is None and result["rack_count"] is None
    assert result["collected_at"] == datetime.fromisoformat("2026-12-10T12:21:00+09:00")


def test_tashu_rejects_unexpected_pagination_destination(monkeypatch):
    monkeypatch.setenv("TASHU_API_KEY", "dummy")

    def fetch(request, opener):
        assert request.full_url == sources.TASHU
        return {
            "response": {
                "count": 2,
                "results": [{"id": "ST1", "parking_count": 2}],
                "next": "https://example.org/station?page=2",
            }
        }

    monkeypatch.setattr(sources, "fetch", fetch)
    with pytest.raises(sources.SourceError, match="URL"):
        sources.tashu_pages()
