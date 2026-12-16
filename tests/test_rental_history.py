import json
from datetime import datetime, timedelta

import pytest

from ai_backend.collection import rental_history as trips
from ai_backend.collection.sources import KST, SourceError

HOUR = datetime(2026, 12, 16, 22, tzinfo=KST)


def ride(bike="bike-1"):
    return {
        "BIKE_ID": bike,
        "RENT_DT": "2026-12-16 22:01:00",
        "RENT_ID": "00123",
        "RTN_DT": "2026-12-16 22:05:00",
        "RTN_ID": "00456",
        "USE_MIN": "4",
        "USE_DST": "813.50",
        "BIRTH_YEAR": "private",
        "SEX_CD": "private",
        "USR_CLS_CD": "private",
    }


def response(rows, total=None, at=HOUR + timedelta(minutes=12)):
    return {
        "collected_at": at.isoformat(),
        "response": {
            "rentData": {
                "RESULT": {"CODE": "INFO-000"},
                "list_total_count": len(rows) if total is None else total,
                "row": rows,
            }
        },
    }


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setenv("SEOUL_API_KEY", "test")


def test_pages_and_safe_fields(monkeypatch):
    calls = []

    def read(url):
        calls.append(url)
        if len(calls) == 1:
            return response([ride(str(i)) for i in range(1000)], 1001)
        return response(
            [dict(ride(), RTN_DT="", RTN_ID="")], 1001, HOUR + timedelta(minutes=13)
        )

    monkeypatch.setattr(trips, "fetch", read)
    pages = trips.rental_pages(HOUR)
    assert calls[0].endswith("/tbCycleRentData/1/1000/2026-12-16/22")
    assert calls[1].endswith("/1001/2000/2026-12-16/22")
    assert pages[0]["collected_at"] != pages[1]["collected_at"]
    assert "private" not in json.dumps(pages)
    row = pages[0]["response"]["rows"][0]
    assert (row["rent_station_no"], row["return_station_no"], row["use_distance"]) == (
        "123",
        "456",
        813.5,
    )
    assert pages[1]["response"]["rows"][0]["return_at"] is None


@pytest.mark.parametrize(
    "bad",
    [
        {"RENT_DT": "2026-12-16 21:59:59"},
        {"RENT_ID": ""},
        {"BIKE_ID": ""},
        {"RTN_DT": "2026-12-16 22:00:00"},
        {"RTN_ID": ""},
        {"USE_DST": "nan"},
    ],
)
def test_rejects_invalid_trip(monkeypatch, bad):
    monkeypatch.setattr(trips, "fetch", lambda url: response([ride() | bad]))
    with pytest.raises(SourceError):
        trips.rental_pages(HOUR)


@pytest.mark.parametrize(
    "last", [response([], 2), response([ride()], 2), response([ride("b")], 3)]
)
def test_rejects_incomplete_or_moving_pages(monkeypatch, last):
    monkeypatch.setattr(trips, "PAGE_SIZE", 1)
    pages = iter([response([ride()], 2), last])
    monkeypatch.setattr(trips, "fetch", lambda url: next(pages))
    with pytest.raises(SourceError):
        trips.rental_pages(HOUR)


def test_no_data_is_distinct_from_api_failure(monkeypatch):
    page = response([])
    page["response"] = {"RESULT": {"CODE": "INFO-200"}}
    monkeypatch.setattr(trips, "fetch", lambda url: page)
    assert trips.rental_pages(HOUR)[0]["response"]["rows"] == []
    page["response"]["RESULT"]["CODE"] = "INFO-100"
    with pytest.raises(SourceError, match="INFO-100"):
        trips.rental_pages(HOUR)
