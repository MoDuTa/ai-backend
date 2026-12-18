import gzip
import json
from datetime import datetime, timedelta

import pytest

from ai_backend.collection import realtime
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

    def read(url, open_url):
        calls.append(url)
        if len(calls) == 1:
            return response([ride(str(i)) for i in range(1000)], 1001)
        return response(
            [dict(ride(), RTN_DT="", RTN_ID="")], 1001, HOUR + timedelta(minutes=13)
        )

    monkeypatch.setattr(trips, "fetch", read)
    pages = trips.rental_pages(HOUR)
    assert all(
        url.startswith("http://openapi.seoul.go.kr:8088/test/json/") for url in calls
    )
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
    monkeypatch.setattr(trips, "fetch", lambda url, open_url: response([ride() | bad]))
    with pytest.raises(SourceError):
        trips.rental_pages(HOUR)


@pytest.mark.parametrize(
    "last", [response([], 2), response([ride()], 2), response([ride("b")], 3)]
)
def test_rejects_incomplete_or_moving_pages(monkeypatch, last):
    monkeypatch.setattr(trips, "PAGE_SIZE", 1)
    pages = iter([response([ride()], 2), last])
    monkeypatch.setattr(trips, "fetch", lambda url, open_url: next(pages))
    with pytest.raises(SourceError):
        trips.rental_pages(HOUR)


def test_no_data_is_distinct_from_api_failure(monkeypatch):
    page = response([])
    page["response"] = {"RESULT": {"CODE": "INFO-200"}}
    monkeypatch.setattr(trips, "fetch", lambda url, open_url: page)
    assert trips.rental_pages(HOUR)[0]["response"]["rows"] == []
    page["response"]["RESULT"]["CODE"] = "INFO-100"
    with pytest.raises(SourceError, match="INFO-100"):
        trips.rental_pages(HOUR)


def test_midnight_overlap_and_backfill_schedule():
    midnight = HOUR.replace(hour=0, minute=2)

    def keys(at):
        return [key for key, _ in realtime.tasks("rental_history", at, None)]

    assert keys(midnight) == [
        "seoul/rental_history/2026-12-16/0000/20261216_00.json.gz",
        "seoul/rental_history/2026-12-16/0000/20261215_23.json.gz",
        "seoul/rental_history/2026-12-16/0000/20261215_22.json.gz",
    ]
    later = keys(midnight.replace(hour=4))
    assert len(set(later)) == 27
    assert later[3].endswith("backfill/20261215_00.json.gz")
    assert later[-1].endswith("backfill/20261215_23.json.gz")
    assert later[3:] == keys(HOUR)[3:]
    assert later[:3] != keys(midnight.replace(hour=4, minute=12))[:3]


def test_skip_stored_hours_and_retry_failed_page(tmp_path, monkeypatch):
    now = HOUR + timedelta(minutes=12)
    keys = [k for k, _ in trips.rental_tasks(now)]
    calls = []

    def read(url, open_url):
        calls.append(url)
        return response([ride()], 2 if len(calls) == 1 else 1)

    monkeypatch.setattr(trips, "fetch", read)
    summary = tmp_path / "summary.json"
    assert realtime.collect_plan(
        "rental_history",
        now,
        tmp_path,
        set(keys[1:]),
        list(trips.rental_tasks(now)),
        summary,
        sleep=lambda delay: None,
    )
    assert len(calls) == 2 and calls[0] == calls[1]
    report = json.loads(summary.read_text())
    assert report["retries"] == {keys[0]: 1}
    assert (
        report["recent_files"],
        report["recent_rows"],
        report["backfill_files"],
    ) == (3, 1, 24)
    with gzip.open(tmp_path / keys[0], "rt", encoding="utf8") as f:
        data = f.read()
    assert "private" not in data and "test/json" not in data
    assert json.loads(data)["pages"][0]["response"]["total"] == 1


def test_partial_failure_never_creates_empty_success_file(tmp_path, monkeypatch):
    now = HOUR.replace(hour=1)

    def read(url, open_url):
        if url.endswith("/01"):
            raise SourceError("network")
        return response([])

    monkeypatch.setattr(trips, "fetch", read)
    planned = list(trips.rental_tasks(now))
    assert not realtime.collect_plan(
        "rental_history", now, tmp_path, set(), planned, sleep=lambda delay: None
    )
    assert not (tmp_path / planned[0][0]).exists()
    report = json.loads(next((tmp_path / "metadata").rglob("*.json")).read_text())
    assert report["recent_files"] == 2 and report["recent_rows"] == 0
    assert report["failed"] == [{"key": planned[0][0], "error": "network"}]


def test_rental_history_requires_api_key_before_request(monkeypatch):
    monkeypatch.delenv("SEOUL_API_KEY")
    monkeypatch.setattr(trips, "fetch", lambda *args: pytest.fail("unexpected request"))
    with pytest.raises(SourceError, match="SEOUL_API_KEY"):
        trips.rental_pages(HOUR)


def test_rental_error_does_not_log_echoed_request(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SEOUL_API_KEY", "private-token")

    def echo_request(url, open_url):
        page = response([])
        page["response"] = {"RESULT": {"CODE": "ERROR-500 " + url, "MESSAGE": url}}
        return page

    monkeypatch.setattr(trips, "fetch", echo_request)
    planned = [next(trips.rental_tasks(HOUR))]
    assert not realtime.collect_plan(
        "rental_history", HOUR, tmp_path, set(), planned, sleep=lambda delay: None
    )
    report = next((tmp_path / "metadata").rglob("*.json")).read_text(encoding="utf8")
    captured = capsys.readouterr()
    assert "private-token" not in report + captured.out + captured.err
    assert json.loads(report)["failed"][0]["error"] == "tbCycleRentData 응답 코드 오류"


def test_rental_history_does_not_follow_redirects(monkeypatch):
    def redirect(url, open_url):
        assert url.startswith("http://openapi.seoul.go.kr:8088/")
        (handler,) = [
            h for h in open_url.__self__.handlers if isinstance(h, trips.NoRedirect)
        ]
        assert (
            handler.redirect_request(None, None, 302, "", {}, "http://example.org")
            is None
        )
        raise SourceError("HTTP 302")

    monkeypatch.setattr(trips, "fetch", redirect)
    with pytest.raises(SourceError, match="HTTP 302"):
        trips.rental_pages(HOUR)
