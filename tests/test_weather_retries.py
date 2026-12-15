"""기상청 격자 한 페이지의 재시도와 원본 저장 경계를 검사한다."""

import gzip
import json
from datetime import datetime
from http.client import RemoteDisconnected
from types import SimpleNamespace
from unittest.mock import Mock, call
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlsplit

import pytest

from ai_backend.collection import (
    public_status,
    publish_status,
    realtime,
    recovery,
    sources,
    time_limit,
)
from ai_backend.ui import collection_workspace as workspace

BASE = datetime(2026, 12, 15, 20, tzinfo=sources.KST)


def error(code="03"):
    return {"response": {"header": {"resultCode": code, "resultMsg": "detail"}}}


def page(number, total=1):
    row = {
        "baseDate": "20261215",
        "baseTime": "2000",
        "nx": 59,
        "ny": 125,
        "category": "TMP",
        "fcstDate": "20261215",
        "fcstTime": f"{20 + number}00",
        "fcstValue": "3",
    }
    return {
        "response": {
            "header": {"resultCode": "00"},
            "body": {"pageNo": number, "totalCount": total, "items": {"item": [row]}},
        }
    }


@pytest.fixture
def http(monkeypatch):
    monkeypatch.setenv("DATA_GO_KR_API_KEY", "dummy")
    read, sleep = Mock(), Mock()
    monkeypatch.setattr(sources, "_read_json", read)
    monkeypatch.setattr(sources.time, "sleep", sleep)
    return read, sleep


@pytest.mark.parametrize("product", sources.WEATHER)
def test_weather_retries_connection_and_no_data_together(http, product):
    read, sleep = http
    read.side_effect = [
        URLError("temporary"),
        error(),
        RemoteDisconnected(),
        TimeoutError(),
        page(1),
    ]
    [result] = sources.weather_pages(product, BASE, 59, 125)
    assert result["response"] == page(1)
    assert read.call_count == 5
    assert sleep.call_args_list == [call(1), call(2), call(4), call(8)]


def test_only_failed_weather_page_retried_and_saved_once(http, tmp_path):
    read, _ = http
    read.side_effect = [page(1, 2), error(), page(2, 2)]
    path = tmp_path / "59_125.json.gz"
    realtime.save_snapshot(
        path,
        lambda: sources.weather_pages("short_forecast", BASE, 59, 125),
        BASE,
        "weather/short_forecast",
    )
    urls = [c.args[1] for c in read.call_args_list]
    assert [parse_qs(urlsplit(url).query)["pageNo"] for url in urls] == [
        ["1"],
        ["2"],
        ["2"],
    ]
    assert urls[1] == urls[2]
    saved = json.loads(gzip.decompress(path.read_bytes()))
    assert [p["response"] for p in saved["pages"]] == [page(1, 2), page(2, 2)]


def test_weather_retry_exhaustion_does_not_save_partial_pages(http, tmp_path):
    read, sleep = http
    read.side_effect = [
        page(1, 2),
        error(),
        URLError("dummy"),
        error(),
        TimeoutError(),
        error(),
    ]
    key = "weather/short_forecast/2026-12-15/2000/59_125.json.gz"
    summary = tmp_path / "summary.json"
    assert not realtime.collect_plan(
        "forecast",
        BASE,
        tmp_path,
        set(),
        [(key, lambda: sources.weather_pages("short_forecast", BASE, 59, 125))],
        summary,
    )
    assert read.call_count == 6 and sleep.call_count == 4
    assert not (tmp_path / key).exists()
    assert json.loads(summary.read_text(encoding="utf-8"))["failed"] == [
        {"key": key, "error": "기상청 응답 오류 03"}
    ]


@pytest.mark.parametrize(
    "failure", [error("10"), error("30"), HTTPError("dummy", 403, "", {}, None)]
)
def test_permanent_weather_errors_stop_immediately(http, failure):
    read, sleep = http
    read.side_effect = [failure]
    with pytest.raises(sources.SourceError):
        sources.weather_pages("observation", BASE, 59, 125)
    read.assert_called_once()
    sleep.assert_not_called()


@pytest.mark.parametrize("outer,expected_budget", [(None, 60), (110.0, 60), (11.0, 1)])
def test_weather_page_uses_shorter_deadline(http, monkeypatch, outer, expected_budget):
    read, sleep = http
    clock = SimpleNamespace(monotonic=Mock(return_value=10.0), sleep=sleep)
    monkeypatch.setattr(time_limit, "time", clock)
    monkeypatch.setattr(sources, "time", clock)

    def delayed_response(*_):
        assert time_limit.remaining_seconds() == expected_budget
        clock.monotonic.return_value += expected_budget - 0.5
        return error()

    read.side_effect = delayed_response
    with time_limit.time_limit(outer):
        with pytest.raises(TimeoutError):
            sources.weather_pages("observation", BASE, 59, 125)
        if outer is not None:
            assert time_limit.remaining_seconds() == outer - clock.monotonic()
    read.assert_called_once()
    sleep.assert_not_called()
    assert time_limit.remaining_seconds() is None


@pytest.mark.parametrize("visible", [True, False])
def test_regular_failure_to_hourly_recovery_and_public_history(
    http, tmp_path, monkeypatch, visible
):
    """재시도 소진 뒤 다음 복구에서 받은 파일이 Drive에 보일 때만 완료로 표시한다."""
    read, _ = http
    read.side_effect = [error()] * 5 + [page(1)]
    grids = tmp_path / "grids.csv"
    grids.write_text("nx,ny\n59,125\n60,127\n", encoding="utf-8")
    monkeypatch.setattr(publish_status, "GRIDS", grids)
    started = BASE.replace(minute=22)
    now = BASE.replace(hour=21, minute=10)
    key = "weather/short_forecast/2026-12-15/2000/59_125.json.gz"
    available = set(recovery.recent_weather_plan(now, grids)) - {key}
    summary = tmp_path / "summary.json"
    assert not realtime.collect(
        "forecast", started, tmp_path / "raw", available, grids, summary
    )
    assert read.call_count == 5
    assert not (tmp_path / "raw" / key).exists()

    run = {
        "run": "42-1",
        "started_at": started.isoformat(),
        "collection": "failure",
        "upload": "success",
        "collection_summary": json.loads(summary.read_bytes()),
    }
    report = tmp_path / "42-1.json"
    report.write_text(json.dumps(run), encoding="utf-8")
    drive = Mock()
    drive.inventory.return_value = set()
    drive.reports.side_effect = lambda kind, day, known: (
        [report] if kind == "forecast" and not known else []
    )

    def listed(product, day, hour):
        prefix = f"weather/{product}/{day}/{hour}/"
        return {k.removeprefix(prefix) for k in available if k.startswith(prefix)}

    drive.weather_files.side_effect = listed

    def history(at):
        day = started.date()
        publish_status.publish_day(drive, tmp_path, day, at)
        payload = json.loads((tmp_path / f"{day}.json").read_bytes())
        snapshot, _ = public_status.decode_day(payload, day)
        [record] = snapshot.runs
        row = workspace._row(record)
        assert row["collection"] == "부분 성공"
        return row["current"]

    assert history(started) == "복구 대기"

    def upload(root, raw):
        assert [p.relative_to(raw).as_posix() for p in raw.rglob("*.json.gz")] == [key]
        data = json.loads(gzip.decompress((raw / key).read_bytes()))
        assert data["pages"][0]["response"] == page(1)
        if visible:
            available.add(key)

    monkeypatch.setattr(
        recovery, "present", lambda root, keys: available.intersection(keys)
    )
    monkeypatch.setattr(recovery, "upload", upload)
    result = recovery.recover("test", recovery.recent_weather_plan(now, grids), now)
    assert read.call_count == 6
    assert len({call.args[1] for call in read.call_args_list}) == 1
    assert result["groups"]["단기예보"]["verified"] == int(visible)
    assert result["remaining"] == ({} if visible else {key: "Drive 업로드 미확인"})
    assert history(now) == ("복구 완료" if visible else "복구 대기")
