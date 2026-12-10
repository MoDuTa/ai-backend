"""HTTP 본문이 선언한 길이보다 짧게 도착하는 경우의 수집기 동작."""

import io
import json
from datetime import datetime
from http.client import HTTPResponse
from pathlib import Path
from unittest.mock import Mock

from ai_backend.collection import realtime, sources


def response(body, length):
    socket = Mock()
    socket.makefile.return_value = io.BytesIO(
        f"HTTP/1.1 200 OK\r\nContent-Length: {length}\r\n\r\n".encode() + body
    )
    result = HTTPResponse(socket)
    result.begin()
    return result


def test_truncated_response_recovers_on_retry(monkeypatch):
    complete = b'{"ok":true}'
    open_url = Mock(
        side_effect=[
            response(complete[:5], len(complete)),
            response(complete, len(complete)),
        ]
    )
    monkeypatch.setattr(sources.time, "sleep", lambda _: None)
    assert sources.fetch("https://example.invalid", open_url)["response"] == {
        "ok": True
    }
    assert open_url.call_count == 2


def test_three_truncated_responses_are_reported_for_the_failed_key(
    tmp_path, monkeypatch
):
    open_url = Mock(side_effect=[response(b'{"', 10) for _ in range(3)])
    monkeypatch.setattr(sources, "urlopen", open_url)
    monkeypatch.setattr(sources.time, "sleep", lambda _: None)
    monkeypatch.setenv("SEOUL_API_KEY", "dummy")
    now = datetime.fromisoformat("2026-12-10T07:14:00+09:00")
    grids = Path(realtime.__file__).with_name("grids.csv")
    seoul, daejeon = dict(realtime.tasks("inventory", now, grids))
    summary = tmp_path / "summary.json"
    assert not realtime.collect("inventory", now, tmp_path, {daejeon}, grids, summary)
    assert open_url.call_count == 3
    assert not (tmp_path / seoul).exists()
    (report,) = tmp_path.glob("metadata/failures/inventory/*/*.json")
    for path in (report, summary):
        assert json.loads(path.read_text(encoding="utf-8"))["failed"] == [
            {"key": seoul, "error": "IncompleteRead"}
        ]
