"""실시간 수집을 건드리지 않고 최근 24시간 기상 누락만 복구한다."""

import gzip
import json
import sys
from datetime import datetime, timedelta
from unittest.mock import Mock

import pytest

from ai_backend.collection import realtime, recovery
from ai_backend.collection.sources import KST, SourceError

NOW = datetime(2026, 12, 15, 0, 10, tzinfo=KST)


def observation_reader(hour):
    return Mock(
        return_value=[
            {
                "collected_at": NOW.isoformat(),
                "response": {
                    "response": {
                        "body": {
                            "items": {
                                "item": [
                                    {
                                        "baseDate": "20261214",
                                        "baseTime": hour,
                                        "nx": 60,
                                        "ny": 127,
                                        "category": "T1H",
                                        "obsrValue": "1.2",
                                    }
                                ]
                            }
                        }
                    }
                },
            }
        ]
    )


@pytest.fixture
def grids(tmp_path):
    path = tmp_path / "grids.csv"
    path.write_text("nx,ny\n60,127\n60,127\n67,102\n", encoding="utf-8")
    return path


def test_recent_weather_rolls_over_midnight_oldest_observations_first(
    grids, monkeypatch
):
    weather = Mock()
    monkeypatch.setattr(realtime, "weather_pages", weather)
    expected = recovery.recent_weather_plan(NOW, grids)
    # 00:10 기준 전날 00시 발표분은 24시간을 넘겼고 오늘 00시 발표분은 아직 이르다.
    assert len(expected) == (23 * 2 + 8) * 2
    assert all(key.startswith("weather/") for key in expected)
    assert len(set(expected)) == len(expected)
    keys = list(expected)
    assert keys[0] == "weather/observation/2026-12-14/0100/60_127.json.gz"
    assert keys[45] == "weather/observation/2026-12-14/2300/67_102.json.gz"
    assert all(k.startswith("weather/observation/") for k in keys[:46])
    assert "weather/short_forecast/2026-12-14/2300/60_127.json.gz" in expected
    assert "weather/ultra_short_forecast/2026-12-14/2300/67_102.json.gz" in expected
    assert not any("/0000/" in k for k in keys)
    weather.assert_not_called()
    expected[keys[0]]()
    weather.assert_called_once_with(
        "observation", datetime(2026, 12, 14, 1, tzinfo=KST), 60, 127
    )


@pytest.mark.parametrize(
    "product,ready",
    [
        ("observation", (3, 2)),
        ("ultra_short_forecast", (3, 2)),
        ("short_forecast", (2, 32)),
    ],
)
def test_delayed_runner_waits_for_normal_upload(grids, product, ready):
    now = NOW.replace(hour=ready[0], minute=ready[1])
    key = f"weather/{product}/2026-12-15/0200/60_127.json.gz"
    assert key not in recovery.recent_weather_plan(now - timedelta(seconds=1), grids)
    assert key in recovery.recent_weather_plan(now, grids)


def test_hourly_cli_only_requests_missing_and_verifies_in_drive(tmp_path, monkeypatch):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW

    monkeypatch.setattr(recovery, "datetime", Clock)
    report = tmp_path / "recovery.json"
    summary = tmp_path / "summary.md"
    monkeypatch.setattr(
        sys, "argv", ["recovery", "--weather-only", "--report", str(report)]
    )
    monkeypatch.setenv("DRIVE_FOLDER_ID", "test")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    missing = "weather/observation/2026-12-14/1300/60_127.json.gz"
    uploaded = set()

    def present(root, keys):
        assert root == "test"
        if not uploaded:
            assert len(keys) == (23 * 2 + 8) * 53
            assert missing in keys
            return set(keys) - {missing}
        assert set(keys) == {missing}
        return uploaded

    def upload(root, raw):
        assert root == "test"
        for path in raw.rglob("*.json.gz"):
            data = json.loads(gzip.decompress(path.read_bytes()))
            assert data["pages"] == read.return_value
            uploaded.add(path.relative_to(raw).as_posix())

    read = observation_reader("1300")
    monkeypatch.setattr(realtime, "weather_pages", read)
    monkeypatch.setattr(recovery, "present", present)
    monkeypatch.setattr(recovery, "upload", upload)
    recovery.main()
    read.assert_called_once_with(
        "observation", NOW.replace(day=14, hour=13, minute=0), 60, 127
    )
    assert uploaded == {missing}
    result = json.loads(report.read_text(encoding="utf-8"))
    assert result["window_start_kst"] == (NOW - timedelta(hours=24)).isoformat()
    assert result["window_end_kst"] == NOW.isoformat()
    assert set(result["groups"]) == {"기상 실황", "초단기예보", "단기예보"}
    assert result["groups"]["기상 실황"]["verified"] == 1
    assert not result["remaining"]
    assert "최근 24시간" in summary.read_text(encoding="utf-8")

    # 같은 회차가 다시 실행되면 Drive 확인만 하고 API 호출과 업로드를 생략한다.
    read.reset_mock()
    monkeypatch.setattr(recovery, "present", lambda root, keys: set(keys))
    transfer = Mock()
    monkeypatch.setattr(recovery, "upload", transfer)
    recovery.main()
    read.assert_not_called()
    transfer.assert_not_called()
    groups = json.loads(report.read_text(encoding="utf-8"))["groups"]
    assert all(counts["missing"] == 0 for counts in groups.values())


@pytest.mark.parametrize("seconds,expired", [(-1, False), (0, True), (60, True)])
def test_code_10_uses_decision_time_without_shifting_plan(
    tmp_path, monkeypatch, seconds, expired
):
    started = NOW.replace(minute=59)
    boundary = NOW.replace(hour=1, minute=0)
    checked = boundary + timedelta(seconds=seconds)
    clock = Mock(wraps=datetime)
    clock.now.return_value = started
    monkeypatch.setattr(recovery, "datetime", clock)
    report = tmp_path / "report.json"
    monkeypatch.setattr(
        sys, "argv", ["recovery", "--weather-only", "--report", str(report)]
    )
    monkeypatch.setenv("DRIVE_FOLDER_ID", "test")
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    missing = "weather/observation/2026-12-14/0100/60_127.json.gz"

    def present(root, keys):
        # 최초 Drive 조회가 끝나는 사이에 실황의 조회 기한에 도달할 수 있다.
        clock.now.return_value = checked
        return set(keys) - {missing}

    monkeypatch.setattr(recovery, "present", present)
    read = Mock(side_effect=SourceError("기상청 응답 오류 10"))
    monkeypatch.setattr(realtime, "weather_pages", read)
    if expired:
        recovery.main()
    else:
        with pytest.raises(SystemExit) as error:
            recovery.main()
        assert error.value.code == 1

    read.assert_called_once_with("observation", boundary - timedelta(days=1), 60, 127)
    result = json.loads(report.read_bytes())
    assert result["window_end_kst"] == started.isoformat()
    assert result["checked_at"] == checked.isoformat()
    obs = result["groups"]["기상 실황"]
    assert obs["unavailable"] == int(expired)
    assert obs["failed"] == int(not expired)
    assert ("조회 기한 경과" in result["remaining"][missing]) == expired


@pytest.mark.parametrize(
    "args", [[], ["--start", "2026-12-15"], ["--weather-only", "--end", "2026-12-15"]]
)
def test_cli_does_not_mix_manual_dates_and_recent_weather(monkeypatch, tmp_path, args):
    monkeypatch.setattr(
        sys, "argv", ["recovery", *args, "--report", str(tmp_path / "report.json")]
    )
    with pytest.raises(SystemExit) as exc:
        recovery.main()
    assert exc.value.code == 2


def test_manual_recent_lookup_and_collection_have_separate_shared_limits(monkeypatch):
    from types import SimpleNamespace

    from ai_backend.collection import time_limit

    clock = SimpleNamespace(monotonic=Mock(return_value=0.0))
    for module in (recovery, time_limit):
        monkeypatch.setattr(module, "time", clock)
    urgent = "weather/observation/2026-12-14/0100/60_127.json.gz"
    later = "weather/observation/2026-12-14/0200/60_127.json.gz"
    expected = {later: Mock(), urgent: Mock()}
    calls = []

    def present(root, keys):
        calls.append(("check", set(keys), time_limit.remaining_seconds()))
        if len(calls) == 1:
            clock.monotonic.return_value += 305
            return set()
        if len(calls) == 3:
            clock.monotonic.return_value += 45
            return set()
        return set(keys)

    def collect(kind, now, raw, existing, batch, summary, until):
        calls.append(("collect", {k for k, _ in batch}, until - clock.monotonic()))
        clock.monotonic.return_value += 100
        summary.write_text(json.dumps({"failed": [], "deferred": [], "written": 1}))

    monkeypatch.setattr(recovery, "present", present)
    monkeypatch.setattr(recovery, "collect_plan", collect)
    monkeypatch.setattr(recovery, "upload", Mock())
    report = recovery.recover(
        "root", expected, NOW, budget_seconds=300, lookup_seconds=360
    )
    assert calls == [
        ("check", {urgent}, 360),
        ("collect", {urgent}, 300),
        ("check", {later}, 55),
        ("collect", {later}, 200),
        ("check", {urgent, later}, 580),
    ]
    assert report["groups"]["기상 실황"]["verified"] == 2


def test_recent_lookup_timeout_does_not_assume_missing_files(monkeypatch):
    from types import SimpleNamespace

    from ai_backend.collection import time_limit

    clock = SimpleNamespace(monotonic=Mock(return_value=0.0))
    for module in (recovery, time_limit):
        monkeypatch.setattr(module, "time", clock)

    def slow(*args):
        clock.monotonic.return_value = 361
        return set()

    monkeypatch.setattr(recovery, "present", slow)
    read = Mock()
    key = "weather/observation/2026-12-14/0100/60_127.json.gz"
    result = recovery.recover(
        "root", {key: read}, NOW, budget_seconds=300, lookup_seconds=360
    )
    assert result["status"] == "lookup_failed" and result["stage"] == "initial"
    read.assert_not_called()


@pytest.mark.parametrize("verification", ["verified", "absent", "timeout"])
def test_second_lookup_failure_preserves_first_upload(monkeypatch, verification):
    urgent = "weather/observation/2026-12-14/0100/60_127.json.gz"
    later = "weather/observation/2026-12-14/0200/60_127.json.gz"
    checked = {"verified": {urgent}, "absent": set(), "timeout": TimeoutError()}
    lookup = Mock(side_effect=[set(), TimeoutError(), checked[verification]])
    transfer = Mock()
    monkeypatch.setattr(recovery, "present", lookup)
    monkeypatch.setattr(recovery, "upload", transfer)
    read = observation_reader("0100")
    result = recovery.recover(
        "root", {urgent: read, later: read}, NOW, lookup_seconds=360
    )
    transfer.assert_called_once()
    read.assert_called_once()
    assert lookup.call_args.args[1] == {urgent}
    assert result["status"] == "lookup_failed" and result["stage"] == "next"
    assert result["unchecked"] == [later]
    assert result["attempted"] == result["upload_attempts"] == [urgent]
    assert result["verified_uploads"] == (
        [urgent] if verification == "verified" else []
    )
    assert result["unconfirmed_uploads"] == (
        [] if verification == "verified" else [urgent]
    )
    assert "후속 묶음 조회" in result["message"]
    assert ("업로드 후 재조회" in result["message"]) == (verification == "timeout")
