"""최초 수집 기록과 이후 Drive 대조 결과는 서로 독립적이다."""

import asyncio
import json
import sys
from datetime import datetime, timedelta
from unittest.mock import Mock

import pytest
from nicegui import ui
from nicegui.testing import user_simulation

from ai_backend.collection import public_status, publish_status, realtime, recovery
from ai_backend.collection.sources import KST, SourceError
from ai_backend.ui import collection_workspace as workspace

START = datetime(2026, 12, 15, 0, 42, tzinfo=KST)
DAY = START.date()


def report(kind="weather"):
    return {
        "kind": kind,
        "run": "123-1",
        "started_at": START.replace(minute=39).isoformat(),
        "collection": "failure",
        "upload": "success",
        "collection_summary": {
            "started_at": START.isoformat(),
            "planned": 4 if kind == "weather" else 2,
            "grid_sha256": realtime.grid_fingerprint(
                ["60_127.json.gz", "61_127.json.gz"]
            ),
            "written": 1 if kind == "weather" else 0,
            "skipped": 1,
            "failed": [{"key": "private", "error": "private"}]
            * (2 if kind == "weather" else 1),
        },
    }


@pytest.fixture
def grids(tmp_path, monkeypatch):
    path = tmp_path / "grids.csv"
    path.write_text("nx,ny\n60,127\n61,127\n", encoding="utf-8")
    monkeypatch.setattr(publish_status, "GRIDS", path)
    return path


@pytest.mark.parametrize("kind", ["weather", "forecast"])
def test_custom_grid_plan_must_match_before_checking_drive(
    kind, grids, tmp_path, monkeypatch
):
    summary = tmp_path / "summary.json"
    existing = tmp_path / "existing.txt"
    keys = [key for key, _ in realtime.tasks(kind, START, grids)]
    existing.write_text("\n".join(keys), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "realtime",
            kind,
            "--started-at",
            START.isoformat(),
            "--grids",
            str(grids),
            "--output",
            str(tmp_path),
            "--existing",
            str(existing),
            "--summary",
            str(summary),
        ],
    )
    realtime.main()
    counts = json.loads(summary.read_bytes())
    assert counts["skipped"] == len(keys)
    record = report(kind)
    record["collection_summary"]["grid_sha256"] = counts["grid_sha256"]
    run = public_status.public_run(record, kind, DAY)
    drive = Mock()
    drive.weather_files.return_value = {
        "60_127.json.gz",
        "61_127.json.gz",
        "62_127.json.gz",
    }
    grids.write_text("nx,ny\n61,127\n60,127\n61,127\n", encoding="utf-8")
    publish_status.check_weather(drive, run, START)
    assert workspace._row(run)["current"] == "복구 완료"

    drive.weather_files.reset_mock()
    grids.write_text("nx,ny\n60,127\n62,127\n", encoding="utf-8")
    publish_status.check_weather(drive, run, START)
    drive.weather_files.assert_not_called()
    assert "weather_check" not in run
    assert workspace._row(run)["current"] == "미확인"


@pytest.mark.parametrize("digest", [None, "invalid", "a" * 63, 123])
def test_unverified_grid_cannot_reuse_cached_completion(grids, digest):
    record = report()
    summary = record["collection_summary"]
    summary.pop("grid_sha256")
    if digest is not None:
        summary["grid_sha256"] = digest
    record["weather_check"] = {"present": 4, "expected": 4, "unavailable": 0}
    run = public_status.public_run(record, "weather", DAY, published=True)
    assert "grid_sha256" not in run["collection_summary"]
    assert "weather_check" not in run
    drive = Mock()
    publish_status.check_weather(drive, run, START)
    drive.weather_files.assert_not_called()
    assert workspace._row(run)["current"] == "미확인"


def test_republish_tracks_actual_base_and_preserves_original_failure(tmp_path, grids):
    source = tmp_path / "123-1.json"
    source.write_text(json.dumps(report()), encoding="utf-8")
    files = {
        ("observation", "2026-12-15", "0000"): {"60_127.json.gz"},
        ("ultra_short_forecast", "2026-12-14", "2300"): {
            "60_127.json.gz",
            "extra.json.gz",
        },
    }
    drive = Mock()
    drive.inventory.return_value = set()
    drive.weather_files.side_effect = lambda *parts: files[parts]
    drive.reports.side_effect = lambda kind, day, known: (
        [source] if kind == "weather" and "123-1" not in known else []
    )
    path = tmp_path / f"{DAY}.json"

    def publish(now):
        publish_status.publish_day(drive, tmp_path, DAY, now)
        data = path.read_text(encoding="utf-8")
        assert all(secret not in data for secret in ("private", "json.gz", "60_127"))
        snapshot, _ = public_status.decode_day(json.loads(data), DAY)
        [run] = snapshot.runs
        row = workspace._row(run)
        assert row["collection"] == "부분 성공"
        assert row["counts"] == "1 / 1 / 2"
        return row["current"], row["coverage"]

    assert publish(START) == ("복구 대기", "2/4건 확보 · 대기 2건")
    # 이전 v1 보관본은 수집 기준 시각이 없어 원본 보고서를 한 번 다시 읽는다.
    old = json.loads(path.read_bytes())
    old["runs"][0]["collection_summary"].pop("started_at")
    path.write_text(json.dumps(old), encoding="utf-8")
    assert publish(START + timedelta(days=1)) == (
        "복구 대기",
        "2/4건 확보 · 대기 1건 · 불가 1건",
    )
    source.unlink()
    files[("ultra_short_forecast", "2026-12-14", "2300")].add("61_127.json.gz")
    assert publish(START + timedelta(days=1)) == ("복구 불가", "3/4건 확보 · 불가 1건")
    files[("observation", "2026-12-15", "0000")].add("61_127.json.gz")
    assert publish(START + timedelta(days=1)) == ("복구 완료", "4/4건 확보")
    drive.weather_files.side_effect = OSError("private")
    assert publish(START + timedelta(days=1)) == ("미확인", "")


def test_forecast_not_expired_and_duplicate_folder_ids(monkeypatch, grids):
    drive = publish_status.Drive("root")
    drive.folders = Mock(return_value=["a", "b"])
    listing = Mock(return_value="60_127.json.gz\n")
    monkeypatch.setattr(publish_status, "rclone", listing)
    run = public_status.public_run(report("forecast"), "forecast", DAY)
    publish_status.check_weather(drive, run, START + timedelta(days=2))
    drive.folders.assert_called_once_with(
        "weather", "short_forecast", "2026-12-14", "2300"
    )
    assert listing.call_count == 2
    assert workspace._row(run)["current"] == "복구 대기"
    assert run["weather_check"] == {"expected": 2, "present": 1, "unavailable": 0}


@pytest.mark.parametrize("present,unavailable", [(True, 0), (-1, 0), (3, 2), (4, -1)])
def test_invalid_check_cannot_claim_recovery(present, unavailable):
    record = report()
    record["weather_check"] = {
        "present": present,
        "unavailable": unavailable,
        "expected": 4,
    }
    run = public_status.public_run(record, "weather", DAY, published=True)
    assert workspace._row(run)["current"] == "미확인"


def test_history_filter_and_partial_recovery(monkeypatch):
    run = public_status.public_run(report(), "weather", DAY)
    run["weather_check"] = {"expected": 4, "present": 3, "unavailable": 0}
    payload = {
        "version": 1,
        "checked_at": START.isoformat(),
        "date_kst": str(DAY),
        "present": {"seoul": [], "daejeon": []},
        "unreadable": 0,
        "runs": [
            run,
            {"run": "124-1", "started_at": START.isoformat(), "kind": "inventory"},
        ],
    }
    monkeypatch.setattr(
        workspace, "read_public_day", lambda _: public_status.decode_day(payload, DAY)
    )

    async def page():
        await workspace.collection_workspace()()

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("부분 복구")
            await user.should_see("3/4건 확보 · 대기 1건")
            [table] = user.find(marker="collection-history").elements
            assert len(table.rows) == 2
            [toggle] = user.find(kind=ui.switch, content="기상만 보기").elements
            with user:
                toggle.set_value(True)
                assert [r["run"] for r in table.rows] == ["123-1"]
                toggle.set_value(False)
                assert len(table.rows) == 2

    asyncio.run(check())


def test_manual_report_distinguishes_expired_observation_from_transient_errors(
    monkeypatch,
):
    monkeypatch.setattr(
        recovery, "datetime", Mock(wraps=datetime, now=Mock(return_value=START))
    )
    old = "weather/observation/2026-12-14/0000/60_127.json.gz"
    recent = "weather/observation/2026-12-14/0100/60_127.json.gz"
    forecast = "weather/short_forecast/2026-12-13/2300/60_127.json.gz"
    monkeypatch.setattr(recovery, "present", lambda *_: set())
    expected = {
        old: Mock(side_effect=SourceError("기상청 응답 오류 10")),
        recent: Mock(side_effect=SourceError("기상청 응답 오류 10")),
        forecast: Mock(side_effect=SourceError("기상청 응답 오류 03")),
    }
    result = recovery.recover("root", expected, START)
    obs = result["groups"]["기상 실황"]
    assert obs["unavailable"] == obs["failed"] == 1
    assert "조회 기한 경과" in result["remaining"][old]
    assert result["groups"]["단기예보"]["failed"] == 1
    assert result["remaining"][forecast] == "기상청 응답 오류 03"


def test_upload_failure_requires_drive_confirmation_and_full_failure_is_not_partial(
    grids,
):
    run = public_status.public_run(report(), "weather", DAY)
    run.update(upload="failure")
    run["collection_summary"].update(written=0, skipped=0, failed=4)
    assert workspace._row(run)["collection"] == "실패"
    assert workspace._row(run)["current"] == "미확인"
    drive = Mock()
    drive.weather_files.return_value = {"60_127.json.gz", "61_127.json.gz"}
    publish_status.check_weather(drive, run, START)
    row = workspace._row(run)
    assert (row["upload"], row["current"]) == ("실패", "복구 완료")
    run["collection_summary"]["planned"] = 6
    publish_status.check_weather(drive, run, START)
    assert workspace._row(run)["current"] == "미확인"
