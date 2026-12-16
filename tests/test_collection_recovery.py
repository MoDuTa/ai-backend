import asyncio
import io
import json
import zipfile
from datetime import datetime, timedelta
from unittest.mock import Mock

import pytest
from nicegui.testing import user_simulation

from ai_backend.collection import realtime, recovery, sources
from ai_backend.collection.sources import KST, SourceError
from ai_backend.ui import collection_workspace as workspace
from ai_backend.ui import recovery_client as client

NOW = datetime(2026, 12, 14, 17, 2, tzinfo=KST)
DAY = NOW.date()


def pages(when=NOW):
    return [
        {
            "collected_at": when.isoformat(),
            "response": {
                "rentBikeStatus": {
                    "row": [
                        {
                            "stationName": "1. 대여소",
                            "stationId": "ST-1",
                            "parkingBikeTotCnt": 0,
                        }
                    ]
                }
            },
        }
    ]


def test_retry_failed_city_only(tmp_path):
    seoul = Mock(side_effect=[SourceError("HTTP 503"), pages()])
    daejeon = Mock(
        return_value=[
            {
                "collected_at": NOW.isoformat(),
                "response": {
                    "results": [{"id": "A", "name": "역", "parking_count": 1}]
                },
            }
        ]
    )
    sleep = Mock()
    summary = tmp_path / "summary.json"
    assert realtime.collect_plan(
        "inventory",
        NOW,
        tmp_path,
        set(),
        [
            ("seoul/inventory/s.json.gz", seoul),
            ("daejeon/inventory/d.json.gz", daejeon),
        ],
        summary,
        retry_inventory=True,
        clock=lambda: NOW,
        sleep=sleep,
    )
    assert seoul.call_count == 2 and daejeon.call_count == 1
    sleep.assert_called_once_with(15)
    result = json.loads(summary.read_text(encoding="utf8"))
    assert result["written"] == 2 and result["retries"] == {
        "seoul/inventory/s.json.gz": 1
    }


@pytest.mark.parametrize(
    "start,received,calls",
    [
        (NOW.replace(minute=10), NOW, 0),
        (NOW.replace(minute=9, second=55), NOW.replace(minute=10), 1),
        (NOW, NOW.replace(minute=10), 4),
    ],
)
def test_no_cross_slot_writes(tmp_path, start, received, calls):
    read = Mock(return_value=pages(received))
    path = "seoul/inventory/bad.json.gz"
    assert not realtime.collect_plan(
        "inventory",
        NOW,
        tmp_path,
        set(),
        [(path, read)],
        retry_inventory=True,
        clock=lambda: start,
        sleep=lambda _: None,
    )
    assert not (tmp_path / path).exists()
    assert read.call_count == calls


def test_expired_http_deadline_makes_no_request():
    opener = Mock()
    with pytest.raises(SourceError, match="회차 종료"):
        sources.fetch(
            "https://example.invalid",
            opener,
            deadline=datetime.now(KST) - timedelta(seconds=1),
        )
    opener.assert_not_called()


def test_select_actual_issuance_exclude_future_and_partial_slots(tmp_path, monkeypatch):
    grid = tmp_path / "grids.csv"
    grid.write_text("nx,ny\n60,127\n60,127\n", encoding="utf8")
    weather = Mock()
    monkeypatch.setattr(realtime, "weather_pages", weather)
    expected = recovery.plan(DAY - timedelta(days=1), DAY, NOW, grid)
    assert expected["seoul/inventory/2026-12-14/1650.json.gz"] is None
    assert "seoul/inventory/2026-12-14/1700.json.gz" not in expected
    assert expected["daejeon/station_info/2026-12-13.json.gz"] is None
    assert "seoul/hourly_inventory/2026-12-14/1400.json.gz" in expected
    assert "seoul/hourly_inventory/2026-12-14/1500.json.gz" not in expected
    assert "weather/observation/2026-12-14/1600/60_127.json.gz" in expected
    assert "weather/short_forecast/2026-12-14/1700/60_127.json.gz" not in expected
    expected["weather/short_forecast/2026-12-13/2300/60_127.json.gz"]()
    weather.assert_called_once_with(
        "short_forecast", datetime(2026, 12, 13, 23, tzinfo=KST), 60, 127
    )
    with pytest.raises(ValueError):
        recovery.plan(DAY - timedelta(days=7), DAY, NOW)
    with pytest.raises(ValueError):
        recovery.plan(DAY, DAY + timedelta(days=1), NOW)


def test_drive_lookup_handles_same_name_directories_and_errors(monkeypatch):
    base = "weather/observation/2026-12-13/1400/"
    key = base + "60_127.json.gz"
    other = base + "61_127.json.gz"
    tree = {
        "root": [("metadata", "meta"), ("weather", "weather")],
        "meta": [("runs", "reports")],
        "weather": [("observation", "obs")],
        "obs": [("2026-12-13", "day1"), ("2026-12-13", "day2")],
        "day1": [("1400", "first"), ("1400", "second")],
        "day2": [("1400", "third")],
    }

    def directories(parent):
        return [{"Name": name, "ID": folder} for name, folder in tree[parent]]

    def files(command, parent, *args):
        assert (command, args) == ("lsf", ("--files-only",))
        return {
            "first": "60_127.json.gz",
            "second": "61_127.json.gz",
            "third": "60_127.json.gz",
        }[parent]

    monkeypatch.setattr(recovery.Drive, "_directories", staticmethod(directories))
    monkeypatch.setattr(recovery, "rclone", files)
    assert recovery.present("root", {key, other, base + "62_127.json.gz"}) == {
        key,
        other,
    }
    monkeypatch.setattr(recovery, "rclone", Mock(side_effect=OSError()))
    read = Mock()
    report = recovery.recover("root", {key: read}, NOW)
    assert report["status"] == "lookup_failed"
    read.assert_not_called()


def test_missing_only_and_post_upload_confirmation(monkeypatch):
    prefix = "seoul/hourly_inventory/2026-12-13/"
    existing, ok, failed, absent = [prefix + f"0{i}00.json.gz" for i in range(4)]
    inventory = "seoul/inventory/2026-12-13/0340.json.gz"
    skip = Mock(side_effect=AssertionError())

    def hist(clock):
        p = pages()
        row = p[0]["response"].pop("rentBikeStatus")["row"][0]
        row["stationDt"] = "20261213" + clock
        p[0]["response"]["getStationListHist"] = {"row": [row]}
        return p

    expected = {
        existing: skip,
        ok: lambda: hist("01"),
        failed: Mock(side_effect=SourceError("NO DATA")),
        absent: lambda: hist("03"),
        inventory: None,
    }
    monkeypatch.setattr(recovery, "present", Mock(side_effect=[{existing}, {ok}]))

    def upload(root, raw):
        assert {p.relative_to(raw).as_posix() for p in raw.rglob("*.json.gz")} == {
            ok,
            absent,
        }

    monkeypatch.setattr(recovery, "upload", upload)
    report = recovery.recover("root", expected, NOW)
    skip.assert_not_called()
    assert report["remaining"] == {
        failed: "NO DATA",
        absent: "Drive 업로드 미확인",
        inventory: "과거 조회 불가",
    }
    assert report["groups"]["서울 시간별 재고"] == {
        "missing": 3,
        "verified": 1,
        "unavailable": 0,
        "failed": 2,
        "deferred": 0,
    }


def test_dispatch_and_report_are_bound_to_run(monkeypatch):
    today = datetime.now(KST).date()
    monkeypatch.delenv(client.TOKEN, raising=False)
    with pytest.raises(ValueError, match=client.TOKEN):
        client.dispatch(today, today)
    request = Mock(
        side_effect=[
            {"workflow_run_id": 123},
            {"status": "in_progress"},
            {"status": "completed", "run_attempt": 2, "conclusion": "failure"},
            {
                "artifacts": [
                    {"name": "recovery-123-1", "id": 44, "expired": False},
                    {"name": "recovery-123-2", "id": 55, "expired": False},
                ]
            },
            "https://example.invalid/artifact",
        ]
    )
    monkeypatch.setattr(client, "_request", request)
    assert client.dispatch(today, today) == 123
    assert request.call_args.args[1] == {
        "ref": "develop",
        "inputs": {"start": str(today), "end": str(today)},
    }
    assert client.status(123)[1] is None
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr("recovery.json", json.dumps({"groups": {}, "remaining": {}}))
    download = Mock()
    download.return_value.__enter__ = Mock(return_value=download.return_value)
    download.return_value.__exit__ = Mock(return_value=False)
    download.return_value.iter_content.return_value = [buf.getvalue()]
    monkeypatch.setattr(client.requests, "get", download)
    assert client.status(123)[1]["groups"] == {}
    request.assert_called_with("/artifacts/55/zip")
    assert "headers" not in download.call_args.kwargs


@pytest.mark.parametrize("remote", [False, True])
def test_recovery_button(monkeypatch, remote):
    from ai_backend.ui.recovery_queue import Ticket

    dispatch = Mock(
        return_value=Ticket(123, "ops@example.org", NOW, True) if remote else 123
    )
    monkeypatch.setattr(client, "dispatch", dispatch)
    monkeypatch.setattr(workspace, "POLL_SECONDS", 0.01)
    monkeypatch.setattr(
        workspace, "read_public_day", Mock(side_effect=ValueError("게시 대기"))
    )
    monkeypatch.setattr(
        client,
        "status",
        lambda _: (
            "복구 검사 완료",
            {
                "groups": {
                    "서울 시간별 재고": {
                        "missing": 1,
                        "verified": 1,
                        "unavailable": 0,
                        "failed": 0,
                        "deferred": 0,
                    }
                },
                "remaining": {},
            },
        ),
    )

    async def check():
        async with user_simulation(workspace.collection_workspace) as user:
            await user.open("/")
            user.find(marker="collection-recover").click()
            await user.should_see(marker="recovery-summary", retries=60)
            [table] = user.find(marker="recovery-summary").elements
            assert table.rows[0]["kind"] == "서울 시간별 재고"
            assert table.rows[0]["verified"] == 1
            if remote:
                await user.should_see("같은 기간의 기존 요청 조회")
                await user.should_see("ops@example.org")
                await user.should_see("17:02:00 KST")
            dispatch.assert_called_once()

    asyncio.run(check())


def test_recheck_even_when_upload_partially_fails(monkeypatch):
    from subprocess import CalledProcessError

    key = "seoul/station_info/2026-12-14.json.gz"
    monkeypatch.setattr(
        recovery, "present", Mock(side_effect=[set(), set(), set(), {key}])
    )
    monkeypatch.setattr(
        recovery, "upload", Mock(side_effect=CalledProcessError(1, "rclone"))
    )
    assert recovery.recover("root", {key: pages}, NOW)["remaining"] == {
        key: "Drive 전송 실패"
    }
    assert recovery.recover("root", {key: pages}, NOW)["remaining"] == {}


def test_existing_keys_and_timeout_do_not_trigger_requests(monkeypatch):
    key = "seoul/station_info/2026-12-14.json.gz"
    skip = Mock(side_effect=AssertionError())
    monkeypatch.setattr(recovery, "present", Mock(side_effect=[{key}, set(), set()]))
    monkeypatch.setattr(recovery, "upload", skip)
    assert not recovery.recover("root", {key: skip}, NOW)["remaining"]
    assert (
        recovery.recover("root", {key: skip}, NOW, budget_seconds=0)["groups"][
            "서울 대여소 정보"
        ]["deferred"]
        == 1
    )
    skip.assert_not_called()


def test_retry_wait_that_crosses_deadline_aborts_without_call(tmp_path):
    clock = Mock(return_value=NOW)

    def cross_boundary(_):
        clock.return_value = NOW.replace(minute=10)

    read = Mock(side_effect=SourceError("HTTP 500"))
    assert not realtime.collect_plan(
        "inventory",
        NOW,
        tmp_path,
        set(),
        [("seoul/inventory/test.json.gz", read)],
        retry_inventory=True,
        clock=clock,
        sleep=cross_boundary,
    )
    read.assert_called_once_with(deadline=NOW.replace(minute=10))


def test_recovery_cli_writes_summary_for_selected_range(monkeypatch, tmp_path):
    import sys

    today = datetime.now(KST).date()
    report = tmp_path / "recovery.json"
    notes = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(notes))
    monkeypatch.setenv("DRIVE_FOLDER_ID", "test-drive")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "recovery",
            "--start",
            str(today - timedelta(days=1)),
            "--end",
            str(today),
            "--report",
            str(report),
        ],
    )
    monkeypatch.setattr(recovery, "present", lambda root, keys: set(keys))
    monkeypatch.setattr(recovery, "upload", Mock(side_effect=AssertionError()))
    recovery.main()
    result = json.loads(report.read_text(encoding="utf8"))
    assert result["end"] == str(today) and not result["remaining"]
    assert len(result["groups"]) == 8
    assert "서울 시간별 재고" in notes.read_text(encoding="utf8")


def test_inventory_cli_enables_retries(monkeypatch, tmp_path):
    import sys

    mock = Mock(return_value=True)
    monkeypatch.setattr(realtime, "collect", mock)
    monkeypatch.setattr(
        sys, "argv", ["realtime", "inventory", "--output", str(tmp_path)]
    )
    realtime.main()
    assert mock.call_args.kwargs["retry_inventory"] is True


@pytest.mark.parametrize(
    ("stage", "phase"), [("initial", "최초 조회"), ("final", "업로드 후 재조회")]
)
def test_lookup_failure_report_and_dashboard(tmp_path, monkeypatch, stage, phase):
    import subprocess
    import sys

    today = str(datetime.now(KST).date())
    report = tmp_path / "recovery.json"
    summary = tmp_path / "summary.md"
    monkeypatch.setattr(
        sys,
        "argv",
        ["recovery", "--start", today, "--end", today, "--report", str(report)],
    )
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setenv("DRIVE_FOLDER_ID", "root")
    monkeypatch.setattr(
        recovery,
        "plan",
        lambda *_, reserve_weather=False: {"seoul/station_info/example.json.gz": pages},
    )
    responses = [subprocess.CalledProcessError(3, "private-command")]
    if stage == "final":
        responses.insert(0, set())
    monkeypatch.setattr(recovery, "present", Mock(side_effect=responses))
    transfer = Mock()
    monkeypatch.setattr(recovery, "upload", transfer)
    with pytest.raises(SystemExit) as exit_info:
        recovery.main()
    assert exit_info.value.code == 1
    assert transfer.call_count == int(stage == "final")
    data = json.loads(report.read_text(encoding="utf8"))
    assert data["stage"] == stage and data["status"] == "lookup_failed"
    assert data["groups"] == data["remaining"] == {}
    assert phase in data["message"] and "private-command" not in report.read_text(
        encoding="utf8"
    )
    assert data["message"] in summary.read_text(encoding="utf8")
    monkeypatch.setattr(
        client,
        "_request",
        Mock(
            side_effect=[
                {"status": "completed", "run_attempt": 1, "conclusion": "failure"},
                {"artifacts": [{"name": "recovery-123-1", "id": 1, "expired": False}]},
                "https://example.invalid/zip",
            ]
        ),
    )
    monkeypatch.setattr(client, "_download", lambda _: data)
    with pytest.raises(ValueError, match=phase):
        client.status(123)


def test_recovery_deadline_inside_batch_keeps_completed_and_defers_queue(monkeypatch):
    from types import SimpleNamespace

    from ai_backend.collection import time_limit

    # 큐 대기 검증은 작업 시작 순서가 스레드 스케줄링에 의존하지 않게 한다.
    executor = realtime.ThreadPoolExecutor
    monkeypatch.setattr(
        realtime, "ThreadPoolExecutor", lambda **_: executor(max_workers=1)
    )
    # 첫 작업 중 예산을 소진한다. 이미 큐에 들어간 나머지 99개도 조회하지 않는다.
    clock = SimpleNamespace(monotonic=Mock(return_value=100.0))
    for module in (recovery, realtime, time_limit):
        monkeypatch.setattr(module, "time", clock)

    def first():
        assert time_limit.remaining_seconds() == 10
        clock.monotonic.return_value = 110.0
        return pages()

    prefix = "seoul/station_info/"
    key = prefix + "first.json.gz"
    skip = Mock(side_effect=AssertionError())
    expected = {key: first, **{prefix + str(i) + ".json.gz": skip for i in range(199)}}
    budgets = []

    def present(root, keys):
        budgets.append(time_limit.remaining_seconds())
        return set() if len(budgets) == 1 else {key}

    def upload(root, folder):
        assert (folder / key).is_file()
        budgets.append(time_limit.remaining_seconds())
        clock.monotonic.return_value += 50

    monkeypatch.setattr(recovery, "present", present)
    monkeypatch.setattr(recovery, "upload", upload)
    result = recovery.recover("root", expected, NOW, budget_seconds=10)
    assert budgets == [10, 120, 430]
    assert time_limit.remaining_seconds() is None
    group = result["groups"]["서울 대여소 정보"]
    assert group["verified"] == 1 and group["deferred"] == 199 and group["failed"] == 0
    assert len(result["remaining"]) == 199
    skip.assert_not_called()


def test_http_timeout_and_retry_are_limited_by_budget(monkeypatch):
    from types import SimpleNamespace

    from ai_backend.collection import time_limit

    clock = SimpleNamespace(monotonic=Mock(return_value=1.5))
    monkeypatch.setattr(time_limit, "time", clock)
    opener = Mock(side_effect=TimeoutError())
    with time_limit.time_limit(2.0), pytest.raises(TimeoutError):
        sources.fetch("https://example.invalid", opener)
    opener.assert_called_once_with("https://example.invalid", timeout=0.5)


def test_blocked_response_does_not_hold_up_recovery_report(tmp_path, monkeypatch):
    import sys
    from functools import partial
    from threading import Event

    # 보고서가 생성될 때까지 본문을 주지 않는다. 실패 시에도 테스트는 종료한다.
    reading, release, closed = Event(), Event(), Event()

    class SlowResponse(io.BytesIO):
        def read(self, *args):
            reading.set()
            release.wait(5)
            return super().read(*args)

        def close(self):
            super().close()
            closed.set()

    url = "https://example.invalid"
    key = "seoul/station_info/example.json.gz"
    opener = Mock(
        return_value=SlowResponse(json.dumps(pages()[0]["response"]).encode())
    )
    report = tmp_path / "recovery.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["recovery", "--start", str(DAY), "--end", str(DAY), "--report", str(report)],
    )
    monkeypatch.setenv("DRIVE_FOLDER_ID", "root")
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setattr(
        recovery,
        "plan",
        lambda *_, reserve_weather=False: {key: lambda: [sources.fetch(url, opener)]},
    )
    monkeypatch.setattr(
        recovery, "recover", partial(recovery.recover, budget_seconds=0.5)
    )
    monkeypatch.setattr(recovery, "present", Mock(return_value=set()))
    upload = Mock()
    monkeypatch.setattr(recovery, "upload", upload)
    try:
        with pytest.raises(SystemExit) as exit_info:
            recovery.main()
        assert exit_info.value.code == 1
        assert reading.is_set() and not closed.is_set()
        data = json.loads(report.read_text(encoding="utf8"))
        assert data["remaining"] == {key: "TimeoutError"}
        group = data["groups"]["서울 대여소 정보"]
        assert group["failed"] == 1 and group["verified"] == 0
    finally:
        release.set()
    assert closed.wait(2)
    opener.assert_called_once()
    upload.assert_not_called()


def test_recovery_rejects_body_completed_at_deadline(monkeypatch):
    from types import SimpleNamespace

    from ai_backend.collection import time_limit

    clock = SimpleNamespace(monotonic=Mock(return_value=1.0))
    monkeypatch.setattr(time_limit, "time", clock)

    class LateResponse(io.BytesIO):
        def read(self, *args):
            clock.monotonic.return_value = 2.0
            return super().read(*args)

    opener = Mock(return_value=LateResponse(b'{"ok":true}'))
    with time_limit.time_limit(2.0), pytest.raises(TimeoutError):
        sources.fetch("https://example.invalid", opener)
    opener.assert_called_once()


def test_rclone_deadline_limits_each_subprocess(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from ai_backend.collection import time_limit

    clock = SimpleNamespace(monotonic=Mock(return_value=10))
    monkeypatch.setattr(time_limit, "time", clock)
    runner = Mock()
    monkeypatch.setattr(recovery.subprocess, "run", runner)
    with time_limit.time_limit(15):
        recovery.rclone("lsjson", "root", "--dirs-only")
        assert runner.call_args.kwargs["timeout"] == 5
        clock.monotonic.return_value = 14
        recovery.upload("root", tmp_path)
        assert runner.call_args.kwargs["timeout"] == 1
        clock.monotonic.return_value = 15
        with pytest.raises(TimeoutError):
            recovery.rclone("lsf", "root", "--files-only")
        assert runner.call_count == 2


def test_upload_timeout_rechecks_and_reports_unconfirmed_file(monkeypatch):
    from subprocess import TimeoutExpired

    key = "seoul/station_info/2026-12-14.json.gz"
    monkeypatch.setattr(recovery, "present", Mock(side_effect=[set(), set()]))
    monkeypatch.setattr(
        recovery, "upload", Mock(side_effect=TimeoutExpired("rclone", 10))
    )
    report = recovery.recover("root", {key: pages}, NOW)
    assert report["remaining"] == {key: "Drive 전송 시간 초과"}
    assert report["groups"]["서울 대여소 정보"]["failed"] == 1


def test_final_timeout_records_deferred_without_inventing_counts(monkeypatch):
    from subprocess import TimeoutExpired

    key = "seoul/station_info/2026-12-14.json.gz"
    monkeypatch.setattr(
        recovery, "present", Mock(side_effect=[set(), TimeoutExpired("rclone", 1)])
    )
    report = recovery.recover("root", {key: pages}, NOW, budget_seconds=0)
    assert report["stage"] == "final" and report["deferred"] == [key]
    assert "시간 초과" in report["message"]
    assert not report["groups"] and not report["remaining"]
