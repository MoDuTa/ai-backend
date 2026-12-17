"""공유 서버의 수동 복구 제한과 정기 기상 복구의 파일 경계를 확인한다."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml
from test_drive_jobs import memory as memory  # noqa: PLC0414
from test_drive_jobs import store as store  # noqa: PLC0414

from ai_backend.collection import recovery
from ai_backend.collection.sources import KST
from ai_backend.ui import recovery_client as client
from ai_backend.ui import recovery_queue
from ai_backend.ui.recovery_queue import RecoveryQueue

ADMIN = "alice@example.org"
OTHER = "bob@example.org"
TEAM = frozenset((ADMIN, OTHER))
TODAY = datetime.now(KST).date()


@pytest.fixture
def api(monkeypatch, store):
    monkeypatch.setattr(recovery_queue, "open_store", lambda: nullcontext(store))
    runs = []
    posts = []

    def request(url, payload=None):
        if payload is None:
            assert "event=workflow_dispatch" in url and "branch=develop" in url
            return {"total_count": len(runs), "workflow_runs": runs}
        assert url.endswith("/dispatches") and payload["ref"] == "develop"
        assert ADMIN not in str(payload) and OTHER not in str(payload)
        posts.append(payload["inputs"])
        return {"workflow_run_id": len(posts)}

    monkeypatch.setenv(client.TOKEN, "test-secret")
    monkeypatch.setattr(client, "REMOTE_QUEUE", RecoveryQueue())
    monkeypatch.setattr(client, "_request", request)
    return runs, posts


def submit(day=TODAY, owner=ADMIN):
    return client.dispatch(day, day, owner, TEAM)


def entry(i, day, owner="", state="queued", minutes=1):
    title = f"누락 검사 및 복구 {day} ~ {day} (KST)"
    if owner:
        title += f" · op-{owner}"
    return {
        "id": i,
        "created_at": (datetime.now(KST) - timedelta(minutes=minutes)).isoformat(),
        "status": state,
        "display_title": title,
    }


def test_duplicate_sessions_reuse_one_run_and_survive_restart(api, monkeypatch):
    runs, posts = api
    with ThreadPoolExecutor(max_workers=2) as pool:
        replies = list(pool.map(submit, [TODAY, TODAY]))
    assert len(posts) == 1
    assert {r.run_id for r in replies} == {1}
    assert {r.duplicate for r in replies} == {False, True}
    assert submit(owner=OTHER).requester == ADMIN
    runs.append(entry(1, TODAY, posts[0]["operator_key"], "in_progress"))
    monkeypatch.setattr(client, "REMOTE_QUEUE", RecoveryQueue())
    assert submit().duplicate
    yesterday = TODAY - timedelta(days=1)
    with pytest.raises(ValueError, match="진행 중"):
        submit(yesterday)
    runs[0]["status"] = "completed"
    with pytest.raises(ValueError, match="5분"):
        submit(yesterday)
    runs[0]["created_at"] = (datetime.now(KST) - timedelta(minutes=5)).isoformat()
    assert submit(yesterday).run_id == 2


def test_lost_response_remains_pending_until_exact_run_is_visible(api, monkeypatch):
    runs, posts = api
    original = client._request

    def lost(url, payload=None):
        result = original(url, payload)
        if payload is not None:
            raise ValueError("응답 유실")
        return result

    monkeypatch.setattr(client, "_request", lost)
    with pytest.raises(ValueError, match="미확정"):
        submit()
    monkeypatch.setattr(client, "REMOTE_QUEUE", RecoveryQueue())
    monkeypatch.setattr(client, "_request", original)
    # 같은 기간과 운영자라도 이전 완료 실행으로 새 요청을 해제할 수 없다.
    owner = posts[0]["operator_key"]
    runs.append(entry(10, TODAY, owner.split(".")[0], "completed", minutes=10))
    for day, user in [
        (TODAY, ADMIN),
        (TODAY, OTHER),
        (TODAY - timedelta(days=1), ADMIN),
    ]:
        with pytest.raises(ValueError, match="미확정"):
            submit(day, user)
    runs.append(entry(11, TODAY, owner, "in_progress"))
    ticket = submit()
    assert ticket.duplicate and ticket.run_id == 11 and len(posts) == 1
    runs[-1]["status"] = "completed"
    runs[-1]["created_at"] = (datetime.now(KST) - timedelta(minutes=6)).isoformat()
    assert not submit().duplicate and len(posts) == 2


def test_restart_before_history_visible_reuses_acknowledged_id(api, monkeypatch):
    _, posts = api
    assert not submit().duplicate
    monkeypatch.setattr(client, "REMOTE_QUEUE", RecoveryQueue())
    repeat = submit()
    assert repeat.duplicate and repeat.run_id == 1 and len(posts) == 1


def test_explicit_rejection_releases_pending(api, monkeypatch):
    original = client._request

    def rejected(url, payload=None):
        if payload:
            raise recovery_queue.DispatchRejected("거절")
        return original(url)

    with monkeypatch.context() as patch:
        patch.setattr(client, "_request", rejected)
        with pytest.raises(ValueError, match="거절"):
            submit()
    assert not submit().duplicate


def test_drive_reservation_failure_prevents_post(api, monkeypatch, store):
    from ai_backend.drive.auth import DriveError

    _, posts = api
    monkeypatch.setattr(
        store, "append_json", Mock(side_effect=DriveError("접수 저장 실패"))
    )
    with pytest.raises(DriveError):
        submit()
    assert not posts


def test_waiting_limit_excludes_running_and_weather(api):
    runs, posts = api
    runs.extend(
        [
            entry(8, TODAY - timedelta(days=1)),
            entry(9, TODAY - timedelta(days=2), state="pending"),
            {"status": "queued", "display_title": "최근 24시간 기상 누락 검사 및 복구"},
        ]
    )
    with pytest.raises(ValueError, match="2건"):
        submit()
    assert submit(TODAY - timedelta(days=1)).run_id == 8
    runs[0]["status"] = "in_progress"
    assert submit().run_id == 1
    assert len(posts) == 1


def test_failed_history_does_not_dispatch(api, monkeypatch):
    request = Mock(side_effect=ValueError("이력 오류"))
    monkeypatch.setattr(client, "_request", request)
    with pytest.raises(ValueError, match="이력 오류"):
        submit()
    request.assert_called_once()
    assert len(request.call_args.args) == 1


def test_reserved_weather_separates_even_overlapping_runs(tmp_path):
    now = datetime(2026, 12, 14, 17, 10, tzinfo=KST)
    grid = tmp_path / "grids.csv"
    grid.write_text("nx,ny\n60,127\n", encoding="utf8")
    manual = recovery.plan(
        now.date() - timedelta(days=2), now.date(), now, grid, reserve_weather=True
    )
    assert any(key.startswith("weather/") for key in manual)
    assert any(key.startswith("seoul/") for key in manual)
    for offset in (-55, 0, 55):
        recent = recovery.recent_weather_plan(now + timedelta(minutes=offset), grid)
        assert manual.keys().isdisjoint(recent)
    urgent = recovery.requested_weather_plan(
        now.date() - timedelta(days=2), now.date(), now, grid
    )
    full = recovery.plan(now.date() - timedelta(days=2), now.date(), now, grid)
    assert manual.keys().isdisjoint(urgent)
    assert manual.keys() | urgent.keys() == full.keys()
    assert next(iter(urgent)) == "weather/observation/2026-12-13/1800/60_127.json.gz"
    workflow = yaml.safe_load(
        Path(".github/workflows/recover-collection.yml").read_text(encoding="utf-8")
    )
    assert "collection-recovery-weather" in workflow["concurrency"]["group"]
    assert "inputs.operator_key" in workflow["run-name"]
    job = workflow["jobs"]["recover"]
    assert "recent-weather-writer" in job["concurrency"]["group"]
    assert "--recent-weather" in str(job["steps"]) and "--reserve-weather" in str(
        job["steps"]
    )


def test_manual_weather_recovers_when_schedule_missed(tmp_path, monkeypatch):
    from ai_backend.collection import realtime

    now = datetime(2026, 12, 14, 17, 10, tzinfo=KST)
    grid = tmp_path / "grids.csv"
    grid.write_text("nx,ny\n60,127\n", encoding="utf8")
    missing = "weather/observation/2026-12-13/1800/60_127.json.gz"
    read = Mock(return_value=[{"collected_at": now.isoformat()}])
    monkeypatch.setattr(realtime, "weather_pages", read)
    planned = recovery.requested_weather_plan(
        now.date() - timedelta(days=1), now.date(), now, grid
    )
    monkeypatch.setattr(
        recovery, "present", Mock(side_effect=[set(planned) - {missing}, {missing}])
    )
    monkeypatch.setattr(recovery, "upload", Mock())
    result = recovery.recover("root", planned, now)
    assert result["groups"]["기상 실황"]["verified"] == 1
    read.assert_called_once()


def test_request_needs_both_reports(monkeypatch):
    base = {
        "start": "2026-12-14",
        "end": "2026-12-14",
        "planned_at_kst": "t",
        "remaining": {},
    }
    reports = [
        {"groups": {"기상 실황": {"verified": 2}}, "part": "period", **base},
        {"groups": {"기상 실황": {"verified": 1}}, "part": "recent", **base},
    ]
    artifacts = [{"id": 10, "name": "recovery-1-2", "expired": False}]

    def request(path):
        if path.endswith("/artifacts"):
            return {"artifacts": artifacts}
        if path.endswith("/zip"):
            return int(path.split("/")[2]) - 10
        return {"run_attempt": 2, "status": "completed", "conclusion": "success"}

    monkeypatch.setattr(client, "_request", request)
    monkeypatch.setattr(client, "_download", lambda index: reports[index])
    with pytest.raises(ValueError, match="최근 기상"):
        client.status(1)
    artifacts.append({"id": 11, "name": "recovery-1-2-recent", "expired": False})
    assert client.status(1)[1]["groups"]["기상 실황"]["verified"] == 3


def test_delayed_period_uses_real_station_date_and_planned_weather(tmp_path):
    planned = datetime(2026, 12, 14, 23, 59, tzinfo=KST)
    started = planned + timedelta(minutes=3)
    day = planned.date()
    grid = tmp_path / "grids.csv"
    grid.write_text("nx,ny\n60,127\n")
    delayed = recovery.plan(
        day, day, started, grid, reserve_weather=True, planned_at=planned
    )
    original = recovery.plan(day, day, planned, grid, reserve_weather=True)
    for region in ("seoul", "daejeon"):
        key = f"{region}/station_info/{day}.json.gz"
        assert delayed[key] is None and callable(original[key])
    assert {k for k in delayed if k.startswith("weather/")} == {
        k for k in original if k.startswith("weather/")
    }


def test_station_snapshot_cannot_cross_midnight(monkeypatch):
    now = datetime(2026, 12, 14, 23, 59, tzinfo=KST)

    class Clock(datetime):
        @classmethod
        def now(cls, tz):
            return now

    monkeypatch.setattr(recovery, "datetime", Clock)
    day = now.date()
    read = Mock(return_value=[{"collected_at": "2026-12-14T14:59:59Z"}])
    assert recovery._station_snapshot(read, day) == read.return_value
    read.return_value.append({"collected_at": "2026-12-14T15:00:00Z"})
    with pytest.raises(recovery.SourceError, match="수신일"):
        recovery._station_snapshot(read, day)
    now += timedelta(minutes=1)
    with pytest.raises(recovery.SourceError, match="수집일"):
        recovery._station_snapshot(read, day)
    assert read.call_count == 2


def test_confirmed_run_deleted_after_restart_keeps_cooldown(api, monkeypatch):
    runs, posts = api
    submit()
    runs.append(entry(1, TODAY, posts[0]["operator_key"], "completed"))
    with pytest.raises(ValueError, match="5분"):
        submit()
    runs.clear()
    monkeypatch.setattr(client, "REMOTE_QUEUE", RecoveryQueue())
    with pytest.raises(ValueError, match="5분"):
        submit()
    later = datetime.now(KST) + timedelta(minutes=10)
    monkeypatch.setattr(recovery_queue, "datetime", Mock(now=Mock(return_value=later)))
    assert submit().run_id == 2


def test_remote_status_saves_completion_before_actions_history_is_deleted(
    api, monkeypatch, memory
):
    from ai_backend.ui.remote_dashboard import collection_call

    runs, posts = api
    ticket = submit()
    runs.append(entry(ticket.run_id, TODAY, posts[0]["operator_key"], "in_progress"))
    original = client._request

    def request(url, payload=None):
        if url == "/runs/1":
            if not runs:
                raise ValueError("HTTP 404")
            return dict(runs[0], run_attempt=1, conclusion="success")
        return original(url, payload)

    async def io(function, *args):
        return function(*args)

    def poll():
        return asyncio.run(
            collection_call(io, ADMIN, TEAM, client.status, ticket.run_id)
        )

    def markers():
        return [v for v in memory.items.values() if v["name"].startswith("completed-")]

    monkeypatch.setattr(client, "_request", request)
    monkeypatch.setattr(client, "_artifacts", lambda path: {"recovery-1-1": {"id": 1}})
    monkeypatch.setattr(client, "_report", lambda file: {"groups": {}})
    assert poll()[1] is None
    runs[0]["status"] = "completed"
    assert client.status(ticket.run_id)[1] == {"groups": {}}
    assert not markers()  # 진행 중 조회와 로컬 화면은 Drive에 완료를 기록하지 않는다.
    for _ in range(2):
        assert poll()[1] == {"groups": {}}
    assert len(markers()) == 1

    # 이후 접수 없이 이력이 삭제되고 웹 서버까지 재시작한 경우
    runs.clear()
    monkeypatch.setattr(client, "REMOTE_QUEUE", RecoveryQueue())
    with pytest.raises(ValueError, match="5분"):
        submit()
    later = datetime.now(KST) + timedelta(minutes=6)
    monkeypatch.setattr(recovery_queue, "datetime", Mock(now=Mock(return_value=later)))
    assert submit().run_id == 2
    assert len(posts) == 2


def test_expired_report_retires_only_the_queried_run(api, monkeypatch):
    _, posts = api
    submit()
    yesterday = TODAY - timedelta(days=1)
    submit(yesterday, OTHER)
    run = entry(1, TODAY, posts[0]["operator_key"], "completed", minutes=6)
    with monkeypatch.context() as patch:
        patch.setattr(client, "_request", Mock(return_value=dict(run, run_attempt=1)))
        patch.setattr(
            client, "_artifacts", lambda path: {"recovery-1-1": {"expired": True}}
        )
        with pytest.raises(ValueError, match="만료"):
            client.status(1, client.REMOTE_QUEUE)

    assert submit(yesterday, OTHER).duplicate
    assert submit().run_id == 3


def test_confirmed_old_run_deleted_is_not_requeried(api, monkeypatch):
    runs, posts = api
    submit()
    runs.append(entry(1, TODAY, posts[0]["operator_key"], "completed", minutes=7))
    assert submit(TODAY - timedelta(days=1)).run_id == 2
    runs.clear()
    monkeypatch.setattr(client, "REMOTE_QUEUE", RecoveryQueue())
    assert submit(owner=OTHER).run_id == 3


def test_missing_active_run_checked_until_completion_then_retired(api, monkeypatch):
    submit()
    original = client._request
    queries = []

    def request(url, payload=None):
        if url == "/runs/1":
            queries.append(url)
            return entry(
                1, TODAY, state="in_progress" if len(queries) == 1 else "completed"
            )
        return original(url, payload)

    monkeypatch.setattr(client, "_request", request)
    later = datetime.now(KST) + timedelta(minutes=6)
    monkeypatch.setattr(
        recovery_queue, "datetime", Mock(wraps=datetime, now=Mock(return_value=later))
    )
    assert submit().duplicate
    assert submit().run_id == 2
    monkeypatch.setattr(client, "REMOTE_QUEUE", RecoveryQueue())
    assert submit().duplicate and len(queries) == 2


@pytest.mark.parametrize("current", ["recent", "period"])
def test_partial_rerun_uses_only_matching_successful_part(monkeypatch, current):
    other = "period" if current == "recent" else "recent"
    files = []
    reports = {}

    def file(attempt, part, *, plan="t", failed=0, deferred=0, expired=False):
        name = f"recovery-1-{attempt}" + ("-recent" if part == "recent" else "")
        files.append({"name": name, "expired": expired, "id": attempt})
        reports[attempt] = {
            "groups": {
                "기상 실황": {
                    "verified": attempt,
                    "failed": failed,
                    "deferred": deferred,
                }
            },
            "part": part,
            "start": "2026-12-14",
            "end": "2026-12-14",
            "planned_at_kst": plan,
            "remaining": {},
        }

    def request(path):
        if path.endswith("/artifacts"):
            return {"artifacts": files}
        if path.endswith("/zip"):
            return int(path.split("/")[2])
        return {"run_attempt": 6, "status": "completed", "conclusion": "success"}

    monkeypatch.setattr(client, "_request", request)
    monkeypatch.setattr(client, "_download", lambda key: reports[key])
    file(6, current)
    file(5, other, plan="different")
    file(4, other, failed=1)
    file(3, other, deferred=1)
    file(2, other, expired=True)
    with pytest.raises(ValueError, match="같은 계획"):
        client.status(1)
    file(1, other)
    result = client.status(1)[1]
    assert result["recent_weather_checked"]
    assert result["groups"]["기상 실황"]["verified"] == 7
    files.pop(0)
    with pytest.raises(ValueError, match="복구 결과"):
        client.status(1)


def test_midnight_keeps_planned_hourly_inventory_even_after_source_expires(tmp_path):
    planned = datetime(2026, 12, 14, 23, 59, tzinfo=KST)
    started = planned + timedelta(minutes=6)
    grid = tmp_path / "grids.csv"
    grid.write_text("nx,ny\n60,127\n")
    start = planned.date() - timedelta(days=6)
    end = planned.date()
    before = recovery.plan(start, end, planned, grid)
    after = recovery.plan(start, end, started, grid, planned_at=planned)
    prefix = "seoul/hourly_inventory/"
    assert {k for k in before if k.startswith(prefix)} == {
        k for k in after if k.startswith(prefix)
    }
    for hour in range(24):
        assert after[f"{prefix}{start}/{hour:02d}00.json.gz"] is None
    assert callable(after[f"{prefix}2026-12-09/0000.json.gz"])
    assert after[f"seoul/station_info/{end}.json.gz"] is None


def test_journal_outage_keeps_report_and_submission_protection(
    api, monkeypatch, store, memory
):
    from ai_backend.drive.auth import DriveError

    _, posts = api
    submit()
    run = entry(1, TODAY, posts[0]["operator_key"], "completed")
    write = Mock(side_effect=DriveError("저장 실패"))
    with monkeypatch.context() as patch:
        patch.setattr(store, "append_json", write)
        patch.setattr(
            client,
            "_request",
            Mock(return_value=dict(run, run_attempt=1, conclusion="success")),
        )
        patch.setattr(client, "_artifacts", lambda path: {"recovery-1-1": {"id": 2}})
        patch.setattr(client, "_report", lambda file: {"groups": {}})
        message, report = client.status(1, client.REMOTE_QUEUE)
        assert report == {"groups": {}} and "Drive 완료 기록 저장 미확인" in message
        write.assert_called_once()
        patch.setattr(client, "_artifacts", lambda path: {})
        with pytest.raises(ValueError, match="복구 결과.*Drive 완료 기록"):
            client.status(1, client.REMOTE_QUEUE)
    assert not any(v["name"].startswith("completed-") for v in memory.items.values())
    assert submit().duplicate and len(posts) == 1


@pytest.mark.parametrize("code", [404, 410, 401, 403, 500])
def test_previous_artifact_only_skips_missing_zip(monkeypatch, code):
    monkeypatch.setenv(client.TOKEN, "test-secret")
    current = {"start": str(TODAY), "end": str(TODAY), "planned_at_kst": "t"}
    files = {f"recovery-1-{i}": {"id": i, "expired": False} for i in (1, 2)}
    http = Mock(
        side_effect=[
            Mock(status_code=code),
            Mock(status_code=302, headers={"Location": "older"}),
        ]
    )
    monkeypatch.setattr(client.requests, "request", http)
    older = dict(current, part="period", groups={})
    monkeypatch.setattr(client, "_download", Mock(return_value=older))
    if code in (404, 410):
        assert client._previous_part(files, 1, 3, "period", current) == older
        assert http.call_count == 2
    else:
        with pytest.raises(ValueError, match="토큰|GitHub 응답"):
            client._previous_part(files, 1, 3, "period", current)
        assert http.call_count == 1


@pytest.mark.parametrize("code", [404, 410])
def test_signed_artifact_url_can_also_expire(monkeypatch, code):
    from contextlib import nullcontext

    monkeypatch.setattr(
        client.requests, "get", Mock(return_value=nullcontext(Mock(status_code=code)))
    )
    with pytest.raises(client._MissingArtifact):
        client._download("https://example.invalid/zip")


@pytest.mark.parametrize("listed", [False, True])
def test_cooldown_starts_at_github_creation_even_after_deletion(
    api, monkeypatch, listed
):
    runs, posts = api
    reserved = datetime.now(KST).replace(microsecond=0)
    clock = Mock(wraps=datetime)
    clock.now.return_value = reserved
    monkeypatch.setattr(recovery_queue, "datetime", clock)
    submit()
    created = reserved + timedelta(seconds=10)
    run = entry(1, TODAY, posts[0]["operator_key"], "completed")
    run["created_at"] = created.isoformat()
    if listed:
        runs.append(run)
    original = client._request

    def request(url, payload=None):
        if url == "/runs/1":
            assert not listed
            return run
        return original(url, payload)

    monkeypatch.setattr(client, "_request", request)
    clock.now.return_value = reserved + timedelta(minutes=5, seconds=1)
    with pytest.raises(ValueError, match="5분"):
        submit()
    runs.clear()
    monkeypatch.setattr(client, "_request", original)
    monkeypatch.setattr(client, "REMOTE_QUEUE", RecoveryQueue())
    with pytest.raises(ValueError, match="5분"):
        submit()
    clock.now.return_value = created + timedelta(minutes=5)
    assert submit().run_id == 2


def test_missing_run_is_isolated_without_declaring_completion(api, monkeypatch, memory):
    runs, posts = api
    submit()
    clock = Mock(wraps=datetime)
    clock.now.return_value = datetime.now(KST) + timedelta(minutes=6)
    monkeypatch.setattr(recovery_queue, "datetime", clock)
    original = client._request

    def request(url, payload=None):
        if url == "/runs/1":
            raise recovery_queue.RunNotFound("404")
        return original(url, payload)

    monkeypatch.setattr(client, "_request", request)
    yesterday = TODAY - timedelta(days=1)
    with pytest.raises(ValueError, match="404"):
        submit(yesterday)
    with pytest.raises(ValueError, match="404"):
        submit(owner=OTHER)
    assert submit(yesterday, OTHER).run_id == 2
    assert not any(v["name"].startswith("completed-") for v in memory.items.values())
    # 404가 일시적이었다면 다음 접수에서 다시 원래 실행을 찾아야 한다.
    runs.append(entry(1, TODAY, posts[0]["operator_key"], "in_progress"))
    assert submit().duplicate and len(posts) == 2


@pytest.mark.parametrize(
    ("url", "code"),
    [
        ("/runs/1", 404),
        ("/runs/1", 403),
        ("/runs/1", 500),
        ("/runs/1/artifacts", 404),
        ("/workflows/x/runs", 404),
    ],
)
def test_only_missing_single_run_can_be_isolated(monkeypatch, url, code):
    monkeypatch.setenv(client.TOKEN, "test-secret")
    monkeypatch.setattr(
        client.requests, "request", Mock(return_value=Mock(status_code=code))
    )
    with pytest.raises(ValueError) as error:
        client._request(url)
    assert isinstance(error.value, recovery_queue.RunNotFound) == (
        url == "/runs/1" and code == 404
    )
