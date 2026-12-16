"""공유 서버의 수동 복구 제한과 정기 기상 복구의 파일 경계를 확인한다."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from ai_backend.collection import recovery
from ai_backend.collection.sources import KST
from ai_backend.ui import recovery_client as client
from ai_backend.ui.recovery_queue import RecoveryQueue

ADMIN = "alice@example.org"
OTHER = "bob@example.org"
TEAM = frozenset((ADMIN, OTHER))
TODAY = datetime.now(KST).date()


@pytest.fixture
def api(monkeypatch):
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
    workflow = yaml.safe_load(
        Path(".github/workflows/recover-collection.yml").read_text(encoding="utf-8")
    )
    assert "collection-recovery-weather" in workflow["concurrency"]["group"]
    assert "inputs.operator_key" in workflow["run-name"]
    assert "--reserve-weather" in str(workflow["jobs"]["recover"]["steps"])
