"""실제 NiceGUI 조작과 로컬 SQLite를 사용하고 월별 원본과 모델 학습만 대체한다."""

import asyncio
import re
from threading import Event

import pytest
from nicegui import ui
from nicegui.testing.user_simulation import user_simulation

from ai_backend.flows import workflow_runner
from ai_backend.flows.monthly_selection import MonthOptions
from ai_backend.flows.workflow_queue import WorkflowQueue
from ai_backend.training.run_history import Operator
from ai_backend.ui import workflow_workspace as workspace
from ai_backend.ui.workflow_experiments import ExperimentForm

KEYS = ("month", "season", "weekend")


def page_for(root, monkeypatch, region="seoul", is_current=lambda: True):
    monkeypatch.setattr(
        "ai_backend.ui.monthly_selection.inspect_month",
        lambda period, month: MonthOptions(frozenset(KEYS), frozenset(), False),
    )
    completed = []

    def page():
        workspace.workflow_workspace(
            root / "jobs",
            root / "sets",
            root / "models",
            lambda: root,
            Operator("tester"),
            lambda: completed.append(True),
            region=region,
            is_current=is_current,
        )

    return page, completed


def field(user, name):
    return user.find(marker="workflow-" + name).elements.pop()


async def configure(user):
    await user.open("/")
    with user:
        for name, month in (
            ("train-start", "2025-06"),
            ("train-end", "2025-06"),
            ("validation-start", "2025-07"),
            ("validation-end", "2025-07"),
        ):
            field(user, name).set_value(month)
    user.find(marker="workflow-check").click()
    await user.should_see("공통 피처 3개", retries=50)
    for key in KEYS:
        user.find(marker="workflow-feature-" + key).click()
    with user:
        field(user, "title").set_value("달력 비교")
        field(user, "feature-mode").set_value("all")
        field(user, "vary-features").set_value(["season", "weekend"])


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_preview_enqueue_cancel_and_run_in_order(tmp_path, monkeypatch, region):
    page, completed = page_for(tmp_path, monkeypatch, region)
    executed = []

    def execute(job):
        executed.append(job.experiment().request.training_features)
        assert job.complete("ok")
        return "ok"

    monkeypatch.setattr(workflow_runner, "execute_workflow", execute)

    async def check():
        async with user_simulation(page) as user:
            await configure(user)
            assert field(user, "tune").enabled
            user.find(marker="workflow-tune").click()
            user.find(marker="workflow-preview").click()
            await user.should_see(
                "탐색 최대 120회 + 최종 모델 24개 · 최대 144회 학습", retries=50
            )
            user.find(marker="workflow-tune").click()
            await user.should_not_see(marker="workflow-enqueue")
            await user.should_not_see(kind=ui.button, content="워크플로우 실행")
            await user.should_see("고정 피처 · 월")
            user.find(marker="workflow-preview").click()
            await user.should_see("실험 4개 · 모델 24개", retries=50)
            checks = user.find(marker="workflow-rl-status").elements
            assert len(checks) == 4
            assert all("강화학습 피처 호환" in check.text for check in checks)
            assert not (tmp_path / "jobs").exists()

            with user:
                field(user, "rounds").set_value(7)
            await user.should_not_see(marker="workflow-enqueue")
            user.find(marker="workflow-preview").click()
            await user.should_see(marker="workflow-enqueue", retries=50)
            button = user.find(marker="workflow-enqueue")
            button.trigger("click")
            button.trigger("click")
            await user.should_see("실험 4개 등록 완료", retries=100)
            count = "서울 4 · 대전 0" if region == "seoul" else "서울 0 · 대전 4"
            await user.should_see(count, retries=50)
            queue = WorkflowQueue(tmp_path / "jobs")
            rows = queue.entries()
            assert len(rows) == 4 and all(row.region == region for row in rows)
            assert len({r.group_id for r in rows}) == 1
            assert all("달력 비교" in r.title for r in rows)
            await user.should_see("학습 피처 월", retries=50)
            (resume,) = user.find(kind=ui.button, content="이어 실행").elements
            assert not resume.enabled
            assert not executed

            # 새 페이지도 저장된 대기열로 복구한다.
            await user.open("/")
            await user.should_see(count, retries=60)
            user.find(marker="workflow-cancel-2").click()
            await user.should_see("대기 3개", retries=60)
            user.find(marker="workflow-run-queue").click()
            await user.should_see("완료 3개 · 실패 0개", retries=100)
            await user.should_see("대기 0개", retries=50)
            assert [r.status for r in queue.entries()] == [
                "completed",
                "cancelled",
                "completed",
                "completed",
            ]
            assert not field(user, "run-queue").enabled
            assert executed == [
                ("month",),
                ("month", "weekend"),
                ("month", "season", "weekend"),
            ]
            for _ in range(50):
                if completed:
                    break
                await asyncio.sleep(0.02)
            assert completed == [True]

    asyncio.run(check())


@pytest.mark.parametrize(
    ("state", "summary"),
    [("stopped", "정지 완료"), ("stopping", "정지 요청 · 종료 미확인")],
)
def test_web_waits_for_browser_confirmation_even_if_nothing_is_queued(
    tmp_path, monkeypatch, state, summary
):
    from test_workflow_runner import make_job

    page, _ = page_for(tmp_path, monkeypatch)
    queue = WorkflowQueue(tmp_path / "jobs")
    queue.enqueue(make_job(queue))
    with pytest.raises(SystemExit), queue.claim_next() as job:
        job.update(status=state, attempt=1)
        raise SystemExit

    async def check():
        async with user_simulation(page) as user:
            for confirm in (False, True):
                received = Event()

                def browser_reply(_, received=received, confirm=confirm):
                    received.set()
                    return confirm

                user.javascript_rules[re.compile("return getHtmlElement")] = browser_reply
                await user.open("/")
                await user.should_see("대기 0개", retries=60)
                user.find(marker="workflow-run-queue").click()
                await user.should_see(f"{summary} · 완료 0개", retries=60)
                for _ in range(100):
                    if received.is_set() and (not confirm or queue.pending_outcome() is None):
                        break
                    await asyncio.sleep(0.02)
                assert received.is_set()
                assert (queue.pending_outcome() is None) == confirm

    asyncio.run(check())


def test_queue_database_failure_shows_recovery_without_reset(tmp_path, monkeypatch):
    page, _ = page_for(tmp_path, monkeypatch)
    queue = WorkflowQueue(tmp_path / "jobs")
    queue.path.write_bytes(b"broken test database")

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("대기열 DB 복구", retries=60)
            assert not field(user, "run-queue").enabled
            assert queue.path.read_bytes() == b"broken test database"

    asyncio.run(check())


def test_queue_completion_refreshes_datasets_after_region_switch(tmp_path, monkeypatch):
    current = True
    page, completed = page_for(tmp_path, monkeypatch, is_current=lambda: current)

    def execute(job):
        nonlocal current
        current = False
        assert job.complete("ok")
        return "ok"

    monkeypatch.setattr(workflow_runner, "execute_workflow", execute)

    async def check():
        async with user_simulation(page) as user:
            await configure(user)
            user.find(marker="workflow-preview").click()
            await user.should_see(marker="workflow-enqueue", retries=50)
            user.find(marker="workflow-enqueue").click()
            await user.should_see("대기 4개", retries=80)
            user.find(marker="workflow-run-queue").click()
            for _ in range(150):
                if completed:
                    break
                await asyncio.sleep(0.05)
            assert not current and completed == [True]

    asyncio.run(check())


def test_subset_single_and_input_invalidation(tmp_path, monkeypatch):
    from ai_backend.flows.training_pipeline import WorkflowOutcome

    page, _ = page_for(tmp_path, monkeypatch)
    calls = []

    def execute(job):
        calls.append(job)
        return WorkflowOutcome(job.id)

    monkeypatch.setattr(workspace, "execute_workflow_result", execute)

    async def check():
        async with user_simulation(page) as user:
            await configure(user)
            with user:
                field(user, "feature-mode").set_value("subset")
                field(user, "training-features").set_value(["month"])
            user.find(marker="workflow-preview").click()
            await user.should_see("실험 1개 · 모델 6개", retries=50)
            user.find(marker="workflow-feature-season").click()
            await user.should_not_see(marker="workflow-enqueue")
            with user:
                field(user, "training-features").set_value([])
            user.find(kind=ui.button, content="워크플로우 실행").click()
            await user.should_see("학습 피처 필수 입력만", retries=60)
            [job] = calls
            req = job.experiment().request
            assert req.training_features == ()
            assert set(req.features) == {"month", "weekend"}
            with user:
                field(user, "feature-mode").set_value("single")
            user.find(marker="workflow-tune").click()
            assert field(user, "feature-mode").enabled

    asyncio.run(check())


@pytest.mark.parametrize("region, other", [("seoul", "daejeon"), ("daejeon", "seoul")])
def test_web_registration_isolates_other_region(tmp_path, monkeypatch, region, other):
    page, _ = page_for(tmp_path, monkeypatch, region)
    queue = WorkflowQueue(tmp_path / "jobs")
    (queue.root / "regions" / "daejeon").mkdir(parents=True)
    with queue._transaction() as db:
        db.execute("INSERT INTO pending_groups VALUES (?, '.group-broken', '{}')", (other,))

    async def check():
        async with user_simulation(page) as user:
            await configure(user)
            user.find(marker="workflow-preview").click()
            await user.should_see(marker="workflow-enqueue", retries=60)
            user.find(marker="workflow-enqueue").click()
            await user.should_see("실험 4개 등록 완료", retries=100)
            assert len(queue.entries(region=region)) == 4
            with queue._transaction(write=False) as db:
                assert db.execute("SELECT region FROM pending_groups").fetchone()[0] == other

    asyncio.run(check())


def test_single_subset_enqueues_only_the_reviewed_selection(tmp_path, monkeypatch):
    page, _ = page_for(tmp_path, monkeypatch)

    async def check():
        async with user_simulation(page) as user:
            await configure(user)
            with user:
                field(user, "vary-features").set_value([])
            user.find(marker="workflow-preview").click()
            await user.should_see("비교할 피처를 한 개 이상 선택", retries=50)
            await user.should_not_see(marker="workflow-enqueue")
            with user:
                field(user, "feature-mode").set_value("subset")
                field(user, "training-features").set_value(["month"])
            user.find(marker="workflow-preview").click()
            await user.should_see("실험 1개 · 모델 6개", retries=50)
            user.find(marker="workflow-enqueue").click()
            await user.should_see("대기 1개", retries=50)
            with WorkflowQueue(tmp_path / "jobs").claim_next() as job:
                request = job.experiment().request
                assert request.training_features == ("month",)
                assert set(request.features) == set(KEYS)
                assert job.complete("ok")

    asyncio.run(check())


def test_changed_period_discards_delayed_preview(tmp_path, monkeypatch):
    page, _ = page_for(tmp_path, monkeypatch)
    started, release = Event(), Event()
    original = ExperimentForm.plan

    def slow(*args):
        started.set()
        release.wait(5)
        return original(*args)

    monkeypatch.setattr(ExperimentForm, "plan", slow)

    async def check():
        async with user_simulation(page) as user:
            await configure(user)
            user.find(marker="workflow-preview").click()
            assert await asyncio.to_thread(started.wait, 3)
            with user:
                field(user, "train-start").set_value("2025-05")
            release.set()
            await user.should_see("모든 달의 입력을 확인")
            await asyncio.sleep(0.2)
            await user.should_not_see(marker="workflow-enqueue")
            assert not field(user, "preview").enabled
            assert not (tmp_path / "jobs").exists()

    asyncio.run(check())


def test_cancel_and_confirm_stop_with_damaged_group_in_other_region(tmp_path, monkeypatch):
    from test_workflow_runner import make_job

    page, _ = page_for(tmp_path, monkeypatch)
    queue = WorkflowQueue(tmp_path / "jobs")
    stopped, waiting = queue.enqueue_many([make_job(queue), make_job(queue)])
    with pytest.raises(SystemExit), queue.claim_next() as job:
        job.update(status="stopped", attempt=1)
        raise SystemExit
    make_job(queue, "daejeon")
    with queue._transaction() as db:
        db.execute("INSERT INTO pending_groups VALUES ('daejeon', '.group-broken', '{}')")

    async def check():
        async with user_simulation(page) as user:
            user.javascript_rules[re.compile("return getHtmlElement")] = lambda _: True
            await user.open("/")
            await user.should_see("대전 실험 그룹 복구 보류", retries=60)
            await user.should_see("대기 1개", retries=60)
            user.find(marker=f"workflow-cancel-{waiting.id}").click()
            await user.should_see(f"대기 {waiting.id}번 취소 완료", retries=60)
            await user.should_see("대기 0개", retries=60)
            assert queue.pending_outcome().entry_id == stopped.id
            user.find(marker="workflow-run-queue").click()
            await user.should_see("정지 완료 · 완료 0개", retries=60)
            for _ in range(100):
                if queue.pending_outcome() is None:
                    break
                await asyncio.sleep(0.02)
            assert queue.pending_outcome() is None
            assert [row.status for row in queue.entries()] == ["stopped", "cancelled"]
            await user.should_see("대전 실험 그룹 복구 보류")

    asyncio.run(check())
