"""The recommendation shown, copied and applied must be the same complete Trial."""

import asyncio
import json
import sys
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import pytest
from nicegui import ui
from nicegui.testing.user_simulation import user_simulation
from test_model_c_training import make_training_fixture

from ai_backend.training.evaluate_model_c import evaluation_months
from ai_backend.training.model_catalog import read_model_run
from ai_backend.training.train_model_c import MODEL_LABELS, load_refit_config
from ai_backend.training.train_model_c import main as train_cli
from ai_backend.training.training_settings import resolve_training_settings
from ai_backend.ui.tuning_results import TuningResults


def scored_trial(number: int) -> dict:
    value = 1 / (number + 1)
    metrics = {"mae": value, "mse": value**2, "rmse": value}
    report = {
        "overall": {
            key: dict(samples=i + 5, **metrics) for i, key in enumerate(MODEL_LABELS)
        },
        "target_averages": {"overall": metrics},
    }
    return {
        "number": number,
        "state": "COMPLETE",
        "score": value,
        "params": {"rounds": number + 1},
        "training_settings": resolve_training_settings(
            "catboost",
            {
                "objective": "Huber",
                "rounds": number + 1,
                "delta": 1 + value,
                "thread_count": 1,
            },
        ),
        "validation": report,
        "duration_seconds": 1,
    }


@pytest.mark.parametrize("groups", [None, [], ["month", "weekend"]])
def test_selected_recommendation_drives_chart_details_clipboard_and_reuse(
    monkeypatch, tmp_path, groups
):
    trials = [scored_trial(number) for number in range(6)]
    report = {
        "study_id": "study-1",
        "validation_months": ["2024-03", "2024-04"],
        "algorithm": "catboost",
        "selection_metric": "rmse",
        "n_trials": 8,
        "remaining_trials": 1,
        "status": "RUNNING",
        "trial_counts": {"COMPLETE": 6, "FAIL": 1, "INTERRUPTED": 1, "RUNNING": 1},
        "trials": [
            *trials,
            {"number": 6, "state": "FAIL", "error": "invalid"},
            {"number": 7, "state": "INTERRUPTED"},
            {"number": 8, "state": "RUNNING"},
        ],
        "ranking": [
            {"trial": t["number"], "score": t["score"]} for t in reversed(trials)
        ],
    }
    selection = {"training_features": groups} if groups is not None else {}
    report.update(selection)
    copied, applied = Mock(), Mock()
    monkeypatch.setattr(ui.clipboard, "write", copied)
    panels = []

    def page():
        panel = TuningResults(applied)
        panels.append(panel)
        panel.start("study-1", "catboost", "rmse", 8)
        first = {
            **report,
            "trials": trials[:2],
            "ranking": report["ranking"][-2:],
            "remaining_trials": 6,
            "trial_counts": {"COMPLETE": 2},
        }
        panel.update(first, active=True)
        assert panel.picker.value == 1
        panel.update(report)
        assert panel.picker.value == 5

    async def interact():
        async with user_simulation(page) as user:
            await user.open("/")
            panel = panels[0]
            assert "7 / 8 Trial 처리" in panel.progress_text.text
            assert "Trial #8 학습 중" == panel.running.text
            assert not panel.apply.enabled
            assert list(panel.picker.options) == [5, 4, 3, 2, 1]
            assert [row["number"] for row in panel.top.rows] == list(
                panel.picker.options
            )
            assert (
                panel.top.rows[0]["loss"]
                == trials[5]["training_settings"]["loss_function"]
            )
            steps, cumulative = panel.chart.options["series"]
            assert steps["data"] == [t["score"] for t in trials] + [None] * 3
            assert cumulative["data"][-3:] == [trials[-1]["score"]] * 3
            assert panel.chart.options["yAxis"]["name"] == "RMSE"
            with user:
                panel.picker.set_value(2)
            assert json.loads(panel.config.text) == trials[2]["training_settings"]
            assert [row["samples"] for row in panel.metrics.rows[:-1]] == [
                "5",
                "6",
                "7",
                "8",
            ]
            user.find(marker="copy-trial").click()
            assert json.loads(copied.call_args.args[0]) == {
                "training_settings": trials[2]["training_settings"],
                "tuning_validation_months": ["2024-03", "2024-04"],
                **selection,
            }
            config = tmp_path / "refit.json"
            config.write_text(copied.call_args.args[0], encoding="utf-8")
            assert load_refit_config(config)[3] == (
                tuple(groups) if groups is not None else None
            )
            # A final refresh must keep a deliberate selection when the rank still exists.
            final = {
                **report,
                "status": "PARTIAL",
                "trial_counts": {"COMPLETE": 6, "FAIL": 1, "INTERRUPTED": 1},
                "trials": report["trials"][:-1],
            }
            with user:
                panel.update(final)
            assert panel.apply.enabled and panel.picker.value == 2
            user.find(marker="apply-trial").click()
            applied.assert_called_once_with(final, trials[2])

            # Changing study discards that selection, even when trial numbers overlap.
            with user:
                panel.update({**final, "study_id": "study-2"})
            assert panel.picker.value == 5
            with user:
                panel.clear()
                panel.error("Study를 읽을 수 없습니다.")
            assert (
                not panel.ranked.visible
                and not panel.apply.enabled
                and panel.config.text == ""
            )
            assert (
                panel.feedback.visible
                and "Study를 읽을 수 없습니다." == panel.feedback.text
            )

    asyncio.run(interact())


@pytest.mark.parametrize("local_only", [False, True])
def test_cli_refit_from_clipboard_reserves_tuning_validation_month(
    tmp_path, monkeypatch, local_only
):
    trial = scored_trial(0)
    copied = Mock()
    monkeypatch.setattr(ui.clipboard, "write", copied)

    def page():
        panel = TuningResults(lambda *_: None)
        panel.update(
            {
                "study_id": "march-selection",
                "local_only": local_only,
                "status": "COMPLETE",
                "algorithm": "catboost",
                "n_trials": 1,
                "remaining_trials": 0,
                "selection_metric": "rmse",
                "validation_months": ["2024-03"],
                "trial_counts": {"COMPLETE": 1},
                "trials": [trial],
                "ranking": [{"trial": 0, "score": trial["score"]}],
            }
        )

    async def copy_settings():
        async with user_simulation(page) as user:
            await user.open("/")
            user.find(marker="copy-trial").click()

    asyncio.run(copy_settings())
    config = tmp_path / "copied.json"
    config.write_text(copied.call_args.args[0], encoding="utf-8-sig")
    datasets, _ = make_training_fixture(tmp_path)
    models = tmp_path / "models"
    monkeypatch.setenv("MODUTA_MLFLOW_DIR", str(tmp_path / "tracking"))
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    monkeypatch.delenv("MODUTA_DRIVE_ROOT", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_model_c",
            "--settings",
            str(config),
            "--algorithm",
            "catboost",
            "--dataset-dir",
            str(datasets),
            "--models-dir",
            str(models),
            "--profile",
            "features-base",
            "--train-months",
            "2024-01",
            "--validation-start",
            "2024-02",
            "--validation-end",
            "2024-02",
        ],
    )
    train_cli()
    [folder] = models.glob("run-*")
    run = read_model_run(folder, "CLI")
    assert run.manifest["local_only"] is local_only
    assert run.manifest["training_settings"] == trial["training_settings"]
    assert run.validation_months == ("2024-02",)
    assert run.tuning_validation_months == ("2024-03",)
    assert "tuning_origin" not in run.manifest
    available = {"2024-03", "2024-04"}
    with pytest.raises(ValueError, match="2024-03"):
        evaluation_months(run, "2024-03", "2024-03", available, "independent_test")
    assert evaluation_months(
        run, "2024-04", "2024-04", available, "independent_test"
    ) == ("2024-04",)


def test_all_failed_study_shows_reason_without_a_recommendation():
    failed = {"number": 0, "state": "FAIL", "error": "bad candidate"}

    def page():
        panel = TuningResults(lambda *_: None)
        panel.update(
            {
                "study_id": "failed",
                "status": "FAILED",
                "algorithm": "lightgbm",
                "selection_metric": "mse",
                "n_trials": 1,
                "remaining_trials": 0,
                "trial_counts": {"FAIL": 1},
                "trials": [failed],
                "ranking": [],
            }
        )
        assert not panel.ranked.visible
        assert not panel.apply.enabled
        assert panel.table.rows[0]["error"] == failed["error"]
        assert panel.best.text == "검증 MSE 점수가 있는 Trial이 없습니다."

    async def interact():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("실행 실패")

    asyncio.run(interact())


@pytest.mark.parametrize("minutes", [90, 120])
def test_incompatible_study_clears_previous_scores_and_disables_reuse(minutes):
    trial = scored_trial(0)
    report = {
        "study_id": "current",
        "validation_months": ["2024-03"],
        "algorithm": "catboost",
        "selection_metric": "rmse",
        "n_trials": 1,
        "remaining_trials": 0,
        "status": "COMPLETE",
        "trial_counts": {"COMPLETE": 1},
        "trials": [trial],
        "ranking": [{"trial": 0, "score": trial["score"]}],
    }
    applied = Mock()
    panels = []

    def page():
        panel = TuningResults(applied)
        panels.append(panel)
        panel.update(report)

    async def interact():
        async with user_simulation(page) as user:
            await user.open("/")
            panel = panels[0]
            assert panel.metrics.rows
            with user:
                panel.update({**report, "study_id": "old", "max_minutes": minutes})
                panel._apply()
            assert not panel.apply.enabled and not panel.copy.enabled
            assert not panel.metrics.rows
            applied.assert_not_called()

    asyncio.run(interact())


@pytest.mark.parametrize(
    "sampler,options,strategy",
    [
        ("random", None, "기본 탐색 · RANDOM · 시드 42"),
        ("tpe", {"preset": "lightgbm-fast"}, "LightGBM 빠른 탐색 · TPE · 초기 후보 2개 · 시드 42"),
    ],
)
def test_reconnected_workspace_follows_live_target_then_persisted_validation(
    tmp_path, sampler, options, strategy
):
    from dataclasses import asdict, replace

    from ai_backend.training.tuning_progress import (
        Execution,
        TuningProgress,
        TuningRuntime,
    )
    from ai_backend.training.tuning_storage import open_tuning_study
    from ai_backend.ui.training_job import TrainingJob
    from ai_backend.ui.tuning_workspace import TuningWorkspace

    job = TrainingJob()
    send = job.tuning_sink()
    runtime = TuningRuntime(tmp_path, "demo", region="seoul")
    key = Execution("seoul", "demo")
    runtime.register(key)
    initial = TuningProgress(
        **asdict(key),
        seq=1,
        stage="prepare",
        total=4,
        remaining=4,
        model_count=2,
        updated_at_utc="2026-12-29T04:20:00+00:00",
    )
    runtime.save(initial)
    send(initial)
    views = []

    def page():
        view = TuningWorkspace(tmp_path, lambda *_: None, job=job)
        views.append(view)
        view.show(True)

    async def interact():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("목표 4 Trial")
            metadata = {
                "sampler": sampler,
                "seed": 42,
                "n_trials": 4,
                "selection_metric": "mae",
                "algorithm": "lightgbm",
            }
            with open_tuning_study(
                tmp_path, "demo", False, metadata, tuning_options=options
            ) as study:
                key_ready = runtime.ready(key, study.user_attrs["study_uuid"])
                fit = replace(
                    initial,
                    study_uuid=key_ready.study_uuid,
                    seq=2,
                    stage="fit",
                    target="return_0_30",
                    target_index=2,
                    trial_number=0,
                    ordinal=1,
                    iteration=7,
                    max_iterations=100,
                )
                runtime.save(fit)
                send(replace(fit, seq=3, iteration=9))
                await views[0].poll()
                await user.should_see("0~30분 반납 (2/2)")
                await user.should_see("반복 9/100")
                await user.should_see(strategy)
                runtime.save(
                    replace(
                        fit,
                        seq=4,
                        stage="validate",
                        target=None,
                        target_index=None,
                        iteration=None,
                        validation_month="2024-02",
                    )
                )
                await views[0].poll()
                await user.should_see("검증 월 2024-02")
                await user.should_not_see("반복 9/100")
                runtime.finish(key_ready)

    asyncio.run(interact())


@pytest.mark.parametrize("state", ["waiting", "finished", "other"])
def test_reopen_failed_preparation_without_optuna_db(tmp_path, state):
    from dataclasses import asdict, replace

    from ai_backend.training.tuning_progress import (
        Execution,
        TuningProgress,
        TuningRuntime,
    )
    from ai_backend.ui.training_job import TrainingJob
    from ai_backend.ui.tuning_workspace import TuningWorkspace

    job = TrainingJob()
    runtime = TuningRuntime(tmp_path, "early", region="daejeon")
    key = Execution("daejeon", "early")
    runtime.register(key)
    assert runtime.save(
        TuningProgress(
            **asdict(key),
            seq=1,
            stage="error",
            status="FAILED",
            total=1,
            remaining=1,
            model_count=2,
            updated_at_utc="",
        )
    )
    views = []

    def page():
        view = TuningWorkspace(tmp_path, lambda *_: None, region="daejeon", job=job)
        views.append(view)
        view.show(True)

    async def interact():
        async with user_simulation(page) as user:
            release = asyncio.Event()
            if state == "waiting":
                task = job.start_task("model-c-tuning", release.wait)
            send = job.tuning_sink()
            failed = runtime.read()
            send(failed)
            if state == "other":
                task = job.start_task("model-c-training", release.wait)
            try:
                await user.open("/")
                view = views[0]
                if state == "waiting":
                    await user.should_see("재시도 대기 중", retries=50)
                    assert view.reader.event == failed and view.timer.active
                    with user:
                        view.panel.start("early", "lightgbm", "mae", 1)
                        await view.poll()
                        assert view.panel.status.text == "재시도 대기 중"
                        retry = replace(key, attempt=2)
                        runtime.register(retry)
                        await view.poll()
                        assert view.panel.status.text == "시도 2 · 입력 준비 중"
                    running = replace(failed, attempt=2, stage="prepare", status="RUNNING")
                    assert runtime.save(running)
                    send(running)
                    await user.should_see("목표 1 Trial", retries=60)
                    assert view.reader.event == running and view.timer.active
                    assert view.panel.status.text == "시도 2 · 입력 준비 중"
                    await user.should_not_see("재시도 대기 중")
                    return
                await view.refresh_local()
                assert view.studies.value == "early"
                assert view.reader is None and not view.timer.active
            finally:
                release.set()
                if state != "finished":
                    await task
            await view.open_selected()
            await user.should_see("입력 준비 실패")
            await user.should_not_see("선택한 Study를 찾을 수 없습니다.")
            assert not view.timer.active
            assert view.resumable_study is None

    asyncio.run(interact())


def test_incomplete_trial_timings_do_not_hide_valid_breakdown():
    panel = Mock()
    timings = {
        "trials": {0: {}, 1: {"seconds": {"fit": "bad"}}, 2: {"seconds": {"fit": 1.5}}}
    }
    TuningResults.show_progress(panel, None, timings)
    panel.breakdown.set_text.assert_called_once_with("Trial #2 · 모델 학습 1.500초")
    panel.timing.set_visibility.assert_called_once_with(True)


def test_failed_resume_keeps_partial_report_visible(tmp_path):
    from dataclasses import asdict

    from ai_backend.training.tuning_progress import (
        Execution,
        TuningProgress,
        TuningRuntime,
    )
    from ai_backend.training.tuning_storage import open_tuning_study
    from ai_backend.ui.tuning_workspace import TuningWorkspace

    metadata = {
        "sampler": "random",
        "seed": 42,
        "n_trials": 2,
        "selection_metric": "mae",
        "algorithm": "lightgbm",
    }
    with open_tuning_study(tmp_path, "demo", False, metadata) as study:
        study.set_user_attr("status", "PARTIAL")
        uuid = study.user_attrs["study_uuid"]
    runtime = TuningRuntime(tmp_path, "demo", region="seoul")
    key = Execution("seoul", "demo")
    runtime.register(key)
    event = TuningProgress(
        **asdict(key),
        seq=1,
        stage="error",
        status="FAILED",
        total=2,
        remaining=2,
        model_count=2,
        updated_at_utc="",
    )
    assert runtime.save(event, summary={"seconds": {"prepare": 1}, "resume_uuid": uuid})
    views = []

    def page():
        view = TuningWorkspace(tmp_path, lambda *_: None)
        views.append(view)
        view.show(True)

    async def interact():
        async with user_simulation(page) as user:
            await user.open("/")
            view = views[0]
            await view.refresh_local()
            await view.open_selected()
            await user.should_see("최근 재개 시도")
            await user.should_see("실행 실패")
            await user.should_see("일부 완료")
            assert view.resumable_study["study_uuid"] == uuid
            assert "resume_uuid" not in view.snapshot

    asyncio.run(interact())


@pytest.mark.parametrize("live_terminal", [True, False])
def test_reconnected_workspace_follows_retry_and_recovers_last_busy_read(
    tmp_path, live_terminal
):
    import sqlite3
    from contextlib import closing
    from dataclasses import asdict, replace

    from ai_backend.training.tuning_progress import (
        Execution,
        TuningProgress,
        TuningRuntime,
    )
    from ai_backend.training.tuning_storage import open_tuning_study
    from ai_backend.ui.training_job import TrainingJob
    from ai_backend.ui.tuning_workspace import TuningWorkspace

    job = TrainingJob()
    send = job.tuning_sink()
    runtime = TuningRuntime(tmp_path, "demo", region="seoul")
    key = Execution("seoul", "demo")
    runtime.register(key)
    views = []

    def page():
        view = TuningWorkspace(tmp_path, lambda *_: None, job=job)
        views.append(view)
        view.show(True)

    def publish(event):
        assert runtime.save(event, summary={"seconds": {"fit": event.seq}})
        send(event)

    async def interact():
        metadata = {
            "sampler": "random",
            "seed": 42,
            "n_trials": 2,
            "selection_metric": "mae",
            "algorithm": "lightgbm",
        }
        with open_tuning_study(tmp_path, "demo", False, metadata) as study:
            uuid = study.user_attrs["study_uuid"]
            ready = runtime.ready(key, uuid)
            fit = TuningProgress(
                **asdict(ready),
                seq=1,
                stage="fit",
                total=2,
                remaining=2,
                model_count=2,
                updated_at_utc="",
                target="return_0_30",
                target_index=2,
                trial_number=0,
                ordinal=1,
                iteration=7,
                max_iterations=100,
            )
            study.set_user_attr("status", "RUNNING")
            publish(fit)
            async with user_simulation(page) as user:
                await user.open("/")
                await user.should_see("반복 7/100", retries=50)
                view = views[0]
                study.set_user_attr("status", "FAILED")
                publish(replace(fit, seq=2, stage="error", status="FAILED"))
                await view.poll()
                assert view.timer.active
                assert view.info.text == "재시도 대기 중"
                assert view.panel.status.text == "재시도 대기 중"
                assert "실행 실패" not in view.panel.live.text
                assert view.snapshot["status"] == "FAILED"
                assert view.resumable_study is None and view.panel.active
                deadline = view._retry_until
                assert deadline > 0
                if not live_terminal:
                    # Expiry must restore a genuine failure even if Optuna is unchanged.
                    view._retry_until = 0
                    await view.poll()
                    assert view.panel.status.text == "실행 실패"
                    assert "실행 실패" in view.panel.live.text
                    assert not view.timer.active
                    assert view.resumable_study == view.snapshot
                    view._retry_until = deadline
                preparing = replace(
                    fit, attempt=2, stage="prepare", study_uuid=None,
                    target=None, iteration=None, trial_number=None,
                )
                second = replace(fit, attempt=2, seq=2, iteration=8)
                if live_terminal:
                    # A live update can precede the reader's view of the next attempt.
                    send(preparing)
                    await view.poll()
                    assert "시도 1" in view.panel.live.text and view.timer.active
                    assert view.panel.status.text == "재시도 대기 중"
                    assert "실행 실패" not in view.panel.live.text
                    assert view.reader.timings["attempts"][-1]["attempt"] == 1
                retry = replace(key, attempt=2)
                runtime.register(retry)
                # Registration and the first saved event are separate transactions.
                await view.poll()
                assert view.reader.event is None and view.timer.active
                assert view._retry_until == deadline
                assert view.panel.status.text == "시도 2 · 입력 준비 중"
                # The active owner must keep polling even after the grace period.
                view._retry_until = 0
                await view.poll()
                assert view.timer.active
                # The prepare event can arrive before Optuna replaces FAILED.
                publish(preparing)
                await view.poll()
                assert view.panel.status.text == "시도 2 · 입력 준비 중"
                assert view.snapshot["status"] == "FAILED"
                assert view.timer.active
                runtime.ready(retry, uuid)
                study.set_user_attr("status", "RUNNING")
                publish(second)
                await user.should_see("반복 8/100", retries=60)
                assert view.reader.event == second
                assert view.panel.status.text == "탐색 중"
                view.timer.deactivate()
                await view.refresh_local()
                assert view.timer.active
                # Control the lock's first poll, then let the timer recover on its own.
                view.timer.deactivate()
                study.set_user_attr("status", "PARTIAL")
                terminal = replace(second, seq=3, stage="done", status="PARTIAL")
                assert runtime.save(terminal, summary={"seconds": {"fit": 2}})
                if live_terminal:
                    send(terminal)
                with closing(sqlite3.connect(runtime.path)) as writer:
                    writer.execute("BEGIN EXCLUSIVE")
                    await view.poll()
                    assert view.reader.event == second
                    assert view.panel.live.visible and view.panel.timing.visible
                    assert view.timer.active
                    await user.should_see("진행 기록 조회 지연", retries=60)
                # The live callback can show the final status before SQLite recovers.
                await user.should_not_see("진행 기록 조회 지연", retries=120)
                await user.should_see("실행 종료", retries=60)
                assert view.reader.event == terminal
                assert view.panel.status.text == "일부 완료"
                assert view.resumable_study == view.snapshot
                assert view.reader.timings["attempts"][-1]["seconds"]["fit"] == 2
                assert not view.timer.active

    asyncio.run(interact())


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_stop_during_retry_preserves_request_and_fences_other_region(tmp_path, region):
    from dataclasses import asdict, replace

    from ai_backend.training.tuning_control import TuningControl, request_stop
    from ai_backend.training.tuning_progress import (
        Execution,
        TuningProgress,
        TuningRuntime,
    )
    from ai_backend.training.tuning_storage import open_tuning_study
    from ai_backend.ui.training_job import TrainingJob
    from ai_backend.ui.tuning_workspace import TuningWorkspace

    runtime = TuningRuntime(tmp_path, "demo", region=region)
    job = TrainingJob()
    send = job.tuning_sink()
    key = Execution(region, "demo")
    views = []

    def page():
        view = TuningWorkspace(tmp_path, lambda *_: None, job=job, region=region)
        views.append(view)
        view.show(True)

    async def interact():
        metadata = {
            "region": region,
            "sampler": "random",
            "seed": 42,
            "n_trials": 2,
            "selection_metric": "mae",
            "algorithm": "lightgbm",
        }
        runtime.register(key)
        control = TuningControl(runtime, key)
        with open_tuning_study(tmp_path, "demo", False, metadata) as study:
            uuid = study.user_attrs["study_uuid"]
            ready = runtime.ready(key, uuid)
            control.bind("demo", uuid)
            fit = TuningProgress(
                **asdict(ready),
                seq=1,
                stage="fit",
                total=2,
                remaining=2,
                model_count=2,
                updated_at_utc="",
            )
            study.set_user_attr("status", "RUNNING")
            assert runtime.save(fit)
            # Even identical Study and execution identifiers cannot cross regions.
            other = "daejeon" if region == "seoul" else "seoul"
            send(replace(fit, region=other, seq=10, stage="error", status="FAILED"))
            async with user_simulation(page) as user:
                await user.open("/")
                view = views[0]
                # Let show() finish its scheduled refresh before requesting another poll.
                await user.should_see("demo", retries=100)
                user.find(marker="open-study").click()
                await user.should_see("현재 Trial 완료 후 중지", retries=100)
                with user:
                    assert view.panel.status.text == "탐색 중"
                    request_stop(runtime, ready)
                    await view.poll()
                    assert view.panel.status.text == "중지 예약됨"
                    control.close()
                    study.set_user_attr("status", "FAILED")
                    assert runtime.save(
                        replace(fit, seq=2, stage="error", status="FAILED")
                    )
                    await view.poll()
                    assert view.panel.status.text == "중지 승인 · 재시도 대기 중"
                    assert "시도 1 실패" in view.panel.live.text
                    assert "오류" not in view.stop_panel.info.text
                    assert view.resumable_study is None and view.timer.active

                    retry = replace(key, attempt=2)
                    runtime.register(retry)
                    control = TuningControl(runtime, retry)
                    await view.poll()
                    assert view.panel.status.text == "중지 승인 · 종료 처리 중"
                    assert view.resumable_study is None
                    runtime.ready(retry, uuid)
                    control.bind("demo", uuid)
                    assert not control.boundary(None)
                    control.close()
                    study.set_user_attr("status", "PARTIAL")
                    assert runtime.save(
                        replace(fit, attempt=2, stage="done", status="PARTIAL")
                    )
                    await view.poll()
                    assert view.panel.status.text == "일부 완료"
                    assert "이어 실행" in view.stop_panel.info.text
                    assert view.resumable_study == view.snapshot
                    assert view.resume_button.enabled and not view.timer.active

    asyncio.run(interact())


@pytest.fixture
def partial_run(tmp_path):
    """One durable recommendation while the local worker is still syncing."""
    from dataclasses import asdict

    from ai_backend.training.tuning_control import TuningControl
    from ai_backend.training.tuning_progress import (
        Execution,
        TuningProgress,
        TuningRuntime,
    )
    from ai_backend.training.tuning_storage import open_tuning_study

    runtime = TuningRuntime(tmp_path, "demo", region="seoul")
    key = Execution("seoul", "demo")
    runtime.register(key)
    control = TuningControl(runtime, key)
    metadata = {
        "sampler": "random",
        "seed": 42,
        "n_trials": 2,
        "selection_metric": "rmse",
        "algorithm": "catboost",
    }
    with open_tuning_study(tmp_path, "demo", False, metadata) as study:
        uuid = study.user_attrs["study_uuid"]
        ready = runtime.ready(key, uuid)
        control.bind("demo", uuid)
        trial = study.ask()
        record = scored_trial(0)
        for field in ("training_settings", "validation"):
            trial.set_user_attr(field, record[field])
        study.tell(trial, record["score"])
        study.set_user_attr("status", "PARTIAL")
        event = TuningProgress(
            **asdict(ready),
            seq=1,
            stage="record",
            total=2,
            remaining=1,
            model_count=4,
            updated_at_utc="",
        )
        assert runtime.save(event)
        yield runtime, control, event


@asynccontextmanager
async def opened_local_study(tmp_path):
    from ai_backend.ui.tuning_workspace import TuningWorkspace

    views = []

    def page():
        view = TuningWorkspace(
            tmp_path, lambda *_: None, on_resume=lambda: asyncio.sleep(0)
        )
        views.append(view)
        view.show(True)

    async with user_simulation(page) as user:
        await user.open("/")
        await user.should_see("demo", retries=100)
        view = views[0]
        with user:
            # Drive each poll explicitly, including the overlapping reads.
            view.timer.interval = 60
            await view.open_selected()
            assert view.snapshot["ranking"]
            yield view


def assert_following(view):
    assert view.timer.active
    assert not view.panel.apply.enabled
    assert not view.resume_button.enabled
    assert view.resumable_study is None


def test_progress_error_during_stop_keeps_actions_locked(
    tmp_path, partial_run, monkeypatch
):
    from ai_backend.training.tuning_control import request_stop

    runtime, control, event = partial_run
    request_stop(runtime, event.key)
    assert not control.boundary(0)

    async def interact():
        async with opened_local_study(tmp_path) as view:
            assert_following(view)
            with monkeypatch.context() as patch:
                patch.setattr(
                    view.reader.runtime,
                    "read_snapshot",
                    Mock(side_effect=OSError("read")),
                )
                await view.poll()
                assert_following(view)
                assert view.reader.event == event
                assert "조회" in view.info.text
            await view.poll()
            assert_following(view)
            assert "중지 승인" in view.panel.status.text
            control.close()
            assert runtime.save(replace(event, seq=2, stage="done", status="PARTIAL"))
            await view.poll()
            assert not view.timer.active
            assert view.panel.apply.enabled and view.resume_button.enabled

    asyncio.run(interact())


def test_overlapping_polls_keep_failed_transition(tmp_path, partial_run, monkeypatch):
    from ai_backend.ui import tuning_workspace

    runtime, control, event = partial_run

    async def interact():
        async with opened_local_study(tmp_path) as view:
            assert_following(view)
            control.close()
            # No timestamp fallback. Only the last displayed event proves the transition.
            failed = replace(event, seq=2, stage="error", status="FAILED")
            assert runtime.save(failed)
            read, release = asyncio.Event(), asyncio.Event()
            io_bound = tuning_workspace.run.io_bound

            async def delay_first_result(fn, *args, **kwargs):
                result = await io_bound(fn, *args, **kwargs)
                if fn == view.reader.read and not read.is_set():
                    read.set()
                    await release.wait()
                return result

            monkeypatch.setattr(tuning_workspace.run, "io_bound", delay_first_result)
            first = asyncio.create_task(view.poll())
            try:
                await asyncio.wait_for(read.wait(), timeout=10)
                assert view.reader.event == failed
                await view.poll()
            finally:
                release.set()
                await first
            assert_following(view)
            assert view.panel.status.text == "재시도 대기 중"
            runtime.register(replace(event.key, attempt=2, study_uuid=None))
            await view.poll()
            assert_following(view)
            assert view.panel.status.text == "시도 2 · 입력 준비 중"

    asyncio.run(interact())


@pytest.mark.parametrize("retry", [True, False])
def test_first_open_during_external_retry(tmp_path, partial_run, monkeypatch, retry):
    from ai_backend.ui import tuning_workspace

    runtime, control, event = partial_run
    control.close()
    now = datetime.now(UTC)
    wall_clock = Mock(wraps=datetime)
    wall_clock.now.return_value = now
    monkeypatch.setattr(tuning_workspace, "datetime", wall_clock)
    failed = replace(
        event,
        seq=2,
        stage="error",
        status="FAILED",
        updated_at_utc=(now - timedelta(seconds=2)).isoformat(),
    )
    assert runtime.save(failed)
    clock = Mock(return_value=100.0)
    monkeypatch.setattr(tuning_workspace, "monotonic", clock)

    async def interact():
        async with opened_local_study(tmp_path) as view:
            assert_following(view)
            assert view.panel.status.text == "재시도 대기 중"
            assert view.snapshot["status"] == "PARTIAL"
            assert view._retry_until == 104
            if retry:
                runtime.register(replace(event.key, attempt=2, study_uuid=None))
                await view.poll()
                assert_following(view)
                assert view.panel.status.text == "시도 2 · 입력 준비 중"
            else:
                clock.return_value = 105
                for _ in range(2):
                    await view.poll()
                    assert not view.timer.active
                    assert view.panel.status.text == "일부 완료"
                    assert view.panel.apply.enabled and view.resume_button.enabled

    asyncio.run(interact())


@pytest.mark.parametrize("age,attempt", [(60, 1), (-60, 1), (None, 1), (0, 2)])
def test_external_failure_without_retry_window(tmp_path, partial_run, age, attempt):
    runtime, control, event = partial_run
    control.close()
    if attempt == 2:
        assert runtime.save(replace(event, seq=2, stage="error", status="FAILED"))
        key = replace(event.key, attempt=2, study_uuid=None)
        runtime.register(key)
        runtime.ready(key, event.study_uuid)
    stamp = (
        "bad"
        if age is None
        else (datetime.now(UTC) - timedelta(seconds=age)).isoformat()
    )
    assert runtime.save(
        replace(
            event,
            attempt=attempt,
            seq=2,
            stage="error",
            status="FAILED",
            updated_at_utc=stamp,
        )
    )

    async def interact():
        async with opened_local_study(tmp_path) as view:
            assert not view.timer.active
            assert view.panel.status.text == "일부 완료"
            assert view.panel.apply.enabled and view.resume_button.enabled

    asyncio.run(interact())


def test_cumulative_details_use_pooled_metrics_and_leave_ranking_untouched():
    from ai_backend.training.prediction_horizons import PredictionHorizon

    trial = scored_trial(0)
    validation = trial["validation"]
    overall = validation["overall"]
    for key in PredictionHorizon(120).targets:
        overall.setdefault(key, {"samples": 8, "mae": 1, "rmse": 1, "mse": 1})
    validation["monthly"] = {"2024-01": {"rental_0_120": {"rmse": 999}}}
    overall["rental_0_120"] = {"rmse": 2, "mae": 1, "bias": -0.75}
    overall["return_0_120"] = {"rmse": 6, "mae": 3, "bias": 0.25}
    ranking = [{"trial": 0, "score": 1}]
    from ai_backend.training.tuning_options import resolve_tuning_options

    options = resolve_tuning_options("lightgbm", {"preset": "lightgbm-fast"})
    report = {
        "algorithm": "lightgbm",
        "sampler": "tpe",
        "seed": 42,
        "tuning_options": options.to_dict(),
        "search_space": options.space("lightgbm").to_dict(),
        "study_id": "study",
        "max_minutes": 120,
        "selection_metric": "mae",
        "trials": [trial],
        "trial_counts": {"COMPLETE": 1},
        "status": "COMPLETE",
        "n_trials": 1,
        "remaining_trials": 0,
        "ranking": ranking,
    }

    def page():
        panel = TuningResults(Mock())
        panel.update(report)
        assert panel.strategy.text == "LightGBM 빠른 탐색 · TPE · 초기 후보 2개 · 시드 42"
        assert json.loads(panel.space.text) == report["search_space"]
        assert panel.cumulative.rows == [
            {"label": "대여", "mae": "1", "rmse": "2", "bias": "-0.75"},
            {"label": "반납", "mae": "3", "rmse": "6", "bias": "0.25"},
            {"label": "두 방향 평균", "mae": "2", "rmse": "4", "bias": "-0.25"},
        ]
        del overall["return_0_120"]["rmse"]
        panel.update(report)
        assert panel.cumulative.rows[-1]["rmse"] == "—"
        assert panel.cumulative.rows[-1]["mae"] == "2"
        del overall["rental_0_120"], overall["return_0_120"]
        panel.update(report)
        assert all(row["bias"] == "—" for row in panel.cumulative.rows)
        assert panel.picker.value == 0 and panel.apply.enabled
        assert panel.report["selection_metric"] == "mae"
        assert panel.report["ranking"] == [{"trial": 0, "score": 1}]

    async def interact():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see(marker="tuning-cumulative")

    asyncio.run(interact())
