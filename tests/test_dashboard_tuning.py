"""Follow a real study through the dashboard and refit the selected (second-ranked) candidate."""

import asyncio
import json
from functools import partial
from threading import Event

from nicegui import ui
from nicegui.testing.user_simulation import user_simulation
from prefect.testing.utilities import prefect_test_harness
from test_model_c_training import make_training_fixture
from test_training_settings_ui import select_months

from ai_backend.training import tune_model_c as tuner
from ai_backend.training.model_catalog import read_model_run
from ai_backend.training.tuning_storage import load_local_study
from ai_backend.ui.dashboard import dashboard


def test_dashboard_tunes_reopens_and_refits_the_chosen_trial(tmp_path, monkeypatch):
    datasets, _ = make_training_fixture(tmp_path)
    models, studies = tmp_path / "models", tmp_path / "studies"
    drive = tmp_path / "drive"
    drive.mkdir()
    monkeypatch.setenv("MODUTA_MLFLOW_DIR", str(tmp_path / "mlflow"))
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    page = partial(dashboard, drive, datasets, models, tmp_path / "jobs", studies)

    # Keep the second trial in flight long enough to see a real intermediate DB snapshot.
    continue_trial = Event()
    evaluate = tuner._evaluate_trial

    def evaluate_after_poll(trial, *args):
        if trial.number == 1:
            assert continue_trial.wait(timeout=45), (
                "진행 중인 Trial이 화면에 표시되지 않았습니다."
            )
        return evaluate(trial, *args)

    monkeypatch.setattr(tuner, "_evaluate_trial", evaluate_after_poll)

    async def run():
        async with user_simulation(page) as user:
            await select_months(user)
            user.find(marker="mode-optuna").click()
            for key, value in (
                ("tuning-trials", "2"),
                ("tuning-rounds-low", "1"),
                ("tuning-rounds-high", "3"),
            ):
                [control] = user.find(marker=key).elements
                with user:
                    control.set_value(value)
            [metric] = user.find(kind=ui.select, content="모델 선택 지표").elements
            with user:
                metric.set_value("mse")
            await user.should_see("2 Trial · 최대 8회")
            button = user.find(kind=ui.button, content="튜닝 시작")
            button.click()
            button.trigger("click")
            try:
                await user.should_see("1 / 2 Trial 처리", retries=800)
                await user.should_see(marker="tuning-chart")
                [apply] = user.find(marker="apply-trial").elements
                assert not apply.enabled
            finally:
                continue_trial.set()
            await user.should_see("탐색 완료", retries=800)
            await user.should_see("2 / 2 Trial 처리")
            [action] = user.find(marker="apply-trial").elements
            for _ in range(200):
                if action.enabled:
                    break
                await asyncio.sleep(0.1)
            assert action.enabled
            assert not list(models.glob("run-*"))
            databases = list(studies.glob("*/study.sqlite3"))
            assert len(databases) == 1
            name = databases[0].parent.name

        # Re-open as a fresh client so recommendations must come from the local database.
        async with user_simulation(page) as user:
            await select_months(user)
            user.find(marker="mode-optuna").click()
            [local] = user.find(marker="local-study").elements
            for _ in range(100):
                if name in local.options:
                    break
                await asyncio.sleep(0.1)
            assert name in local.options
            with user:
                local.set_value(name)
            user.find(marker="open-study").click()
            await user.should_see("탐색 완료")
            [picker] = user.find(marker="recommended-trial").elements
            assert len(picker.options) == 2
            second = list(picker.options)[1]
            with user:
                picker.set_value(second)
            [detail] = user.find(marker="trial-settings").elements
            expected = json.loads(detail.text)
            user.find(marker="apply-trial").click()
            await user.should_see(f"불러온 설정 · {name} · Trial {second}")
            [config] = user.find(kind=ui.expansion, content="실제 적용 설정").elements
            with user:
                config.set_value(True)
            [form_json] = user.find(marker="effective-settings").elements
            assert json.loads(form_json.text) == expected
            user.find(kind=ui.button, content="학습 시작").click()
            await user.should_see("공유 Drive 게시 완료", retries=450)
            return name, second, expected

    with prefect_test_harness():
        name, number, expected = asyncio.run(run())
    [folder] = models.glob("run-*")
    model = read_model_run(folder, "대시보드")
    study = load_local_study(studies, name)
    assert (
        expected
        == study.trials[number].user_attrs["training_settings"]
        == model.manifest["training_settings"]
    )
    assert model.manifest["selection_metric"] == "mse"
    assert sorted(model.manifest["datasets"], key=str) == sorted(
        study.user_attrs["datasets"], key=str
    )
