"""서울·대전 모델 C의 선택 전 안내와 실제 강화학습 목록을 대조한다."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from nicegui import ui
from nicegui.testing.user_simulation import user_simulation

from ai_backend.features.registry import GROUP_OUTPUT_COLUMNS
from ai_backend.rebalancing.evaluation import supervised
from ai_backend.training.model_catalog import read_model_run
from ai_backend.training.prediction_horizons import PredictionHorizon
from ai_backend.training.run_history import Operator
from ai_backend.ui import model_validation, rl_workspace
from ai_backend.ui.rl_compatibility import (
    excluded_models,
    model_period,
    preview,
    saved_model,
)
from ai_backend.ui.rl_runs import prediction_models
from ai_backend.ui.training_features import TrainingFeaturePicker
from ai_backend.ui.training_job import TrainingJob
from ai_backend.ui.training_settings_state import TrainingSettingsState


def model(root, name, columns, minutes=120):
    folder = root / ("run-" + name)
    folder.mkdir(parents=True)
    files = {key: f"{key}.txt" for key in PredictionHorizon(minutes).targets}
    for filename in files.values():
        (folder / filename).write_text(name, encoding="utf8")
    (folder / "manifest.json").write_text(
        json.dumps(
            {
                "profile": "features-base",
                "algorithm": "lightgbm",
                "max_minutes": minutes,
                "models": files,
                "training_months": ["2024-01"],
                "validation_months": ["2024-02"],
                "tuning_validation_months": ["2024-12"],
                "feature_columns": columns,
            }
        ),
        encoding="utf8",
    )
    return read_model_run(folder, "로컬")


def test_catalog_shares_exclusions_and_date(tmp_path):
    valid = model(tmp_path, "valid", ["station_no", "season"])
    model(tmp_path, "bus", ["station_no", "bus_avg_boardings"])
    model(tmp_path, "short", ["station_no"], 60)
    (tmp_path / "run-incomplete").mkdir()
    labels, paths = prediction_models(tmp_path, None, "seoul")
    excluded, skipped = excluded_models(tmp_path, None, "seoul")
    assert set(labels) == set(paths)
    assert paths == {valid.identity: valid.folder}
    assert skipped == 1
    assert len(excluded) == 2
    assert any("bus_avg_boardings" in reason for _, reason in excluded)
    assert any("60분 선택" in reason for _, reason in excluded)
    assert model_period(valid) == "2025-01"
    assert saved_model(valid).compatible
    assert not prediction_models(tmp_path, None, "daejeon")[0]


def test_group_checks_follow_predictor(monkeypatch):
    assert "연계 불가" in preview("seoul", 120, ["bus", "unknown"], "2024-12", {})
    assert "연계 불가" in preview("daejeon", 30, [], "2024-12", {})
    assert "피처 호환" in preview("daejeon", 120, ["profile_windows"], "2024-12", {})
    assert "피처 호환" in preview("seoul", 120, ["usual_pf"], "2024-12", {})
    assert "연계 불가" in preview("seoul", 120, ["usual_rentals"], "2024-12", {})
    monkeypatch.setattr(
        supervised,
        "supported_columns",
        lambda region: (
            supervised.fixed_columns(region) | set(GROUP_OUTPUT_COLUMNS["recent_usage"])
        ),
        raising=False,
    )
    assert "피처 호환" in preview("daejeon", 120, ["recent_usage"], "2024-12", {})


@pytest.mark.parametrize(
    ("region", "key"), [("seoul", "bus"), ("daejeon", "recent_usage")]
)
def test_picker_removes_only_unsupported(tmp_path, region, key, monkeypatch):
    monkeypatch.setattr(
        supervised, "supported_columns", supervised.fixed_columns, raising=False
    )
    settings = TrainingSettingsState()
    selection = SimpleNamespace(max_minutes=120, validation_end="2024-12")

    def page():
        def update():
            picker.summarize(settings)
            picker.show_compatibility(settings, selection, region, ())

        picker = TrainingFeaturePicker(update)
        picker.configure(
            region, tmp_path, "features-test", ("month", "season", key), {}
        )
        update()

    async def exercise():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("강화학습 연계 불가")
            user.find(marker="rl-fixed-only").click()
            await user.should_see("기간상 첫 후보 2025-01")
            [groups] = user.find(marker="training-features").elements
            assert groups.value == ["month", "season"]
            with user:
                groups.set_value([key])
            user.find(marker="rl-fixed-only").click()
            assert groups.value == []
            await user.should_see("필수 입력만")
            await user.should_not_see(marker="rl-fixed-only")

    asyncio.run(exercise())


def test_validation_filter(tmp_path):
    ok = model(tmp_path, "valid", ["station_no"])
    bad = model(tmp_path, "bad", ["bus_avg_boardings"])

    def page():
        model_validation.validation_workspace(
            tmp_path, tmp_path, lambda: None, Operator("tester")
        )

    async def exercise():
        async with user_simulation(page) as user:
            await user.open("/")
            user.find(kind=ui.button, content="모델 새로고침").click()
            await user.should_see(marker=f"select-{bad.identity}", retries=60)
            user.find(marker=f"select-{bad.identity}").click()
            await user.should_see("미지원 입력 열 · bus_avg_boardings")
            user.find(marker="validation-rl-only").click()
            await user.should_not_see(marker=f"select-{bad.identity}")
            user.find(marker=f"select-{ok.identity}").click()
            await user.should_see("기간상 첫 후보 2025-01")

    asyncio.run(exercise())


def test_rl_exclusions(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(rl_workspace, "available", lambda: True)
    valid = model(tmp_path, "good", ["station_no"])
    model(tmp_path, "bad", ["bus_avg_boardings"])

    def page():
        rl_workspace.rl_workspace(
            TrainingJob(), lambda: tmp_path, lambda: True, models_dir=tmp_path
        )

    async def exercise():
        async with user_simulation(page) as user:
            await user.open("/")
            user.find(kind=ui.button, content="120분 모델 C 불러오기").click()
            await user.should_see("사용 가능한 120분 모델 C 1개", retries=60)
            user.find(marker="rl-exclusions").click()
            await user.should_see("제외된 모델 1개", retries=50)
            [predictor] = user.find(
                kind=ui.select, content="학습용 수요 예측기"
            ).elements
            assert set(predictor.options) == {"average", valid.identity}

    asyncio.run(exercise())
