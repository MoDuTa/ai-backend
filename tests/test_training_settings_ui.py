"""Exercise the training tab with real monthly inputs and saved Model C bundles."""

import asyncio
import json
from functools import partial
from pathlib import Path

import pytest
from nicegui import ui
from nicegui.testing.user import User
from nicegui.testing.user_simulation import user_simulation
from test_model_c_training import make_training_fixture

from ai_backend.training.model_c_data import TARGETS
from ai_backend.training.model_catalog import read_model_run
from ai_backend.training.run_history import read_run_export, tracking_client
from ai_backend.training.training_settings import resolve_training_settings
from ai_backend.ui.dashboard import dashboard


@pytest.fixture
def dashboard_page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    datasets, _ = make_training_fixture(tmp_path)
    drive = tmp_path / "drive"
    drive.mkdir()
    monkeypatch.setenv("MODUTA_MLFLOW_DIR", str(tmp_path / "tracking"))
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    return partial(dashboard, drive, datasets, tmp_path / "models", tmp_path / "jobs")


async def select_months(user: User) -> None:
    await user.open("/")
    await user.should_see("Drive 연결됨", retries=50)
    user.find(kind=ui.tab, content="학습").click()
    [start] = user.find(kind=ui.button, content="학습 시작").elements
    assert not start.enabled
    user.find(kind=ui.checkbox, content="2024-01").click()
    for label in ("검증 시작 월", "검증 종료 월"):
        [field] = user.find(kind=ui.select, content=label).elements
        with user:
            field.set_value("2024-02")
    assert start.enabled


def set_field(user: User, name: str, value: str | float) -> None:
    control = user.find(marker=f"setting-{name}")
    [field] = control.elements
    if isinstance(field, ui.input):
        control.clear().type(str(value))
    else:
        with user:
            field.set_value(value)


def test_switching_algorithms_and_modes_preserves_months_and_validates_settings(
    dashboard_page,
) -> None:
    async def interact() -> None:
        async with user_simulation(dashboard_page) as user:
            await select_months(user)
            [start] = user.find(kind=ui.button, content="학습 시작").elements
            user.find(marker="mode-custom").click()
            set_field(user, "objective", "huber")
            await user.should_see(marker="setting-alpha")
            set_field(user, "objective", "regression")
            await user.should_not_see(marker="setting-alpha")

            user.find(marker="algorithm-catboost").click()
            set_field(user, "objective", "Huber")
            await user.should_see(marker="setting-delta")
            user.find(marker="settings-advanced").click()
            set_field(user, "bootstrap_type", "Bernoulli")
            await user.should_see(marker="setting-subsample")
            await user.should_not_see(marker="setting-bagging_temperature")
            set_field(user, "grow_policy", "Depthwise")
            set_field(user, "boosting_type", "Ordered")
            await user.should_see("grow_policy=SymmetricTree")
            assert not start.enabled
            user.find(marker="settings-reset").click()
            assert start.enabled
            await user.should_not_see(marker="setting-delta")

            user.find(marker="algorithm-xgboost").click()
            user.find(marker="mode-default").click()
            await user.should_not_see(marker="setting-rounds")
            [month] = user.find(kind=ui.checkbox, content="2024-01").elements
            assert month.value
            for label in ("검증 시작 월", "검증 종료 월"):
                [field] = user.find(kind=ui.select, content=label).elements
                assert field.value == "2024-02"
            assert start.enabled

    asyncio.run(interact())


@pytest.mark.parametrize(
    ("algorithm", "overrides"),
    [
        ("lightgbm", {}),
        ("xgboost", {"objective": "count:poisson", "rounds": 3, "learning_rate": 0.07}),
        ("catboost", {"objective": "Huber", "delta": 1.5, "rounds": 3}),
        (
            "random_forest",
            {"objective": "absolute_error", "max_samples": 0.4, "rounds": 3},
        ),
    ],
    ids=[
        "lightgbm-default",
        "xgboost-custom",
        "catboost-custom",
        "random-forest-custom",
    ],
)
def test_dashboard_trains_and_shares_the_selected_settings(
    dashboard_page,
    tmp_path: Path,
    algorithm: str,
    overrides: dict,
) -> None:
    title = "서울 1월 / 날씨 비교 👩\u200d💻" if overrides else ""
    description = (
        "강수형태 추가\n출퇴근 시간대 오차 비교" if algorithm != "catboost" else ""
    )

    async def train() -> dict:
        async with user_simulation(dashboard_page) as user:
            await select_months(user)
            if title:
                user.find(marker="run-title").type(f"  {title}  ")
            [notes] = user.find(marker="run-description").elements
            with user:
                notes.set_value(f"  {description}  ")
            user.find(marker=f"algorithm-{algorithm}").click()
            [selection_metric] = user.find(
                kind=ui.select, content="모델 선택 지표"
            ).elements
            with user:
                selection_metric.set_value("mse")
            if overrides:
                user.find(marker="mode-custom").click()
                for name, value in overrides.items():
                    set_field(user, name, value)
            [details] = user.find(kind=ui.expansion, content="실제 적용 설정").elements
            with user:
                details.set_value(True)
            [summary] = user.find(marker="effective-settings").elements
            displayed = json.loads(summary.text)
            start = user.find(kind=ui.button, content="학습 시작")
            [button] = start.elements
            start.click()
            # A second click can already be queued before the browser shows "disabled".
            start.trigger("click")
            await asyncio.sleep(0)
            assert not button.enabled
            assert not notes.enabled
            await user.should_see("공유 Drive 게시 완료", retries=300)
            if title:
                await user.should_see(f"학습과 검증 완료 · {title}")
            assert button.enabled
            assert notes.enabled
            user.find(kind=ui.tab, content="성능 검증").click()
            [model_path] = (tmp_path / "models").glob("run-*")
            model = read_model_run(model_path, "로컬")
            marker = f"select-{model.identity}"
            await user.should_see(marker=marker, retries=100)
            user.find(marker=marker).click()
            await user.should_see(f"실행 제목 · {model.title}")
            if description:
                [display] = user.find(marker="model-description").elements
                assert display.text == description
            else:
                await user.should_not_see(marker="model-description")
            return displayed

    displayed = asyncio.run(train())
    expected = resolve_training_settings(algorithm, overrides)
    [local_folder] = (tmp_path / "models").glob("run-*")
    shared_folder = tmp_path / "drive" / "models" / algorithm / local_folder.name
    for folder in (local_folder, shared_folder):
        bundle = read_model_run(folder, "대시보드 테스트")
        expected_title = title or bundle.manifest["created_at_kst"][:10]
        assert bundle.title == bundle.manifest["run_title"] == expected_title
        assert bundle.description == description
        assert bundle.version == local_folder.name == bundle.manifest["run_id"]
        assert bundle.label.endswith(expected_title)
        assert bundle.manifest["selection_metric"] == "mse"
        metrics = json.loads(
            (bundle.artifact_dir / "metrics.json").read_text(encoding="utf-8")
        )
        assert (
            metrics["selection_score"] == metrics["target_averages"]["overall"]["mse"]
        )
        assert set(metrics["comparison_context"]["datasets"]) == {"2024-02"}
        assert bundle.algorithm == algorithm
        assert bundle.training_months == ("2024-01",)
        assert bundle.validation_months == ("2024-02",)
        assert set(bundle.files) == set(TARGETS)
        assert bundle.manifest["training_settings"] == displayed == expected
    export = read_run_export(shared_folder)
    local_run = tracking_client(tmp_path / "tracking").get_run(export["info"]["run_id"])
    assert local_run.info.run_name == export["info"]["run_name"] == expected_title
    assert local_run.data.tags["moduta.run_id"] == local_folder.name
    for tags in (local_run.data.tags, export["tags"]):
        assert tags.get("mlflow.note.content", "") == description
    assert local_run.info.status == "FINISHED"
    assert local_run.data.metrics["validation/score"] == metrics["selection_score"]
    assert (
        local_run.data.metrics["validation/four_target_mean/mse"]
        == metrics["selection_score"]
    )
    for params in (local_run.data.params, export["params"]):
        assert params["selection_metric"] == "mse"
        assert params["algorithm"] == algorithm
        assert {key: params[key] for key in expected} == {
            key: str(value) for key, value in expected.items()
        }
