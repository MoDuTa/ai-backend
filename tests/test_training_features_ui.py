"""학습 탭의 피처 선택이 원본 변경 없이 모델과 실험에 전달되는지 확인한다."""

import asyncio
import json
from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from nicegui import ui
from nicegui.testing.user_simulation import user_simulation
from test_daejeon_training import monthly as monthly  # noqa: PLC0414
from test_regional_dashboard import select_daejeon
from test_training_settings_ui import dashboard_page as dashboard_page  # noqa: PLC0414
from test_training_settings_ui import select_months, set_field

from ai_backend.training.feature_coverage import Coverage, PeriodReport, Rate
from ai_backend.training.model_catalog import read_model_run
from ai_backend.ui import dashboard as dashboard_ui
from ai_backend.ui.tab_state import TabState
from ai_backend.ui.training_features import TrainingFeaturePicker
from ai_backend.ui.training_settings_state import TrainingSettingsState


def test_copied_features_follow_available_inputs_and_trial_stays_locked(tmp_path):
    state = TrainingSettingsState()
    model = SimpleNamespace(
        version="original",
        algorithm=state.algorithm,
        validation_months=("2024-02",),
        tuning_validation_months=(),
        profile="features-month-season",
        manifest={"training_settings": state.resolved()},
        training_features=("month", "season"),
    )

    def page():
        picker = TrainingFeaturePicker(lambda: picker.summarize(state))
        picker.configure("seoul", tmp_path, "features-month", ("month",), {})
        state.load_model(model)
        picker.summarize(state)
        assert not picker.allowed(state)

        def change_profile():
            assert picker.allowed(state)
            picker.configure("seoul", tmp_path, model.profile, ("month", "season"), {})
            picker.summarize(state)

        def trial():
            state.load_trial(
                state.algorithm,
                state.resolved(),
                source=({"training_features": ["month"]}, {}),
            )
            picker.summarize(state)
            assert picker.selected(state) == ("month",)

        ui.button("다른 학습셋", on_click=change_profile)
        ui.button("추천 설정", on_click=trial)

    async def exercise():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("선택한 학습셋에서 사용할 수 없는 피처가 있습니다")
            [groups] = user.find(marker="training-features").elements
            assert groups.value == ["month"]
            user.find(marker="accept-available-features").click()
            await user.should_see("피처를 변경했습니다")
            user.find(kind=ui.button, content="다른 학습셋").click()
            assert groups.value == ["month", "season"]
            user.find(kind=ui.button, content="추천 설정").click()
            await user.should_see("불러온 설정의 피처를 유지합니다")
            assert not groups.visible

    asyncio.run(exercise())


def test_copied_features_wait_for_months_and_restore_missing_groups(tmp_path):
    state = TrainingSettingsState()
    model = SimpleNamespace(
        version="original",
        algorithm=state.algorithm,
        validation_months=("2024-02",),
        tuning_validation_months=(),
        profile="features-unified2",
        manifest={"training_settings": state.resolved()},
        training_features=("season",),
    )
    valid = Rate(1, 1, (), ())
    empty = Rate(0, 1, (), ())

    def page():
        picker = TrainingFeaturePicker(lambda: picker.summarize(state))
        picker.configure(
            "seoul", tmp_path, model.profile, (), {}, error="학습·검증 기간 선택"
        )
        state.load_model(model)
        picker.summarize(state)
        assert not picker.allowed(state)

        def choose_months(rate):
            report = PeriodReport(
                {
                    "month": Coverage(valid, valid, {}),
                    "season": Coverage(rate, valid, {}),
                },
                {},
            )
            picker.configure("seoul", tmp_path, model.profile, (), {}, coverage=report)
            picker.summarize(state)
            assert picker.allowed(state) == bool(rate.valid)

        ui.button("전체 기간", on_click=lambda: choose_months(valid))
        ui.button("계절 결측 기간", on_click=lambda: choose_months(empty))

        def copy_again():
            state.load_model(model)
            picker.summarize(state)

        ui.button("다시 불러오기", on_click=copy_again)

    async def exercise():
        async with user_simulation(page) as user:
            await user.open("/")
            user.find(kind=ui.button, content="전체 기간").click()
            [groups] = user.find(marker="training-features").elements
            assert groups.value == ["season"]
            user.find(kind=ui.button, content="계절 결측 기간").click()
            await user.should_see(marker="accept-available-features")
            assert groups.value == []
            user.find(kind=ui.button, content="전체 기간").click()
            assert groups.value == ["season"]
            with user:
                groups.set_value(["month"])
            user.find(kind=ui.button, content="전체 기간").click()
            assert groups.value == ["month"]
            user.find(marker="restore-model-features").click()
            assert groups.value == ["season"]
            with user:
                groups.set_value(["month"])
            user.find(kind=ui.button, content="다시 불러오기").click()
            assert groups.value == ["season"]
            await user.should_not_see(marker="restore-model-features")

    asyncio.run(exercise())


@pytest.mark.parametrize("missing_before_switch", [True, False])
def test_copied_feature_edits_survive_algorithm_switch(tmp_path, missing_before_switch):
    state = TrainingSettingsState()
    model = SimpleNamespace(
        version="original", algorithm=state.algorithm, validation_months=("2024-02",),
        tuning_validation_months=(), profile="features-unified2",
        manifest={"training_settings": state.resolved()}, training_features=("month",),
    )
    valid = Rate(1, 1, (), ())
    empty = Rate(0, 1, (), ())

    def page():
        picker = TrainingFeaturePicker(lambda: picker.summarize(state))

        def period(season):
            report = PeriodReport({
                "month": Coverage(valid, valid, {}),
                "season": Coverage(season, valid, {}),
            }, {})
            picker.configure("seoul", tmp_path, model.profile, (), {}, coverage=report)
            picker.summarize(state)

        def switch(algorithm):
            state.set_algorithm(algorithm)
            picker.summarize(state)

        period(valid)
        state.load_model(model)
        picker.summarize(state)
        picker.groups.set_value(["season"])
        if missing_before_switch:
            period(empty)
            assert not picker.allowed(state)
        switch("xgboost")
        if not missing_before_switch:
            # 다른 알고리즘을 보는 동안에 바꾼 기간도 복귀 시 반영한다.
            period(empty)
        switch("lightgbm")
        assert not picker.allowed(state)
        assert picker.accept.visible
        assert picker.groups.value == []
        switch("xgboost")
        # 같은 원본 이름과 피처라도 알고리즘별 편집값을 구분한다.
        state.load_model(SimpleNamespace(**{
            **vars(model), "algorithm": state.algorithm,
            "manifest": {"training_settings": state.resolved()},
        }))
        picker.summarize(state)
        picker.groups.set_value([])
        period(valid)
        switch("lightgbm")
        assert picker.selected(state) == ("season",)
        assert picker.allowed(state) and not picker.accept.visible

        switch("xgboost")
        assert picker.selected(state) == ()
        switch("lightgbm")
        assert picker.selected(state) == ("season",)

        # 제외를 승인한 뒤에는 빈 선택(필수 입력만)도 그대로 보존한다.
        period(empty)
        picker.accept_available()
        switch("xgboost")
        period(valid)
        switch("lightgbm")
        assert picker.selected(state) == ()
        assert picker.allowed(state) and not picker.accept.visible

        # 같은 모델을 다시 복사하면 이전 초안을 재사용하지 않는다.
        switch("xgboost")
        state.load_model(model)
        picker.summarize(state)
        assert picker.selected(state) == ("month",)

    async def exercise():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("원본 모델의 피처를 불러왔습니다")

    asyncio.run(exercise())


@pytest.mark.parametrize("change", ["same", "path", "profile", "recopy"])
def test_reconnect_rechecks_paused_features_only_for_same_copy(tmp_path, change):
    state = TrainingSettingsState()
    model = SimpleNamespace(
        version="original", algorithm=state.algorithm, validation_months=("2024-02",),
        tuning_validation_months=(), profile="features-month-season",
        manifest={"training_settings": state.resolved()}, training_features=("month",),
    )

    def page():
        picker = TrainingFeaturePicker(lambda: picker.summarize(state))
        shared = tmp_path / "shared"
        picker.configure("seoul", shared, model.profile, ("month", "season"), {})
        state.load_model(model)
        picker.summarize(state)
        picker.groups.set_value(["season"])
        state.set_algorithm("xgboost")
        picker.summarize(state)
        saved = picker.shared_draft()
        picker.configure("seoul", tmp_path / "local", None, (), {})
        if change == "recopy":
            state.load_model(model)
            state.set_algorithm("xgboost")

        # 복구된 기간에는 계절 피처를 사용할 수 없다.
        root = tmp_path / "other" if change == "path" else shared
        profile = "features-month" if change == "profile" else model.profile
        picker.configure("seoul", root, profile, ("month",), {}, restored=saved)
        picker.summarize(state)
        state.set_algorithm("lightgbm")
        picker.summarize(state)
        if change == "same":
            assert picker.accept.visible and not picker.allowed(state)
            assert picker.selected(state) == ()
        else:
            assert not picker.accept.visible and picker.allowed(state)
            assert picker.selected(state) == ("month",)

    async def exercise():
        async with user_simulation(page) as user:
            await user.open("/")

    asyncio.run(exercise())


@pytest.mark.parametrize("switch_algorithm", [False, True])
@pytest.mark.parametrize("original", [None, ("dc", "month"), ("season",)])
def test_shared_copy_survives_drive_reconnect(tmp_path, monkeypatch, original, switch_algorithm):
    from test_target_bundle import seoul_plan

    from ai_backend.training.feature_coverage import period_report
    from ai_backend.ui import data_workspace

    plan = seoul_plan(tmp_path)
    for month in ("2024-01", "2024-02"):
        plan.generate(month)
        shared = plan.publish(month, plan.verify(month)).parent
    report = period_report(shared, ("2024-01",), ("2024-02",), "T01")
    assert "month" in report.automatic and "dc" not in report.selectable
    automatic = tuple(sorted(report.automatic))
    settings = TrainingSettingsState()
    settings.load_model(SimpleNamespace(
        version="shared-model", algorithm=settings.algorithm,
        validation_months=("2024-02",), tuning_validation_months=(),
        profile=plan.profile, manifest={"training_settings": settings.resolved()},
        training_features=original,
    ))
    monkeypatch.setattr(TrainingSettingsState, "from_tab", lambda _: settings)
    state = TabState("local", {
        "configured": str(plan.drive), "drive": str(plan.drive), "region": "seoul",
        "max_minutes": 60, "location": str(shared.parent), "profile": plan.profile,
        "checked": ["2024-01"], "start": "2024-02", "end": "2024-02",
        "target_choice": "T01", "tab": "training",
    })
    scan = data_workspace.list_datasets
    outage = False

    def scan_drive(root, *args, **kwargs):
        if root and outage:
            raise OSError("공유 학습셋 조회 실패")
        return scan(root, *args, **kwargs)

    monkeypatch.setattr(data_workspace, "list_datasets", scan_drive)
    estimates, submitted = [], []

    def capture(root, models, selection, **options):
        submitted.append((root, options["training_features"]))

    monkeypatch.setattr(dashboard_ui, "train_model_c", capture)
    monkeypatch.setattr(
        dashboard_ui.ResourcePreview, "select",
        lambda self, inputs: estimates.append(inputs.variants) if inputs else None,
    )
    job = dashboard_ui.TrainingJob()
    monkeypatch.setattr(job, "start", lambda label, run, **kwargs: run(None))
    page = partial(
        dashboard_ui.dashboard, plan.drive, plan.datasets, tmp_path / "models",
        tmp_path / "jobs", state=state, training_job=job,
    )

    async def exercise():
        nonlocal outage
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("Drive 연결됨", retries=100)
            await user.should_see("피처 보유율 · 피처 행 기준", retries=100)
            [mode] = user.find(marker="training-feature-mode").elements
            if original is None:
                assert mode.options[mode.value] == "원본 전체 피처"
                assert estimates[-1] == (None,)
                with user:
                    mode.set_value("all")  # 공통 학습셋의 자동 선택
                assert estimates[-1] == (automatic,)
                user.find(marker="restore-model-features").click()
                assert estimates[-1] == (None,)
                with user:
                    mode.set_value("all")
                expected = automatic
            elif "dc" in original:
                user.find(marker="accept-available-features").click()
                expected = ("month",)
            else:
                [groups] = user.find(marker="training-features").elements
                with user:
                    groups.set_value([])
                expected = ()
            assert estimates[-1] == (expected,)
            if switch_algorithm:
                user.find(marker="algorithm-xgboost").click()
                assert settings.algorithm == "xgboost"
            user.find(kind=ui.tab, content="데이터 목록·생성").click()
            refresh = user.find(kind=ui.button, content="목록 새로고침")
            outage = True
            refresh.click()
            await user.should_see("공유 학습셋 조회 실패", retries=100)
            outage = False
            refresh.click()
            await user.should_see("Drive 연결됨", retries=100)
            user.find(kind=ui.tab, content="학습").click()
            if switch_algorithm:
                user.find(marker="algorithm-lightgbm").click()
                assert settings.algorithm == "lightgbm"
            await user.should_see(marker="restore-model-features")
            await user.should_not_see(marker="accept-available-features")
            assert estimates[-1] == (expected,)
            if original is None:
                user.find(marker="restore-model-features").click()
                assert mode.options[mode.value] == "원본 전체 피처"
                expected = None
            user.find(kind=ui.button, content="학습 시작").click()
            for _ in range(100):
                if submitted:
                    break
                await asyncio.sleep(0.05)
            assert submitted == [(shared.parent, expected)]

    asyncio.run(exercise())


@pytest.fixture
def monthly_page(dashboard_page, tmp_path):
    root = tmp_path / "sets"
    profile = root / "features-month-season"
    (root / "features-base").rename(profile)
    for folder in profile.iterdir():
        path = folder / "features.parquet"
        table = pq.read_table(path)
        for column in ("month_of_year", "season"):
            table = table.append_column(column, pa.array([1] * len(table)))
        pq.write_table(table, path)
        manifest = folder / "manifest.json"
        info = json.loads(manifest.read_bytes())
        info["feature_groups"] = ["month", "season"]
        manifest.write_text(json.dumps(info), encoding="utf-8")
    return dashboard_page


@pytest.mark.parametrize("missing_month", ["2024-01", "2024-02"])
def test_legacy_optional_groups_follow_training_and_validation_months(
    dashboard_page, tmp_path, missing_month
):
    root = tmp_path / "sets"
    profile = root / "features-holidays-weather-precipitation-wx2"
    (root / "features-base").rename(profile)
    path = profile / missing_month / "manifest.json"
    info = json.loads(path.read_bytes())
    info["feature_groups"] = ["holidays", "weather", "precipitation"]
    info["missing_optional_groups"] = ["precipitation"]
    path.write_text(json.dumps(info), encoding="utf-8")

    async def exercise():
        async with user_simulation(dashboard_page) as user:
            await select_months(user)
            [mode] = user.find(marker="training-feature-mode").elements
            with user:
                mode.set_value("subset")
            [groups] = user.find(marker="training-features").elements
            assert set(groups.options) == {
                "holidays", "weather_temperature", "weather_humidity", "weather_wind",
            }
            with user:
                groups.set_value(["holidays"])
            user.find(kind=ui.checkbox, content="2024-01").click()
            if missing_month == "2024-01":
                assert groups.options["weather_precipitation"] == "강수량 및 강수형태"
            assert groups.value == ["holidays"]

    asyncio.run(exercise())


@pytest.mark.parametrize("missing_precipitation", [False, True])
def test_copied_weather_options_restore_after_selecting_months(
    dashboard_page, tmp_path, monkeypatch, missing_precipitation
):
    from ai_backend.training.build_targets import RECORDED_TARGET_BASIS
    from ai_backend.training.training_settings import resolve_training_settings

    root = tmp_path / "sets"
    profile = root / "features-weather-precipitation-wx2"
    (root / "features-base").rename(profile)
    for month in ("2024-01", "2024-02"):
        folder = profile / month
        file = folder / "manifest.json"
        info = json.loads(file.read_bytes())
        info["feature_groups"] = ["weather", "precipitation"]
        if missing_precipitation and month == "2024-02":
            info["missing_optional_groups"] = ["precipitation"]
        file.write_text(json.dumps(info), encoding="utf-8")
        path = folder / "features.parquet"
        table = pq.read_table(path)
        for key in (
            "temperature_c", "precipitation_1h_mm", "relative_humidity_pct", "wind_speed_ms"
        ):
            table = table.append_column(key, pa.array([1.0] * len(table)))
        rain_type = None if missing_precipitation and month == "2024-02" else 0
        table = table.append_column(
            "precipitation_type", pa.array([rain_type] * len(table), type=pa.uint8())
        )
        pq.write_table(table, path)

    callbacks = {}
    validation = dashboard_ui.validation_workspace

    def capture(*args, **kwargs):
        callbacks[kwargs["region"]] = kwargs["load_settings"]
        return validation(*args, **kwargs)

    monkeypatch.setattr(dashboard_ui, "validation_workspace", capture)
    model = SimpleNamespace(
        version="saved-weather",
        region="seoul",
        algorithm="lightgbm",
        profile=profile.name,
        manifest={
            "target_basis": RECORDED_TARGET_BASIS,
            "training_settings": resolve_training_settings("lightgbm"),
        },
        validation_months=("2024-02",),
        tuning_validation_months=(),
        training_features=("precipitation", "weather"),
    )

    async def exercise():
        async with user_simulation(dashboard_page) as user:
            await select_months(user)
            [mode] = user.find(marker="training-feature-mode").elements
            with user:
                mode.set_value("subset")
            [groups] = user.find(marker="training-features").elements
            assert {"weather", "precipitation"}.isdisjoint(groups.options)
            with user:
                callbacks["seoul"](model)
            [start] = user.find(kind=ui.button, content="학습 시작").elements
            assert start.enabled is not missing_precipitation
            if missing_precipitation:
                assert groups.value == ["weather"]
                assert "precipitation" not in groups.options
                await user.should_see(marker="accept-available-features")
            else:
                assert groups.value == ["precipitation", "weather"]
                await user.should_see("원본 모델의 피처를 불러왔습니다")

    asyncio.run(exercise())


def test_manual_subset_and_saved_settings(monthly_page, tmp_path, monkeypatch):
    estimates = []
    original = dashboard_ui.ResourcePreview.select

    def observe(self, inputs):
        if inputs:
            estimates.append(inputs.variants)
        original(self, inputs)

    monkeypatch.setattr(dashboard_ui.ResourcePreview, "select", observe)

    async def exercise():
        async with user_simulation(monthly_page) as user:
            await select_months(user)
            [mode] = user.find(marker="training-feature-mode").elements
            assert mode.value == "all"
            assert estimates[-1] == (None,)
            with user:
                mode.set_value("subset")
            [groups] = user.find(marker="training-features").elements
            assert groups.options == {"month": "월", "season": "계절"}
            with user:
                groups.set_value([])
            await user.should_see("필수 입력만")
            assert estimates[-1] == ((),)
            with user:
                groups.set_value(["month"])
            await user.should_see("2개 · 기본 + 월")
            assert estimates[-1] == (("month",),)
            [previous] = user.find(kind=ui.checkbox, content="2024-01").elements
            user.find(kind=ui.button, content="학습셋 새로고침").click()
            for _ in range(50):
                await asyncio.sleep(0.02)
                if previous.is_deleted:
                    break
            assert previous.is_deleted
            await user.should_see("2개 · 기본 + 월")
            user.find(marker="mode-custom").click()
            set_field(user, "rounds", 2)
            assert groups.value == ["month"]
            user.find(kind=ui.button, content="학습 시작").click()
            await user.should_see("공유 Drive 게시 완료", retries=400)
            [path] = (tmp_path / "models").glob("run-*")
            model = read_model_run(path, "로컬")
            assert model.training_features == ("month",)
            assert "month_of_year" in model.columns and "season" not in model.columns
            for file in (tmp_path / "sets").glob("*/*/features.parquet"):
                assert "season" in pq.read_schema(file).names
            with user:
                mode.set_value("all")
            assert estimates[-1] == (None,)
            user.find(kind=ui.tab, content="성능 검증").click()
            marker = f"select-{model.identity}"
            await user.should_see(marker=marker, retries=100)
            user.find(marker=marker).click()
            [saved] = user.find(kind=ui.expansion, content="저장된 학습 설정").elements
            with user:
                saved.set_value(True)
            user.find(marker="reuse-model-settings").click()
            await user.should_see("원본 모델의 피처를 불러왔습니다")
            assert mode.visible and groups.visible and groups.value == ["month"]
            assert estimates[-1] == (("month",),)
            with user:
                groups.set_value([])
            assert estimates[-1] == ((),)
            await user.should_see("필수 입력만")
            with user:
                mode.set_value("all")
            assert estimates[-1] == (None,)
            user.find(marker="restore-model-features").click()
            assert mode.value == "subset" and groups.value == ["month"]
            with user:
                groups.set_value(["season"])
            set_field(user, "rounds", 3)
            user.find(marker="mode-default").click()
            await user.should_not_see(marker="restore-model-features")
            user.find(marker="mode-custom").click()
            assert groups.value == ["season"]
            await user.should_see(marker="restore-model-features")
            await user.should_see("2개 · 기본 + 계절")
            user.find(marker="algorithm-xgboost").click()
            with user:
                groups.set_value(["month"])
            user.find(marker="algorithm-lightgbm").click()
            assert groups.value == ["season"]
            assert estimates[-1] == (("season",),)
            user.find(marker="run-title").type("서울 피처 수정")
            user.find(kind=ui.button, content="학습 시작").click()
            await user.should_see("학습과 검증 완료 · 서울 피처 수정", retries=400)
            [other] = set(path.parent.glob("run-*")) - {path}
            refit = read_model_run(other, "로컬")
            assert refit.training_features == ("season",)
            assert "season" in refit.columns and "month_of_year" not in refit.columns
            assert refit.tuning_validation_months == model.validation_months
            assert read_model_run(path, "로컬").training_features == ("month",)

    asyncio.run(exercise())


def test_reject_delayed_settings_from_other_region(dashboard_page, monkeypatch):
    callbacks = {}
    workspace = dashboard_ui.validation_workspace

    def capture(*args, **kwargs):
        callbacks[kwargs["region"]] = kwargs["load_settings"]
        return workspace(*args, **kwargs)

    monkeypatch.setattr(dashboard_ui, "validation_workspace", capture)

    async def exercise():
        async with user_simulation(dashboard_page) as user:
            await select_months(user)
            # 대전 패널의 이전 클릭이 서울을 선택한 뒤 도착한 경우
            with user:
                callbacks["daejeon"](SimpleNamespace(region="daejeon"))
            assert user.notify.contains("현재 선택한 지역의 모델만 불러올 수 있습니다.")

    asyncio.run(exercise())


def test_daejeon_reuses_generated_months(monthly, tmp_path):
    plan = replace(monthly, features=("month", "season"))
    for month in ("2025-06", "2025-07"):
        plan.generate(month)
    models = tmp_path / "models"
    page = partial(
        dashboard_ui.dashboard, plan.drive, plan.datasets, models, tmp_path / "jobs"
    )

    async def exercise():
        async with user_simulation(page) as user:
            region = await select_daejeon(user)
            user.find(kind=ui.tab, content="학습").click()
            [horizon] = user.find(marker="training-horizon").elements
            with user:
                horizon.set_value(60)
            await user.should_see(kind=ui.checkbox, content="2025-06", retries=100)
            [profile] = user.find(kind=ui.select, content="피처 조합").elements
            with user:
                profile.set_value(plan.profile)
            await user.should_see(marker="training-feature-mode")
            [mode] = user.find(marker="training-feature-mode").elements
            with user:
                mode.set_value("subset")
            [groups] = user.find(marker="training-features").elements
            with user:
                groups.set_value(["season"])
            user.find(kind=ui.checkbox, content="2025-06").click()
            for label in ("검증 시작 월", "검증 종료 월"):
                [field] = user.find(kind=ui.select, content=label).elements
                with user:
                    field.set_value("2025-07")
            user.find(marker="mode-custom").click()
            set_field(user, "rounds", 2)
            user.find(kind=ui.button, content="학습 시작").click()
            await user.should_see("공유 Drive 게시 완료", retries=400)
            [folder] = (models / "regions/daejeon").glob("run-*")
            model = read_model_run(folder, "로컬")
            assert model.training_features == ("season",)
            assert "season" in model.columns and "month_of_year" not in model.columns

            # 다른 설정으로 바꿔 둔 뒤 대전 모델을 불러와 원래 조합으로 재학습한다.
            with user:
                mode.set_value("all")
            user.find(marker="algorithm-catboost").click()
            user.find(kind=ui.tab, content="성능 검증").click()
            marker = f"select-{model.identity}"
            await user.should_see(marker=marker, retries=100)
            user.find(marker=marker).click()
            [saved] = user.find(kind=ui.expansion, content="저장된 학습 설정").elements
            with user:
                saved.set_value(True)
            user.find(marker="reuse-model-settings").click()
            await user.should_see(f"설정 원본 · {model.version}")
            await user.should_see("원본 모델의 피처를 불러왔습니다")
            [summary] = user.find(marker="effective-settings").elements
            assert json.loads(summary.text) == model.manifest["training_settings"]
            assert region.value == "daejeon"
            assert mode.visible and groups.visible and groups.value == ["season"]
            with user:
                groups.set_value(["month", "season"])
            user.find(marker="mode-optuna").click()
            await user.should_not_see(marker="restore-model-features")
            user.find(marker="mode-custom").click()
            assert groups.value == ["month", "season"]
            await user.should_see("피처를 변경했습니다")
            assert list(folder.parent.glob("run-*")) == [folder]

            user.find(marker="run-title").type("타슈 설정 재사용")
            user.find(kind=ui.button, content="학습 시작").click()
            await user.should_see("학습과 검증 완료 · 타슈 설정 재사용", retries=400)
            [new_folder] = set(folder.parent.glob("run-*")) - {folder}
            refit = read_model_run(new_folder, "로컬")
            assert refit.region == model.region == "daejeon"
            assert refit.algorithm == model.algorithm
            assert refit.training_features == ("month", "season")
            assert "season" in refit.columns and "month_of_year" in refit.columns
            assert read_model_run(folder, "로컬").training_features == ("season",)
            assert refit.tuning_validation_months == model.validation_months
            assert (
                refit.manifest["training_settings"]
                == model.manifest["training_settings"]
            )
            with user:
                region.set_value("seoul")
            await user.should_see("선택할 학습셋이 없습니다.", retries=100)
            await user.should_not_see(f"설정 원본 · {model.version}")

    asyncio.run(exercise())


@pytest.mark.parametrize("draft", [[], ["season"]])
def test_session_restores_only_selected_groups(monthly_page, tmp_path, draft):
    state = TabState(
        "local",
        {
            "configured": str(tmp_path / "drive"),
            "drive": str(tmp_path / "drive"),
            "region": "seoul",
            "location": str((tmp_path / "sets").resolve()),
            "profile": "features-month-season",
            "training_features": draft,
            "max_minutes": 60,
            "tab": "training",
        },
    )

    def page():
        monthly_page(state=state)

    async def exercise():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see(marker="training-features", retries=50)
            [groups] = user.find(marker="training-features").elements
            assert groups.value == draft

    asyncio.run(exercise())


def test_tuning_uses_explicit_base_and_horizon_change_resets(monthly_page, monkeypatch):
    calls = []

    async def start(self, *args, **kwargs):
        calls.append(kwargs["training_features"])

    monkeypatch.setattr(dashboard_ui.TuningWorkspace, "start", start)

    async def exercise():
        async with user_simulation(monthly_page) as user:
            await select_months(user)
            [mode] = user.find(marker="training-feature-mode").elements
            with user:
                mode.set_value("subset")
            [groups] = user.find(marker="training-features").elements
            with user:
                groups.set_value([])
            user.find(marker="mode-optuna").click()
            user.find(kind=ui.button, content="튜닝 시작").click()
            for _ in range(50):
                await asyncio.sleep(0.02)
                if calls:
                    break
            assert calls == [()]
            [horizon] = user.find(marker="training-horizon").elements
            with user:
                horizon.set_value(120)
            await user.should_see("선택할 학습셋이 없습니다")
            with user:
                horizon.set_value(60)
            await user.should_see(kind=ui.checkbox, content="2024-01")
            assert mode.value == "all"

    asyncio.run(exercise())
