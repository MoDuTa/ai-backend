import asyncio
from functools import partial

import pytest
from nicegui import ui
from nicegui.testing.user_simulation import user_simulation
from test_daejeon_training import monthly as monthly  # noqa: PLC0414
from test_monthly_feature_selection import write_fixture, write_rentals
from test_regional_dashboard import select_daejeon
from test_unified import with_weather

from ai_backend.flows.monthly_pipeline import MonthlyPipeline
from ai_backend.ui.dashboard import dashboard


@pytest.mark.parametrize("city", ["daejeon", "seoul"])
def test_dashboard_common(city, monthly, tmp_path):
    if city == "daejeon":
        plan = with_weather(monthly)
        train, valid = "2025-06", "2025-07"
    else:
        plan = MonthlyPipeline(
            monthly.drive, monthly.datasets, (), city, unified_revision=1
        )
        train, valid = "2024-05", "2024-06"
        write_fixture(plan.drive)
        write_rentals(plan.drive, valid)
    for m in (train, valid):
        plan.generate(m)
    page = partial(
        dashboard, plan.drive, plan.datasets, tmp_path / "models", tmp_path / "jobs"
    )

    async def exercise():
        async with user_simulation(page) as user:
            if city == "daejeon":
                await select_daejeon(user)
            else:
                await user.open("/")
                await user.should_see("Drive 연결됨", retries=100)

            def set_field(marker, value):
                [control] = user.find(marker=marker).elements
                with user:
                    control.set_value(value)

            user.find(kind=ui.tab, content="학습").click()
            set_field("training-horizon", 60)
            await user.should_see(kind=ui.checkbox, content=train, retries=100)
            [choice] = user.find(kind=ui.select, content="피처 조합").elements
            with user:
                choice.set_value(plan.profile)
            await user.should_see("학습·검증 기간을 선택하면", retries=80)
            user.find(kind=ui.checkbox, content=train).click()
            for label in ("검증 시작 월", "검증 종료 월"):
                [field] = user.find(kind=ui.select, content=label).elements
                with user:
                    field.set_value(valid)
            await user.should_see("피처 보유율 · 피처 행 기준", retries=50)
            await user.should_see("기간 경계 제외 전", retries=50)
            if city == "seoul":
                [target] = user.find(marker="training-estimated").elements
                assert not target.value and not target.enabled
            else:
                [target] = user.find(marker="training-target-policy").elements
                assert target.value == "A" and set(target.options) == {"A"}
            set_field("training-feature-mode", "subset")
            [groups] = user.find(marker="training-features").elements
            weather_key = "weather_temperature" if city == "seoul" else "weather"
            assert weather_key in groups.options and weather_key not in groups.value
            assert "month" in groups.value and "dc" not in groups.options
            set_field("training-features", [weather_key])
            if city == "seoul":
                assert {"weather_temperature", "weather_humidity", "weather_wind"} <= set(groups.options)
                assert not {"weather", "precipitation", "weather_precipitation", "nx", "ny"} & set(groups.options)
                await user.should_see("기상 격자 번호(nx, ny)를 입력에 자동으로 포함합니다.")
            user.find(kind=ui.tab, content="워크플로우").click()
            await user.should_see(marker="workflow-check")
            set_field("workflow-horizon", 60)
            set_field("workflow-unified", True)
            for kind, value in (("train", train), ("validation", valid)):
                for part in ("start", "end"):
                    set_field(f"workflow-{kind}-{part}", value)
            user.find(marker="workflow-check").click()
            await user.should_see("공통 학습셋 판본 1 · 학습", retries=130)
            set_field("workflow-feature-mode", "subset")
            [pool] = user.find(marker="workflow-training-features").elements
            assert "weather" in pool.options and "weather" not in pool.value
            set_field("workflow-training-features", ["weather"])
            set_field("workflow-tune", True)
            assert pool.value == ["weather"]
            set_field("workflow-feature-mode", "all")
            assert "weather" not in pool.options and "month" in pool.options
            set_field("workflow-tune", False)
            set_field("workflow-feature-mode", "rolling")
            set_field("workflow-folds", 2)
            user.find(marker="workflow-preview").click()
            await user.should_see("2회차 검증", retries=80)

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "city,failure",
    [("seoul", None), ("daejeon", None), ("seoul", "manifest"), ("seoul", "policy")],
)
def test_range_build_and_publish(tmp_path, city, request, monkeypatch, failure):
    import json

    from ai_backend.features.daejeon_monthly import source_path
    from ai_backend.features.dataset_catalog import shared_training_dir
    from ai_backend.features.regions import regional_output
    from ai_backend.ui import data_workspace
    from ai_backend.ui.data_workspace import dataset_workspace

    drive = tmp_path / "drive"
    if city == "daejeon":
        drive = request.getfixturevalue("monthly").drive
        first, last = "2025-06", "2025-07"
        receipt = source_path(drive, "targets", first).with_name("manifest.json")
        info = json.loads(receipt.read_bytes())
        receipt.write_text(json.dumps({**info, "local_only": True}), encoding="utf8")
    else:
        first, last = "2024-05", "2024-06"
        write_fixture(drive)
        write_rentals(drive, last)
    output = tmp_path / "sets"
    finished = []
    if failure == "manifest":
        generate = MonthlyPipeline.generate

        def damage(plan, month, **kwargs):
            result = generate(plan, month, **kwargs)
            if month == last:
                (plan.folder(month) / "manifest.json").write_bytes(b"{")
            return result

        monkeypatch.setattr(MonthlyPipeline, "generate", damage)
    elif failure == "policy":
        check = data_workspace.dataset_local_only

        def inaccessible(folder, info):
            if folder.name == last:
                raise OSError("Parquet 읽기 실패")
            return check(folder, info)

        monkeypatch.setattr(data_workspace, "dataset_local_only", inaccessible)

    def page():
        region = ui.select({"seoul": "서울", "daejeon": "대전"}, value=city)
        dataset_workspace(drive, output, region, finished.append, lambda *_: None)

    async def exercise():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("Drive 연결됨", retries=100)

            def set_field(marker, value):
                [field] = user.find(marker=f"dataset-{marker}").elements
                with user:
                    field.set_value(value)

            set_field("mode", "range")
            await user.should_see(marker="dataset-check")
            set_field("unified", True)
            for key in ("start", "end"):
                set_field(f"train-{key}", first)
                set_field(f"validation-{key}", last)
            user.find(marker="dataset-check").click()
            await user.should_see("월별 입력 준비 상태", retries=150)
            user.find(kind=ui.button, content="선택 기간 데이터셋 생성").click()
            await user.should_see(
                "공유 전 검사 실패" if failure else "기간 생성 완료", retries=300
            )
            for _ in range(200):
                if finished:
                    break
                await asyncio.sleep(0.1)
            [profile] = finished
            assert profile.startswith("features-unified2-")
            shared = shared_training_dir(drive, city) / profile
            for month in (first, last):
                assert (
                    regional_output(output, city) / profile / month / "quality.json"
                ).is_file()
            if failure:
                assert (shared / first / "quality.json").is_file()
                assert not (shared / last).exists()
                await user.should_not_see("기간 생성 완료")
                return
            assert (shared / last / "quality.json").is_file()
            if city == "daejeon":
                assert not (shared / first).exists()
                assert user.notify.contains(f"{first} 로컬 전용 · Drive 공유 제외")
            else:
                assert (shared / first / "quality.json").is_file()

    asyncio.run(exercise())


@pytest.mark.parametrize("city", ["seoul", "daejeon"])
def test_available_policy_switch(city, monthly, tmp_path):
    from dataclasses import replace

    from test_target_bundle import seoul_plan
    from test_unified import identity_inputs

    from ai_backend.preprocessing.rental_status import build_rental_status

    if city == "seoul":
        plan = seoul_plan(tmp_path)
        train, valid = "2024-01", "2024-02"
        for month in (train, valid):
            build_rental_status(plan.drive, month)
        initial, selected = "T01", "T02"
    else:
        identity_inputs(monthly)
        plan = replace(monthly, station_identity=True, unified_revision=1)
        train, valid = "2025-06", "2025-07"
        initial, selected = "A", "C"
    for month in (train, valid):
        plan.generate(month)
    page = partial(
        dashboard, plan.drive, plan.datasets, tmp_path / "models", tmp_path / "jobs"
    )

    async def exercise():
        async with user_simulation(page) as user:
            if city == "daejeon":
                await select_daejeon(user)
            else:
                await user.open("/")
                await user.should_see("Drive 연결됨", retries=100)

            def set_field(marker, value):
                [field] = user.find(marker=marker).elements
                with user:
                    field.set_value(value)

            user.find(kind=ui.tab, content="학습").click()
            set_field("training-horizon", 60)
            await user.should_see(kind=ui.checkbox, content=train, retries=100)
            [field] = user.find(kind=ui.select, content="피처 조합").elements
            with user:
                field.set_value(plan.profile)
            await user.should_see(marker="training-target-samples", retries=80)
            user.find(kind=ui.checkbox, content=train).click()
            for label in ("검증 시작 월", "검증 종료 월"):
                [control] = user.find(kind=ui.select, content=label).elements
                with user:
                    control.set_value(valid)
            await user.should_see(f"{initial} · 기간 경계 제외 전", retries=60)
            if city == "daejeon":
                set_field("training-target-policy", selected)
            else:
                set_field("training-estimated", True)
                await user.should_see(marker="training-seoul-weight")
                set_field("training-seoul-weight", 0.4)
                await user.should_see("추정 0건 학습 가중치 0.4")
                set_field("training-estimated", False)
                await user.should_not_see(marker="training-seoul-weight")
                set_field("training-estimated", True)
            await user.should_see(f"{selected} · 기간 경계 제외 전", retries=60)
            user.find(kind=ui.tab, content="워크플로우").click()
            await user.should_see(marker="workflow-check")
            set_field("workflow-horizon", 60)
            set_field("workflow-unified", True)
            for kind, value in (("train", train), ("validation", valid)):
                for part in ("start", "end"):
                    set_field(f"workflow-{kind}-{part}", value)
            user.find(marker="workflow-check").click()
            await user.should_see(f"{initial} · 기간 경계 제외 전", retries=120)
            if city == "daejeon":
                set_field("workflow-target-policy", selected)
            else:
                user.find(
                    kind=ui.checkbox, content="학습·검증 정답에 추정 0건 포함"
                ).click()
                await user.should_see(marker="workflow-seoul-weight")
                set_field("workflow-seoul-weight", 0.7)
                await user.should_see("추정 0건 학습 가중치 0.7")
            await user.should_see(f"{selected} · 기간 경계 제외 전", retries=120)

    asyncio.run(exercise())


def test_restore_policy_requires_saved_profile(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from test_target_bundle import seoul_plan

    import ai_backend.ui.dashboard as dashboard_ui
    from ai_backend.preprocessing.rental_status import build_rental_status
    from ai_backend.training.build_targets import ESTIMATED_TARGET_BASIS

    plan = seoul_plan(tmp_path)
    for month in ("2024-01", "2024-02"):
        build_rental_status(plan.drive, month)
    plan.generate("2024-01")
    plan.publish("2024-01", plan.verify("2024-01"))
    callbacks, loaded = {}, []
    original = dashboard_ui.validation_workspace

    def capture(*args, **kwargs):
        callbacks[kwargs["region"]] = kwargs["load_settings"]
        return original(*args, **kwargs)

    monkeypatch.setattr(dashboard_ui, "validation_workspace", capture)
    monkeypatch.setattr(
        dashboard_ui.TrainingSettingsState,
        "load_model",
        lambda self, item: loaded.append(item.manifest["profile"]),
    )
    page = partial(
        dashboard, plan.drive, plan.datasets, tmp_path / "models", tmp_path / "jobs"
    )

    async def exercise():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("Drive 연결됨", retries=100)
            info = {
                "region": "seoul",
                "profile": plan.profile + "9",
                "target_basis": ESTIMATED_TARGET_BASIS,
                "estimated_weight": 0.3,
                "selected_policy": "T02",
                "target_policy_version": "v2",
                "max_minutes": 60,
            }
            with user:
                callbacks["seoul"](SimpleNamespace(region="seoul", manifest=info))
            assert not loaded
            assert user.notify.contains(
                "저장된 정답 정책의 공통 학습셋을 찾을 수 없습니다. 학습셋을 새로고침하세요."
            )
            with user:
                callbacks["seoul"](
                    SimpleNamespace(
                        region="seoul", manifest=dict(info, profile=plan.profile)
                    )
                )
            assert loaded == [plan.profile]
            await user.should_see("추정 0건 학습 가중치 0.3")
            await user.should_see(marker="training-estimated")
            [picker] = user.find(marker="training-estimated").elements
            assert picker.value

    asyncio.run(exercise())


def test_single_target_restores_default_after_weighted_model_and_trial(
    tmp_path, monkeypatch
):
    import json
    from types import SimpleNamespace

    from test_model_c_training import make_training_fixture

    import ai_backend.ui.dashboard as dashboard_ui
    from ai_backend.training.build_targets import ESTIMATED_TARGET_BASIS
    from ai_backend.ui.tab_state import TabState

    datasets, _ = make_training_fixture(tmp_path)
    profile = "features-base-estimated_zero_v2"
    root = (datasets / "features-base").rename(datasets / profile)
    for manifest in root.glob("*/manifest.json"):
        manifest.write_text(json.dumps({"target_basis": ESTIMATED_TARGET_BASIS}))
    drive = tmp_path / "drive"
    drive.mkdir()
    callbacks = {}
    validation = dashboard_ui.validation_workspace
    tuning = dashboard_ui.TuningWorkspace

    def capture_model(*args, **kwargs):
        if kwargs["region"] == "seoul":
            callbacks["model"] = kwargs["load_settings"]
        return validation(*args, **kwargs)

    def capture_trial(folder, apply, **kwargs):
        if kwargs["region"] == "seoul":
            callbacks["trial"] = apply
        return tuning(folder, apply, **kwargs)

    monkeypatch.setattr(dashboard_ui, "validation_workspace", capture_model)
    monkeypatch.setattr(dashboard_ui, "TuningWorkspace", capture_trial)
    monkeypatch.setattr(
        dashboard_ui.TrainingSettingsState, "load_model", lambda *_: None
    )
    monkeypatch.setattr(
        dashboard_ui.TrainingSettingsState, "load_trial", lambda *a, **kw: None
    )
    state = TabState(
        "weight",
        {
            "configured": str(drive),
            "drive": str(drive),
            "region": "seoul",
            "profile": profile,
            "max_minutes": 60,
            "location": str(datasets.resolve()),
            "checked": ["2024-01"],
            "start": "2024-02",
            "end": "2024-02",
            "tab": "training",
            "seoul_weight": 0.4,
        },
    )
    page = partial(
        dashboard, drive, datasets, tmp_path / "models", tmp_path / "jobs", state=state
    )

    async def exercise():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("Drive 연결됨", retries=100)
            await user.should_see("추정 0건 학습 가중치 0.4", retries=100)
            for source, factor in (
                ("model", None),
                ("model", 0.3),
                ("trial", None),
                ("trial", 0.7),
                ("model", None),
            ):
                info = {
                    "region": "seoul",
                    "profile": profile,
                    "target_basis": ESTIMATED_TARGET_BASIS,
                    "algorithm": "lightgbm",
                    "selection_metric": "mae",
                    "max_minutes": 60,
                }
                if factor is not None:
                    info["estimated_weight"] = factor
                with user:
                    if source == "model":
                        callbacks[source](
                            SimpleNamespace(region="seoul", manifest=info)
                        )
                    else:
                        callbacks[source](info, {"number": 0, "training_settings": {}})
                await user.should_see(f"추정 0건 학습 가중치 {factor or 1.0:.1f}")
                [slider] = user.find(marker="training-seoul-weight").elements
                assert slider.value == (factor or 1.0)

    asyncio.run(exercise())


def test_offline_policy_draft_and_region_switch(monthly, tmp_path, monkeypatch):
    from dataclasses import replace

    from test_target_bundle import seoul_plan
    from test_unified import identity_inputs

    from ai_backend.ui.tab_state import TabState

    monkeypatch.chdir(tmp_path)
    identity_inputs(monthly)
    plan = replace(monthly, station_identity=True, unified_revision=1)
    for month in ("2025-06", "2025-07"):
        plan.generate(month)
    seoul = seoul_plan(tmp_path)
    seoul.generate("2024-01")
    offline = tmp_path / "unavailable"
    state = TabState(
        "test",
        {
            "configured": str(offline),
            "drive": str(offline),
            "region": "daejeon",
            "max_minutes": 60,
            "location": str(plan.output.resolve()),
            "profile": plan.profile,
            "checked": ["2025-06"],
            "start": "2025-07",
            "end": "2025-07",
            "target_choice": "C",
            "tab": "training",
        },
    )
    snapshots = []
    monkeypatch.setattr(
        TabState, "track", lambda self, callback: snapshots.append(callback)
    )
    page = partial(
        dashboard,
        offline,
        plan.datasets,
        tmp_path / "models",
        tmp_path / "jobs",
        state=state,
    )

    async def exercise():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("C · 기간 경계 제외 전", retries=100)
            [region] = user.find(kind=ui.select, content="지역").elements
            assert region.value == "daejeon"
            for tab in ("강화학습", "시뮬레이션", "학습"):
                user.find(kind=ui.tab, content=tab).click()
                await asyncio.sleep(0)
            await user.should_see("C · 기간 경계 제외 전")
            assert snapshots[-1]()["target_choice"] == "C"
            with user:
                region.set_value("seoul")
            await user.should_see(marker="training-estimated", retries=100)
            [picker] = user.find(marker="training-estimated").elements
            assert not picker.value
            assert snapshots[-1]()["target_choice"] == "T01"
            await user.should_not_see(marker="training-target-policy")

    asyncio.run(exercise())


def test_refit_pins_drive_versions_after_automatic_switch(tmp_path, monkeypatch):
    import json

    from test_rental_status import END, STEP, event, save
    from test_target_bundle import seoul_plan

    from ai_backend.features.registry import RENTAL_COUNTS
    from ai_backend.training.feature_coverage import period_report
    from ai_backend.ui import dashboard as dashboard_ui
    from ai_backend.ui.tab_state import TabState

    train, valid = "2024-01", "2024-02"
    local, source = seoul_plan(tmp_path / "local"), seoul_plan(tmp_path / "source")
    save(
        local.drive / RENTAL_COUNTS / f"{valid}.parquet",
        [event(END + i * STEP, "202", count=3) for i in range(18)],
    )
    for month in (train, valid):
        local.generate(month)
        source.generate(month)
        shared = source.publish(month, source.verify(month)).parent
    expected = period_report(shared, (train,), (valid,), "T01").datasets
    before = period_report(local.output / local.profile, (train,), (valid,), "T01")
    assert before.datasets != expected
    manifest = json.loads((shared / train / "manifest.json").read_bytes())
    study = {
        "study_id": "different-copies",
        "region": "seoul",
        "profile": source.profile,
        "target_basis": manifest["target_basis"],
        "selected_policy": "T01",
        "target_policy_version": "v1",
        "training_months": [train],
        "validation_months": [valid],
        "selection_metric": "mae",
        "training_features": ["month"],
        "max_minutes": 60,
        "datasets": [
            {"name": f"{source.profile}/{m}", "context": context, "sha256": expected[m]}
            for m, context in ((train, "training"), (valid, "validation"))
        ],
    }
    settings = dashboard_ui.TrainingSettingsState()
    trial = {"number": 1, "training_settings": settings.resolved()}
    settings.load_trial(
        settings.algorithm, trial["training_settings"], source=(study, trial)
    )
    monkeypatch.setattr(
        dashboard_ui.TrainingSettingsState, "from_tab", lambda _: settings
    )
    monkeypatch.setattr(dashboard_ui, "trial_origin", lambda *_: {"trial_number": 1})
    submitted = []

    def capture(root, models, selection, **options):
        submitted.append(
            (root, options["expected_datasets"], options["training_features"])
        )

    monkeypatch.setattr(dashboard_ui, "train_model_c", capture)
    job = dashboard_ui.TrainingJob()
    monkeypatch.setattr(job, "start", lambda label, run, **kwargs: run(None))
    state = TabState(
        "refit",
        {
            "configured": str(source.drive),
            "drive": str(source.drive),
            "region": "seoul",
            "tab": "training",
            "max_minutes": 60,
            "location": str(local.output),
            "profile": local.profile,
            "checked": [train],
            "year": "2024",
            "start": valid,
            "end": valid,
            "target_choice": "T01",
            "metric": "mae",
        },
    )
    page = partial(
        dashboard,
        source.drive,
        local.datasets,
        tmp_path / "models",
        tmp_path / "jobs",
        tmp_path / "studies",
        state=state,
        training_job=job,
    )

    async def exercise():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("Drive 연결됨", retries=100)
            await user.should_see("재학습 시 데이터 버전 확인", retries=100)
            [location] = user.find(kind=ui.select, content="학습셋 위치").elements
            assert location.value == str(local.output)
            user.find(kind=ui.button, content="학습 시작").click()
            for _ in range(100):
                if submitted:
                    break
                await asyncio.sleep(0.05)
            assert submitted == [(shared.parent, expected, ("month",))]

    asyncio.run(exercise())


def test_restore_automatic_features_and_missing_profile(tmp_path, monkeypatch):
    from test_target_bundle import seoul_plan

    from ai_backend.ui.tab_state import TabState

    plan = seoul_plan(tmp_path)
    for month in ("2024-01", "2024-02"):
        plan.generate(month)
    snapshots = []
    monkeypatch.setattr(
        TabState, "track", lambda self, callback: snapshots.append(callback)
    )
    saved = {
        "configured": str(plan.drive),
        "drive": str(plan.drive),
        "region": "seoul",
        "location": str(plan.output),
        "profile": plan.profile,
        "max_minutes": 60,
        "tab": "training",
        "checked": ["2024-01"],
        "start": "2024-02",
        "end": "2024-02",
        "target_choice": "T01",
    }
    page = partial(
        dashboard, plan.drive, plan.datasets, tmp_path / "models", tmp_path / "jobs"
    )

    async def exercise():
        state = TabState("initial", saved)
        async with user_simulation(partial(page, state=state)) as user:
            await user.open("/")
            await user.should_see("Drive 연결됨", retries=100)
            await user.should_see("피처 보유율 · 피처 행 기준", retries=100)
            draft = snapshots[-1]()
            assert draft["training_features"] is None
        async with user_simulation(
            partial(page, state=TabState("again", draft))
        ) as user:
            await user.open("/")
            await user.should_see("Drive 연결됨", retries=100)
            await user.should_see("피처 보유율 · 피처 행 기준", retries=100)
            [mode] = user.find(marker="training-feature-mode").elements
            assert mode.value == "all"
            with user:
                mode.set_value("subset")
            [groups] = user.find(marker="training-features").elements
            with user:
                groups.set_value(["month"])
            assert snapshots[-1]()["training_features"] == ("month",)
        missing = TabState("missing", {**draft, "profile": plan.profile + "9"})
        async with user_simulation(partial(page, state=missing)) as user:
            await user.open("/")
            await user.should_see("Drive 연결됨", retries=100)
            await user.should_see("학습할 피처 조합을 선택하세요.", retries=100)
            assert user.notify.contains(
                "저장된 공통 학습셋이 사라졌습니다. 학습셋과 기간을 다시 선택하세요."
            )
            [profiles] = user.find(kind=ui.select, content="피처 조합").elements
            assert profiles.value is None
            assert not snapshots[-1]()["checked"]
            with user:
                profiles.set_value(plan.profile)
            await user.should_see(kind=ui.checkbox, content="2024-01")
            assert not snapshots[-1]()["checked"]

    asyncio.run(exercise())
