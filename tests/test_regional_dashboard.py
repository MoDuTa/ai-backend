"""작은 타슈 정제 자료에서 지역 전환과 실제 학습·게시를 확인한다."""

import asyncio
import shutil
from functools import partial

import pytest
from nicegui import ui
from nicegui.testing import user_simulation
from test_daejeon_training import monthly as monthly  # noqa: PLC0414
from test_training_settings_ui import set_field

from ai_backend.training.model_catalog import read_model_run
from ai_backend.training.train_model_c import Progress
from ai_backend.ui.dashboard import dashboard
from ai_backend.ui.training_job import TrainingJob, TrainingStatus


async def select_daejeon(user):
    await user.open("/")
    await user.should_see("Drive 연결됨", retries=100)
    [region] = user.find(kind=ui.select, content="지역").elements
    with user:
        region.set_value("daejeon")
    await user.should_see("대전은 NASA", retries=100)
    return region


@pytest.mark.parametrize("tab", ["rl", "simulation"])
def test_regional_policy_tabs(tmp_path, monkeypatch, tab):
    from ai_backend.rebalancing.date_split import load_registered_split
    from ai_backend.rebalancing.date_split_sharing import publish_date_split
    from ai_backend.ui.tab_state import TabState

    monkeypatch.chdir(tmp_path)
    drive = tmp_path / "drive"
    (drive / "regions/daejeon").mkdir(parents=True)
    if tab == "rl":
        for area in ("seoul", "daejeon"):
            publish_date_split(drive, load_registered_split(area))
    state = TabState("test", {"configured": str(drive), "region": "daejeon", "tab": tab})
    page = partial(dashboard, drive, tmp_path / "datasets", tmp_path / "models", state=state)

    async def switch():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("대전은 NASA", retries=100)
            [region] = user.find(kind=ui.select, content="지역").elements
            [rl] = user.find(kind=ui.tab, content="강화학습").elements
            [simulation] = user.find(kind=ui.tab, content="시뮬레이션").elements
            assert rl.enabled and simulation.enabled
            if tab == "simulation":
                assert rl.tabs.value == "simulation"
                await user.should_see(marker="map-daejeon")
                await user.should_see("대전 타슈 시뮬레이션")
                await user.should_see("하루 불러오기")
                await user.should_see("타슈 실제 운행 이력")
                await user.should_not_see("정책 비교 실행")
                await user.should_see("마일리지 검증")
                await user.should_not_see(marker="map-seoul")
            else:
                assert rl.tabs.value == "rl"
                await user.should_see("대전 전역", retries=100)
                await user.should_see("모의 초기값")
                [policy] = [t for t in user.find(kind=ui.toggle).elements if "E" in t.options]
                assert set(policy.options) == {"E", "E0-A", "T"}
                assert policy.value == "E"
                with user:
                    policy.set_value("T")
                await user.should_see(marker="rl-date-2026-01-01", retries=100)
                [start] = user.find(kind=ui.select, marker="rl-first-month").elements
                [end] = user.find(kind=ui.select, marker="rl-last-month").elements
                assert start.value == end.value == "2026-01"
                with user:
                    start.set_value("2026-05")
                    end.set_value("2026-06")
                await user.should_see(marker="rl-date-2026-05-01", retries=100)
            with user:
                region.set_value("seoul")
            await user.should_not_see("대전은 NASA", retries=100)
            assert rl.enabled and simulation.enabled
            if tab == "rl":
                await user.should_see("서울 전역", retries=100)
                assert set(policy.options) == {"E", "F", "E0-A", "T"}
                assert policy.value == "E"
                await user.should_see(marker="rl-date-2025-01-01", retries=100)
                assert start.value == end.value == "2025-01"
            else:
                await user.should_see(marker="map-seoul")
                await user.should_see("서울 전체")
                await user.should_not_see("대전 전체 보기")
            message = "서울 전역" if tab == "rl" else "하루 불러오기"
            await user.should_see(message, retries=100)
            assert rl.tabs.value == tab
            await user.should_see("Drive 연결됨", retries=100)
            with user:
                region.set_value("daejeon")
            await user.should_see("대전은 NASA", retries=100)
            assert rl.enabled and simulation.enabled
            if tab == "simulation":
                assert rl.tabs.value == "simulation"
                await user.should_see("대전 전체 보기")
                await user.should_see("하루 불러오기")
                await user.should_see("타슈 실제 운행 이력")
                await user.should_not_see("정책 비교 실행")
                await user.should_see("마일리지 검증")
                await user.should_not_see("서울 전체")
            else:
                assert rl.tabs.value == "rl"
                await user.should_see("대전 전역", retries=100)
                await user.should_see("모의 초기값")
                assert set(policy.options) == {"E", "E0-A", "T"}
                assert policy.value == "T"
                await user.should_see(marker="rl-date-2026-05-01", retries=100)
                assert (start.value, end.value) == ("2026-05", "2026-06")
                user.find(kind=ui.tab, content="시뮬레이션").click()
                await user.should_see(marker="map-daejeon")
                await user.should_not_see(marker="map-seoul")
            user.find(kind=ui.tab, content="워크플로우").click()
            assert rl.tabs.value == "workflow"
            await user.should_see("대전 타슈 · 정제된 입력")

    asyncio.run(switch())


@pytest.mark.parametrize("disconnected", ["empty", "missing"])
def test_reopen_daejeon_replay_after_drive_disconnect(tmp_path, monkeypatch, disconnected):
    from ai_backend.ui import scenario_workspace, simulation_workspace

    monkeypatch.chdir(tmp_path)
    drive = tmp_path / "drive"
    (drive / "regions/daejeon").mkdir(parents=True)
    page = partial(dashboard, drive, tmp_path / "datasets", tmp_path / "models")
    reads = []

    def saved(region):
        return ({"local": "타슈 로컬 기록"} if region == "daejeon" else {}), 0

    def replay(key, region):
        reads.append((key, region))
        return {"region": region, "offers": [], "caption": "타슈 저장 기록 재생 완료"}

    async def initialized(_map):
        pass

    original = ui.run_javascript

    def javascript(code, **kwargs):
        if kwargs.get("timeout") == 60 and "modutaReplay" in code:
            return asyncio.sleep(0, result=True)
        return original(code, **kwargs)

    monkeypatch.setattr(scenario_workspace, "saved_options", saved)
    monkeypatch.setattr(simulation_workspace, "replay_validation", replay)
    monkeypatch.setattr(ui.leaflet, "initialized", initialized)
    monkeypatch.setattr(ui, "run_javascript", javascript)

    async def check():
        async with user_simulation(page) as user:
            region = await select_daejeon(user)
            user.find(kind=ui.tab, content="시뮬레이션").click()
            await user.should_see(marker="map-daejeon")
            user.find(kind=ui.tab, content="데이터 목록·생성").click()
            [path] = user.find(kind=ui.input, content="공유 Drive의 bike-ai 폴더").elements
            with user:
                path.set_value("" if disconnected == "empty" else str(tmp_path / "missing"))
            user.find(kind=ui.button, content="목록 새로고침").click()
            await user.should_see(
                "Drive 폴더를 입력하면" if disconnected == "empty" else "로컬 기록만 표시합니다.",
                retries=100,
            )
            assert region.value == "daejeon"
            assert set(region.options) == {"seoul", "daejeon"}
            with user:
                region.set_value("seoul")
            await user.should_not_see("대전은 NASA", retries=100)
            with user:
                region.set_value("daejeon")
            await user.should_see("대전은 NASA", retries=100)
            user.find(kind=ui.tab, content="시뮬레이션").click()
            await user.should_see(marker="map-daejeon")
            user.find(kind=ui.button, content="하루 불러오기").click()
            await user.should_see("데이터 목록·생성 탭에서 공유 Drive를 연결하세요.")
            [mode] = [
                t for t in user.find(kind=ui.toggle).elements if "마일리지 검증" in t.options
            ]
            with user:
                mode.set_value("마일리지 검증")
            user.find(kind=ui.button, content="저장 결과 재생").click()
            await user.should_see("타슈 저장 기록 재생 완료", retries=60)
            assert reads == [("local", "daejeon")]

    asyncio.run(check())


def test_offline_region_survives_page_reload_without_replacing_drive(tmp_path, monkeypatch):
    from ai_backend.ui.tab_state import TabState

    monkeypatch.chdir(tmp_path)
    drive = tmp_path / "drive"
    drive.mkdir()
    state = TabState("test", {"configured": str(drive), "drive": str(drive), "region": "seoul"})
    snapshots = []
    monkeypatch.setattr(TabState, "track", lambda self, callback: snapshots.append(callback))
    page = partial(dashboard, drive, tmp_path / "datasets", tmp_path / "models", state=state)

    async def check():
        async with user_simulation(page) as user:
            client = await user.open("/")
            await user.should_see("Drive 연결됨", retries=100)
            [region] = user.find(kind=ui.select, content="지역").elements
            [path] = user.find(kind=ui.input, content="공유 Drive의 bike-ai 폴더").elements
            with user:
                path.set_value(str(tmp_path / "missing"))
                region.set_value("daejeon")
            await user.should_see("로컬 기록만 표시합니다.", retries=100)
            saved = snapshots[-1]()
            assert saved["region"] == "daejeon" and saved["month"] is None
            assert saved["drive"] == str(drive)
            client.delete()
            state.values = saved
            await user.open("/")
            await user.should_see("로컬 기록만 표시합니다.", retries=100)
            [restored] = user.find(kind=ui.select, content="지역").elements
            assert restored.value == "daejeon"

    asyncio.run(check())


async def select_training_month(user):
    # 대전도 처음에는 120분을 표시하고 기존 60분 학습셋으로 전환할 수 있다.
    [choice] = user.find(marker="training-horizon").elements
    assert choice.value == 120
    with user:
        choice.set_value(60)
    await user.should_see(kind=ui.checkbox, content="2025-06", retries=100)
    user.find(kind=ui.checkbox, content="2025-06").click()


@pytest.mark.parametrize("stored", [None, {}, {"region": "seoul"}])
def test_restore_daejeon_training_after_reconnect(monthly, tmp_path, monkeypatch, stored):
    from ai_backend.ui.tab_state import TabState

    status = TrainingStatus(
        "대전 실행", Progress("fit", "타슈 모델 학습 중"), "fit", region="daejeon"
    )
    monkeypatch.setattr(TrainingJob, "status", property(lambda self: status))
    state = TabState("test", stored) if stored is not None else None
    page = partial(dashboard, monthly.drive, monthly.datasets, tmp_path / "models", state=state)

    async def reconnect():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("타슈 모델 학습 중", retries=100)
            [region] = user.find(kind=ui.select, content="지역").elements
            assert region.value == "daejeon"
            await user.should_see("대전은 NASA", retries=100)
            with user:
                region.set_value("seoul")
            await user.should_not_see("타슈 모델 학습 중")

    asyncio.run(reconnect())


def test_daejeon_training_tab(monthly, tmp_path):
    models = tmp_path / "models"
    page = partial(
        dashboard, monthly.drive, monthly.datasets, models, tmp_path / "jobs"
    )

    async def train():
        async with user_simulation(page) as user:
            region = await select_daejeon(user)
            user.find(kind=ui.tab, content="학습").click()
            await user.should_see("대전 타슈 · 학습")
            await user.should_see(marker="mode-optuna")
            await select_training_month(user)
            for label in ("검증 시작 월", "검증 종료 월"):
                [field] = user.find(kind=ui.select, content=label).elements
                assert field.options == ["2025-07"]
                with user:
                    field.set_value("2025-07")
            user.find(marker="mode-custom").click()
            await user.should_see("정답 정책 A · 기록만 사용")
            set_field(user, "rounds", 2)
            start = user.find(kind=ui.button, content="학습 시작")
            assert next(iter(start.elements)).enabled
            start.click()
            # Real per-target workers can outlast 35 seconds on Windows.
            await user.should_see("공유 Drive 게시 완료", retries=800)
            [folder] = (models / "regions/daejeon").glob("run-*")
            assert read_model_run(folder, "로컬").region == "daejeon"
            assert (
                monthly.drive / "regions/daejeon/models/lightgbm" / folder.name
            ).is_dir()
            assert not (monthly.drive / "models").exists()
            with user:
                region.set_value("seoul")
            await user.should_see(marker="mode-optuna")
            await user.should_not_see("공유 Drive 게시 완료")
            [button] = user.find(kind=ui.button, content="학습 시작").elements
            assert not button.enabled

    asyncio.run(train())


def test_daejeon_workflow_tab(monthly, tmp_path, monkeypatch):
    from ai_backend.flows.monthly_selection import MonthOptions
    from ai_backend.flows.training_pipeline import WorkflowOutcome
    from ai_backend.ui import workflow_workspace

    calls = []

    def execute(record):
        calls.append(record)
        return WorkflowOutcome(record.id)

    monkeypatch.setattr(workflow_workspace, "execute_workflow_result", execute)
    # 이 화면 테스트의 60분 A 자료 대신 120분 C 입력이 준비된 상태를 재현한다.
    def inspect(period, month):
        assert period.region == "daejeon" and period.policy == "C"
        assert period.horizon.max_minutes == 120
        return MonthOptions(frozenset(), frozenset(), True)

    monkeypatch.setattr("ai_backend.ui.monthly_selection.inspect_month", inspect)
    jobs = tmp_path / "jobs"
    page = partial(
        dashboard, monthly.drive, monthly.datasets, tmp_path / "models", jobs
    )

    async def submit():
        async with user_simulation(page) as user:
            region = await select_daejeon(user)
            user.find(kind=ui.tab, content="워크플로우").click()
            await user.should_see("대전 타슈 · 정제된 입력")
            await user.should_see("60~120분은 6칸")
            await user.should_see(marker="workflow-tune")
            [policy] = user.find(marker="workflow-target-policy").elements
            with user:
                policy.set_value("C")
            await user.should_not_see("누락된 10분 집계")
            for label, month in (
                ("학습 시작 월", "2025-06"),
                ("학습 종료 월", "2025-06"),
                ("검증 시작 월", "2025-07"),
                ("검증 종료 월", "2025-07"),
            ):
                user.find(kind=ui.input, content=label).type(month)
            user.find(marker="workflow-check").click()
            await user.should_see("학습 1개월 · 검증 1개월", retries=100)
            [algorithm] = user.find(marker="workflow-algorithm").elements
            with user:
                algorithm.set_value("random_forest")
            user.find(marker="workflow-tune").click()
            await user.should_see(marker="workflow-trials")
            user.find(kind=ui.button, content="워크플로우 실행").click()
            await user.should_see("Random Forest ·", retries=50)
            for _ in range(50):
                if calls:
                    break
                await asyncio.sleep(0.05)
            [job] = calls
            assert job.root == jobs / "regions/daejeon"
            request = job.read()["request"]
            assert request["target_policy"] == "C"
            assert request["station_identity"] is True
            assert request["max_minutes"] == 120
            await user.should_see("정답 정책 C · 추정 구간 학습 가중치 0.5")
            assert request["region"] == "daejeon" and not request["prepare_missing"]
            assert request["algorithm"] == "random_forest"
            assert request["tuning_trials"] == 5 and request["tuning_space"]
            with user:
                region.set_value("seoul")
            await user.should_see(marker="workflow-tune")
            await user.should_not_see("Random Forest ·")
            await user.should_see("저장된 실행이 없습니다.")

    asyncio.run(submit())


def test_daejeon_tuning_refit_and_region_switch(monthly, tmp_path):
    from prefect.testing.utilities import prefect_test_harness

    from ai_backend.training.study_sharing import list_shared_studies
    from ai_backend.ui.tuning_studies import list_local_studies

    models, studies = tmp_path / "models", tmp_path / "studies"
    page = partial(
        dashboard, monthly.drive, monthly.datasets, models, tmp_path / "jobs", studies
    )

    async def tune():
        async with user_simulation(page) as user:
            region = await select_daejeon(user)
            user.find(kind=ui.tab, content="학습").click()
            await select_training_month(user)
            for label in ("검증 시작 월", "검증 종료 월"):
                [field] = user.find(kind=ui.select, content=label).elements
                with user:
                    field.set_value("2025-07")
            user.find(marker="mode-optuna").click()
            for key, value in (
                ("tuning-trials", "2"),
                ("tuning-rounds-low", "1"),
                ("tuning-rounds-high", "3"),
            ):
                [field] = user.find(marker=key).elements
                with user:
                    field.set_value(value)
            start_tuning = user.find(kind=ui.button, content="튜닝 시작")
            [tuning_button] = start_tuning.elements
            start_tuning.click()
            await user.should_see("탐색 완료", retries=800)
            await user.should_see(marker="tuning-progress")
            await user.should_see("회차·Trial별 소요 시간")
            # 탐색 결과가 표시된 뒤에도 대시보드에서 시작한 작업이 끝날 때까지 기다린다.
            async with asyncio.timeout(15):
                while tuning_button.props.get("loading"):
                    await asyncio.sleep(0.1)
                [apply] = user.find(marker="apply-trial").elements
                while not apply.enabled:
                    await asyncio.sleep(0.1)
            user.find(marker="apply-trial").click()
            await user.should_see(marker="restore-study-data")
            user.find(kind=ui.button, content="학습 시작").click()
            await user.should_see("공유 Drive 게시 완료", retries=500)
            [folder] = (models / "regions/daejeon").glob("run-*")
            run = read_model_run(folder, "로컬")
            origin = run.manifest["tuning_origin"]
            assert origin["region"] == "daejeon" and run.tuning_validation_months == (
                "2025-07",
            )
            assert list_local_studies(studies, region="daejeon") == [origin["study_id"]]
            assert not list_local_studies(studies)
            assert list_shared_studies(monthly.drive, region="daejeon")
            assert not list_shared_studies(monthly.drive)
            user.find(kind=ui.tab, content="성능 검증").click()
            await user.should_see(marker=f"select-{run.identity}", retries=150)
            user.find(marker=f"select-{run.identity}").click()
            await user.should_see(marker="open-origin-study")
            user.find(marker="open-origin-study").click()
            await user.should_see("공유 Study ·", retries=100)
            with user:
                region.set_value("seoul")
            # 양쪽에 같은 모드 버튼이 있으므로 서울의 데이터 목록으로 바뀐 뒤 누른다.
            await user.should_see("선택할 학습셋이 없습니다.", retries=100)
            user.find(marker="mode-optuna").click()
            await user.should_see("저장된 로컬 Study가 없습니다.", retries=100)
            await user.should_not_see("탐색 완료")

    with prefect_test_harness():
        asyncio.run(tune())


@pytest.mark.parametrize(("stored", "running"), [("daejeon", "seoul"), ("seoul", "daejeon")])
def test_running_region_preserves_other_draft_until_manual_switch(
    monthly, tmp_path, monkeypatch, stored, running
):
    from ai_backend.ui.tab_state import TabState
    from ai_backend.ui.training_settings_state import TrainingSettingsState

    status = TrainingStatus("실행", Progress("fit", "지역 모델 학습 중"), "fit", region=running)
    monkeypatch.setattr(TrainingJob, "status", property(lambda self: status))
    snapshots = []
    monkeypatch.setattr(TabState, "track", lambda self, callback: snapshots.append(callback))
    settings = TrainingSettingsState()
    settings.set_algorithm("random_forest")
    settings.set_mode("custom")
    draft = {
        **settings.tab_snapshot(), "configured": str(monthly.drive), "region": stored,
        "title": "저장한 제목", "description": "기존 설명", "tab": "training",
        "max_minutes": 60, "checked": ["2025-06"],
    }

    async def reopen(saved, *, switch=False):
        page = partial(dashboard, monthly.drive, monthly.datasets, tmp_path / "models",
                       state=TabState("test", saved))
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("Drive 연결됨", retries=100)
            [region] = user.find(kind=ui.select, content="지역").elements
            [title] = user.find(marker="run-title").elements
            if status is None:
                assert region.value == stored and title.value == draft["title"]
                restored = snapshots[-1]()
                assert restored["description"] == draft["description"]
                assert restored["custom"] == draft["custom"]
                assert "running_view" not in restored
                return
            await user.should_see("지역 모델 학습 중", retries=100)
            assert region.value == running
            assert title.value == ("임시 제목" if "running_view" in saved else "")
            with user:
                title.set_value("임시 제목")
            snapshot = snapshots[-1]()
            assert all(snapshot[key] == value for key, value in draft.items())
            assert snapshot["running_view"]["region"] == running
            assert snapshot["running_view"]["title"] == "임시 제목"
            if switch:
                with user:
                    region.set_value(stored)
                await user.should_not_see("지역 모델 학습 중", retries=100)
                await user.should_see("Drive 연결됨", retries=100)
                updated = snapshots[-1]()
                assert updated["region"] == stored and "running_view" not in updated
                assert updated["algorithm"] == "lightgbm" and not updated["title"]
            return snapshot

    saved = asyncio.run(reopen(draft))
    asyncio.run(reopen(saved, switch=True))
    status = None
    asyncio.run(reopen(saved))


def test_restore_daejeon_draft_and_share_regional_evaluation(monthly, tmp_path, monkeypatch):
    from ai_backend.ui import dashboard as module
    from ai_backend.ui.tab_state import TabState
    from ai_backend.ui.training_settings_state import TrainingSettingsState

    job = TrainingJob()
    assert job.evaluations["seoul"] is job.evaluation
    assert job.evaluations["daejeon"] is not job.evaluation
    settings = TrainingSettingsState()
    settings.set_algorithm("random_forest")
    settings.set_mode("custom")
    draft = settings.tab_snapshot()
    # 서울 선택기를 먼저 생성하고 대전에서는 첫 번째가 아닌 조합을 복원한다.
    seoul = monthly.datasets / "features-base" / "2024-01"
    seoul.mkdir(parents=True)
    for name in ("features.parquet", "targets.parquet"):
        (seoul / name).touch()
    shutil.copytree(monthly.output / monthly.profile, monthly.output / "features-weekend")
    state = TabState("test", {
        "location": str(monthly.output.resolve()), "profile": "features-weekend",
        "checked": ["2025-06"], "start": "2025-07", "end": "2025-07",
        **draft, "configured": str(monthly.drive), "region": "daejeon",
        "title": "타슈 실험", "description": "기록 기반", "tab": "training",
    })
    snapshots = []
    monkeypatch.setattr(TabState, "track", lambda self, callback: snapshots.append(callback))
    workspace = module.validation_workspace
    slots = []

    def observe(*args, **kwargs):
        slots.append((kwargs["region"], kwargs["evaluation"]))
        return workspace(*args, **kwargs)

    monkeypatch.setattr(module, "validation_workspace", observe)
    page = partial(dashboard, monthly.drive, monthly.datasets, tmp_path / "models",
                   training_job=job, state=state)

    async def reopen():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("대전은 NASA", retries=100)
            saved = snapshots[-1]()
            assert saved["title"] == "타슈 실험" and saved["description"] == "기록 기반"
            assert saved["algorithm"] == "random_forest" and saved["custom"] == draft["custom"]
            assert saved["profile"] == "features-weekend"
            assert saved["checked"] == ["2025-06"]
            assert saved["start"] == saved["end"] == "2025-07"
            assert dict(slots) == job.evaluations
            [region] = user.find(kind=ui.select, content="지역").elements
            with user:
                region.set_value("seoul")
            await user.should_not_see("대전은 NASA", retries=100)
            saved = snapshots[-1]()
            assert saved["algorithm"] == "lightgbm"
            assert not saved["title"] and not saved["description"]
            with user:
                region.set_value("daejeon")
            await user.should_see("대전은 NASA", retries=100)
            switched = snapshots[-1]()
            assert switched["profile"] == monthly.profile
            assert not switched["checked"] and not switched["start"] and not switched["end"]

    asyncio.run(reopen())
