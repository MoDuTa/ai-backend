"""서울 E/F 관리의 입력 제한, 실행 슬롯, 진행률과 체크포인트 재개를 검사한다."""

import asyncio
from copy import deepcopy
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from threading import Event

import pytest
from nicegui import ui
from nicegui.testing import user_simulation

from ai_backend.rebalancing.fieldops.routing_settings import (
    ROUTING_PRESETS,
    DispatchSettings,
    RoutingSettings,
)
from ai_backend.ui import rl_training, rl_workspace
from ai_backend.ui.rl_runs import RunRequest, list_runs
from ai_backend.ui.training_job import TrainingJob

DAY = date(2025, 2, 12)


def test_period_and_resume_validation():
    request = RunRequest("trial", "E", DAY, DAY + timedelta(days=1), 42, 288)
    assert request.days == (DAY, DAY + timedelta(days=1))
    for change in (
        {"policy": "G"},
        {"device": "other"},
        {"seed": -1},
        {"steps": 2.5},
        {"budget": -1},
        {"budget": 1.1},
        {"completed": 288},
        {"dispatch": "R06"},
        {"dispatch": DispatchSettings(routing_override=RoutingSettings())},
        {"last": DAY - timedelta(days=1)},
    ):
        with pytest.raises(ValueError):
            replace(request, **change)


def test_dashboard_without_rl_group(tmp_path, monkeypatch):
    from ai_backend.ui.dashboard import dashboard

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(rl_workspace, "available", lambda: False)

    def page():
        dashboard(None, tmp_path / "datasets", tmp_path / "models")

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            user.find(kind=ui.tab, content="강화학습").click()
            await user.should_see("이 PC에 저장된 정책이 없습니다.")
            [start] = user.find(kind=ui.button, content="새 정책 학습").elements
            assert not start.enabled
            user.find(kind=ui.tab, content="시뮬레이션").click()
            await user.should_see("하루 불러오기")

    asyncio.run(check())


def test_job_guard_failure_and_retry(monkeypatch, tmp_path):
    slot = TrainingJob()
    request = RunRequest("trial", "F", DAY, DAY, 42, 288)
    gate = Event()

    def train(root, config, report, stop):
        assert root == tmp_path and config == request
        gate.wait(timeout=5)
        if not stop.is_set():
            raise ValueError("서울 자료 누락")
        report(saved=100)
        raise rl_training._Paused

    monkeypatch.setattr(rl_training, "run_worker", train)

    async def check():
        async with user_simulation(lambda: ui.label("test")) as user:
            await user.open("/")
            task = slot.start_policy(tmp_path, request)
            assert slot.occupied and slot.policies["seoul"].status.running
            assert slot.start_policy(tmp_path, request) is None
            assert slot.start_task("other", lambda: asyncio.sleep(0)) is None
            first = slot.policies["seoul"].status.attempt_id
            gate.set()
            await task
            assert "서울 자료 누락" in slot.policies["seoul"].status.stage
            retry = slot.start_policy(tmp_path, request)
            current = slot.policies["seoul"].status.attempt_id
            assert first != current
            assert not slot.policies["seoul"].request_stop(first)
            assert not slot.policies["seoul"].status.stopping
            assert slot.policies["seoul"].request_stop(current)
            assert not slot.policies["seoul"].request_stop(current)
            await retry
            assert (
                slot.policies["seoul"].status.saved == 100
                and not slot.policies["seoul"].status.running
            )

    asyncio.run(check())


def test_legacy_policy_is_viewable_but_cannot_resume(tmp_path, monkeypatch):
    from ai_backend.rebalancing.date_split import load_registered_split
    from ai_backend.rebalancing.date_split_sharing import publish_date_split
    from ai_backend.rebalancing.version import execution_version
    from ai_backend.ui.rl_runs import SavedRun

    monkeypatch.chdir(tmp_path)
    split = load_registered_split("seoul")
    publish_date_split(tmp_path, split)
    spec = {
        "purpose": "development",
        "seed": 42,
        "policy": {"policy": "E", "station_ids": ["1"]},
        "inputs": {
            "days": {str(DAY): {"limits": {"city_monthly": 100}}},
            "max_steps": 144,
        },
        "ppo": {"rollout_steps": 10, "learning_rate": 0.001},
        "predictor_version": "average",
        "mapping_version": "v1",
        "input_version": "v1",
        "code_sha256": "a" * 64,
        "execution": execution_version("seoul", "development", "average", "E"),
        "rewards": {},
    }
    updates = [{"steps": 10, "policy_loss": 1, "value_loss": 1}]
    old = SavedRun("old", 10, spec, updates, "b" * 64, 1.0)
    from ai_backend.rebalancing.fieldops.dispatch_checkpoint import dispatch_record

    current_spec = {**deepcopy(spec), "date_split": split.identity()}
    days = current_spec["inputs"]["days"]
    days[str(DAY)]["routes"] = {"routing": RoutingSettings().input_signature()}
    current_spec["dispatch"] = dispatch_record(days, DispatchSettings())
    current = replace(old, run_id="new", spec=current_spec)
    monkeypatch.setattr(rl_workspace, "available", lambda: True)
    monkeypatch.setattr(rl_workspace, "list_runs", lambda region: ([old, current], []))
    with pytest.raises(TypeError, match="날짜표"):
        old.request(20)
    invalid = deepcopy(current)
    invalid.spec["inputs"]["days"][str(DAY)]["routes"] = {}
    with pytest.raises(ValueError, match="배차 조건"):
        invalid.request(20)

    def page():
        rl_workspace.rl_workspace(TrainingJob(), lambda: tmp_path, lambda: True)

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            warning = "날짜표 판본이 없어 이어서 학습할 수 없습니다"
            await user.should_see(warning, retries=100)
            await user.should_see("월 예산 100P")
            [button] = user.find(kind=ui.button, content="이어서 학습").elements
            [picker] = user.find(
                kind=ui.select, content="로컬 실행 · 최신 저장 단계"
            ).elements
            assert not button.enabled
            with user:
                picker.set_value("new")
            await user.should_not_see(warning)
            assert button.enabled

    asyncio.run(check())


def test_policy_controls_and_live_coverage(tmp_path, monkeypatch):
    from ai_backend.rebalancing.date_split import load_registered_split
    from ai_backend.rebalancing.date_split_sharing import publish_date_split

    slot = TrainingJob()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(rl_workspace, "available", lambda: True)
    publish_date_split(tmp_path, load_registered_split("seoul"))

    def train(drive, request, report, stop):
        report(
            stage="행동 수집",
            stations=100,
            active=70,
            missing=28,
            reward=-1.25,
            device_label="GPU · 테스트 장치",
        )
        if not stop.wait(timeout=10):
            raise RuntimeError("중단 요청 누락")
        report(saved=100)
        raise rl_training._Paused

    monkeypatch.setattr(rl_training, "run_worker", train)

    def page():
        rl_workspace.rl_workspace(slot, lambda: tmp_path, lambda: True)

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            [policy] = user.find(kind=ui.toggle).elements
            [device] = user.find(kind=ui.select, content="학습 장치").elements
            [purpose] = user.find(kind=ui.select, content="실행 용도").elements
            [lead] = user.find(kind=ui.select, content="관측 마감").elements
            [algorithm] = user.find(marker="rl-routing-preset").elements
            [cadence] = user.find(marker="rl-dispatch-cadence").elements
            assert algorithm.value == "R02" and cadence.value == "R1"
            [split_mode] = user.find(marker="rl-split-mode").elements
            assert split_mode.value == "adaptive"
            assert set(algorithm.options) == set(ROUTING_PRESETS)
            assert set(cadence.options) == {"R1", "R2", "R3", "R4", "R5"}
            [response] = user.find(
                kind=ui.select, content="시민 반응 (인지율 / 절편)"
            ).elements
            assert response.value == "R2"
            assert lead.value == 0
            assert purpose.value == "development"
            assert device.value == "auto"
            await user.should_see("학습 22일 · 건너뜀 9일", retries=40)
            with user:
                policy.set_value("F")
                device.set_value("cuda")
                purpose.set_value("main")
                lead.set_value(2)
                response.set_value("R0")
                algorithm.set_value("R06")
                cadence.set_value("R5")
                split_mode.set_value("fixed")
            await user.should_see("하루 정기 배차 8회 · 전체/부분 후보 상한 144/36")
            await user.should_see("거치율 400%")
            await user.should_see("개입 목표는 다음 회차로 이월하지 않습니다")
            start = user.find(kind=ui.button, content="새 정책 학습")
            start.click()
            await user.should_see("70 / 100곳", retries=50)
            await user.should_see("28.0%")
            await user.should_see("-1.25")
            assert slot.policies["seoul"].status.request.policy == "F"
            assert slot.policies["seoul"].status.request.dispatch == DispatchSettings(
                "R06", "R5", split_mode="fixed"
            )
            assert not split_mode.enabled
            assert not algorithm.enabled and not cadence.enabled
            await user.should_see("배차 알고리즘 R06 · 배차 주기 R5")
            assert slot.policies["seoul"].status.request.experiment.lead_minutes == 2
            assert slot.policies["seoul"].status.request.intercept is None
            assert (
                slot.policies["seoul"].status.request.purpose == "main"
                and not purpose.enabled
            )
            assert (
                slot.policies["seoul"].status.request.device == "cuda"
                and not device.enabled
            )
            await user.should_see("학습 장치 · GPU · 테스트 장치")
            assert slot.policies["seoul"].status.request.budget == 900_000
            assert not next(iter(start.elements)).enabled
            user.find(kind=ui.button, content="저장 후 중단").click()
            for _ in range(50):
                if not slot.occupied:
                    break
                await asyncio.sleep(0.05)
            assert slot.policies["seoul"].status.stage == "저장 후 중단"

    asyncio.run(check())


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_start_truck_with_rule_mileage(tmp_path, monkeypatch, region):
    from ai_backend.rebalancing.date_split import load_registered_split
    from ai_backend.rebalancing.date_split_sharing import publish_date_split
    from ai_backend.rebalancing.experiment_settings import TRUCK_EXPERIMENT

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(rl_workspace, "available", lambda: True)
    slot = TrainingJob()
    publish_date_split(tmp_path, load_registered_split(region))
    monkeypatch.setattr(rl_training, "run_worker", lambda *a, **kw: None)

    def page():
        rl_workspace.rl_workspace(
            slot,
            lambda: tmp_path,
            lambda: True,
            get_region_id=lambda: region,
            models_dir=tmp_path / "models-t",
        )

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("건너뜀", retries=50)
            [policy] = user.find(kind=ui.toggle).elements
            with user:
                policy.set_value("T")
                [algorithm] = user.find(marker="rl-routing-preset").elements
                [cadence] = user.find(marker="rl-dispatch-cadence").elements
                [split] = user.find(marker="rl-split-mode").elements
                algorithm.set_value("T08")
                assert not split.visible
                algorithm.set_value("R10")
                assert split.visible and split.value == "adaptive"
                algorithm.set_value("T08")
                cadence.set_value("R2")
            await user.should_see("전체/부분 후보 상한 432/108")
            await user.should_see("T08 · 신규 작업은 5대씩")
            await user.should_see(
                "하루 정기 배차 30회" if region == "seoul" else "하루 정기 배차 48회"
            )
            await user.should_see("개입률 0·50·100%")
            [partner] = user.find(
                kind=ui.select, content="T 학습 중 마일리지 정책"
            ).elements
            assert partner.value == "C1"
            expected = {"C0", "C1", "C2", "C3"} if region == "seoul" else {"C1"}
            assert set(partner.options) == expected
            [predictor] = user.find(
                kind=ui.select, content="학습용 수요 예측기"
            ).elements
            assert predictor.visible and predictor.enabled
            selected = "model-" + "a" * 64
            if region == "seoul":
                with user:
                    predictor.set_options(
                        {"average": "과거 평균", selected: "모델 C"}, value=selected
                    )
                    partner.set_value("C3")
                [balance] = user.find(marker="rl-seoul-balanced").elements
                assert balance.visible and not balance.value
                with user:
                    balance.set_value(True)
            user.find(kind=ui.button, content="새 정책 학습").click()
            await user.should_see("학습 완료", retries=50)
            request = slot.policies[region].status.request
            assert request.region == region and request.policy == "T"
            assert request.experiment == TRUCK_EXPERIMENT
            assert request.dispatch == DispatchSettings("T08", "R2", split_mode="fixed")
            if region == "seoul":
                assert request.seoul_balanced_t
            assert request.models_dir == tmp_path / "models-t"
            assert request.mileage_partner is None
            assert request.model_id == (selected if region == "seoul" else None)
            assert request.mileage_rule == ("C3" if region == "seoul" else "C1")

    asyncio.run(check())


def test_daejeon_job_remains_stoppable_after_drive_disconnect(tmp_path, monkeypatch):
    from ai_backend.rebalancing.date_split import load_registered_split
    from ai_backend.rebalancing.date_split_sharing import publish_date_split

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(rl_workspace, "available", lambda: True)
    slot = TrainingJob()
    drive, region = tmp_path, "daejeon"
    publish_date_split(tmp_path, load_registered_split(region))

    def train(root, request, report, stop):
        report(stage="대전 자료 준비 완료", stations=20, active=17)
        if not stop.wait(timeout=15):
            raise RuntimeError("중단 요청 누락")
        report(saved=100)
        raise rl_training._Paused

    monkeypatch.setattr(rl_training, "run_worker", train)

    def page():
        refresh = rl_workspace.rl_workspace(
            slot, lambda: drive, lambda: True, get_region_id=lambda: region
        )
        ui.button("목록 확인", on_click=refresh)

    async def check():
        nonlocal drive, region
        async with user_simulation(page) as user:
            await user.open("/")
            user.find(kind=ui.button, content="목록 확인").click()
            await user.should_see("대전 전역")
            await user.should_see("학습 24일 · 건너뜀 7일", retries=40)
            user.find(kind=ui.button, content="새 정책 학습").click()
            await user.should_see("17 / 20곳", retries=40)
            drive, region = None, "seoul"
            await user.should_see("서울 전역", retries=40)
            await user.should_not_see("17 / 20곳")
            await user.should_see("이 PC에서 학습 중 · 대전 · E")
            [start] = user.find(kind=ui.button, content="새 정책 학습").elements
            assert not start.enabled
            user.find(kind=ui.button, content="저장 후 중단").click()
            for _ in range(60):
                if not slot.occupied:
                    break
                await asyncio.sleep(0.05)
            assert not slot.occupied
            assert slot.policies["daejeon"].status.stage == "저장 후 중단"

    asyncio.run(check())


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
@pytest.mark.parametrize("precompute", [False, True])
def test_new_tab_rejoins_baseline_without_restarting(
    tmp_path, monkeypatch, region, precompute
):
    """원래 화면이 만료되고 Drive 연결이 없어도 같은 실행을 조회하고 멈춘다."""
    from ai_backend.rebalancing.experiment_settings import Experiment

    monkeypatch.chdir(tmp_path)
    slot = TrainingJob()
    request = RunRequest(
        "reconnect",
        "E0-A",
        DAY,
        DAY,
        37,
        288,
        region=region,
        dispatch=DispatchSettings("R01", "R1"),
        experiment=Experiment(lead_minutes=2),
        precompute_only=precompute,
    )
    started = []

    def work(drive, request, report, stop, **options):
        started.append(request.run_id)
        report(
            stage="정책 B 검산 · 73/144회차 · 배차 확인",
            diagnostic_fraction=0.5,
            at=f"{DAY} 12:00",
        )
        if not stop.wait(40):
            raise RuntimeError("중단 요청 누락")
        raise rl_training._Paused

    monkeypatch.setattr(rl_training, "run_worker", work)

    def page():
        rl_workspace.rl_workspace(
            slot, lambda: None, lambda: True, get_region_id=lambda: region
        )

    async def check():
        async with user_simulation(page) as user:
            first = await user.open("/")
            task = slot.start_policy(tmp_path, request)
            attempt = slot.policies[region].status.attempt_id
            try:
                await user.should_see("정책 B 검산 · 73/144회차", retries=60)
                first.delete()
                await user.open("/")
                await user.should_see("검산 하루 진행률 50.0%", retries=60)
                await user.should_see(f"{DAY} 12:00 KST")
                await user.should_see("배차 알고리즘 R01 · 배차 주기 R1")
                await user.should_see("시드 37 · 목표 288단계")
                assert slot.policies[region].status.attempt_id == attempt
                assert slot.start_policy(tmp_path, request) is None
                button = "사전 계산 중단" if precompute else "저장 후 중단"
                user.find(kind=ui.button, content=button).click()
                await asyncio.wait_for(asyncio.shield(task), 10)
                expected = "사전 계산 중단" if precompute else "학습 준비 중 중단"
                await user.should_see(expected, retries=60)
                assert slot.policies[region].status.stage == expected
                assert slot.policies[region].status.diagnostic_fraction is None
                assert not slot.occupied and started == ["reconnect"]
                assert slot.policies[region].status.saved == 0
            finally:
                slot.policies[region].request_stop(attempt)
                await task

    asyncio.run(check())


def test_region_change_clears_last_policy_metrics(tmp_path, monkeypatch):
    from ai_backend.rebalancing import regions

    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(
        regions._REGIONS,
        "daejeon",
        regions.Region("daejeon", "대전", "test", 1, lambda: None),
    )
    slot = TrainingJob()
    slot.policies["seoul"]._status = rl_training.Status(
        RunRequest("trial", "E", DAY, DAY, 42, 288),
        running=False,
        stations=20,
        active=17,
        device_label="CPU",
    )
    area = "seoul"

    def page():
        refresh = rl_workspace.rl_workspace(
            slot, lambda: tmp_path, lambda: True, get_region_id=lambda: area
        )
        ui.button("목록 확인", on_click=refresh)

    async def check():
        nonlocal area
        async with user_simulation(page) as user:
            await user.open("/")
            user.find(kind=ui.button, content="목록 확인").click()
            await user.should_see("서울 전역")
            await user.should_see("17 / 20곳")
            await user.should_see("학습 장치 · CPU")
            [device] = user.find(kind=ui.select, content="학습 장치").elements
            [algorithm] = user.find(marker="rl-routing-preset").elements
            [cadence] = user.find(marker="rl-dispatch-cadence").elements
            with user:
                device.set_value("cpu")
                algorithm.set_value("R01")
                cadence.set_value("R3")
            await user.should_see("최대 10초")
            await user.should_see("하루 정기 배차 15회")
            area = "daejeon"
            await user.should_see("대전 전역", retries=40)
            await user.should_not_see("17 / 20곳")
            await user.should_see("실행 대기")
            await user.should_not_see("학습 장치 · CPU")
            assert device.value == "auto"
            assert (algorithm.value, cadence.value) == ("R02", "R1")
            await user.should_see("하루 정기 배차 144회")
            await user.should_not_see("최대 10초")
            with user:
                algorithm.set_value("R08")
            await user.should_see("전체 배차 후보 수에 제한이 없어")
            area = "seoul"
            await user.should_see("서울 전역", retries=40)
            assert device.value == "cpu"
            assert (algorithm.value, cadence.value) == ("R01", "R3")

    asyncio.run(check())


def test_calendar_previews_roles_and_passes_only_training_days(tmp_path, monkeypatch):
    from ai_backend.rebalancing.date_split import DateRole, load_registered_split
    from ai_backend.rebalancing.date_split_sharing import publish_date_split

    slot = TrainingJob()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(rl_workspace, "available", lambda: True)
    seoul = load_registered_split("seoul")
    daejeon = load_registered_split("daejeon")
    for split in (seoul, daejeon, load_registered_split("daejeon", "v002")):
        publish_date_split(tmp_path, split)
    region = "seoul"
    captured = []

    options = []

    def train(drive, request, report, stop, **kw):
        captured.append(request)
        options.append(kw)

    monkeypatch.setattr(rl_training, "run_worker", train)

    def page():
        rl_workspace.rl_workspace(
            slot, lambda: tmp_path, lambda: True, get_region_id=lambda: region
        )

    async def check():
        nonlocal region
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("학습 22일 · 건너뜀 9일", retries=40)
            await user.should_see(marker="rl-date-2025-01-09")
            [skipped] = user.find(
                kind=ui.expansion, content="건너뛴 날짜와 사유"
            ).elements
            [first] = user.find(kind=ui.select, marker="rl-first-month").elements
            [last] = user.find(kind=ui.select, marker="rl-last-month").elements
            with user:
                skipped.open()
                last.set_value("2025-02")
            await user.should_see("2025-01-09 · 자정 재고 전체 누락")
            await user.should_see("학습 43일 · 건너뜀 16일")
            [preview] = user.find(kind=ui.select, marker="rl-preview-month").elements
            with user:
                preview.set_value("2025-02")
            await user.should_see(marker="rl-date-2025-02-04")
            await user.should_not_see(marker="rl-date-2025-01-09")
            start = user.find(kind=ui.button, content="새 정책 학습")
            start.click()
            for _ in range(40):
                if captured and not slot.occupied:
                    break
                await asyncio.sleep(0.05)
            [request] = captured
            assert request.days == tuple(
                day for day in seoul.dates(DateRole.TRAIN) if day.month <= 2
            )
            assert request.split_id == seoul.identity()["split_id"]
            assert request.first == date(2025, 1, 1) and request.last == date(
                2025, 2, 28
            )

            with user:
                first.set_value("2025-11")
            await user.should_see("학습 0일 · 건너뜀 30일")
            assert not next(iter(start.elements)).enabled
            await user.should_see(marker="rl-date-2025-11-01")
            region = "daejeon"
            await user.should_see("학습 24일 · 건너뜀 7일", retries=40)
            assert first.value == "2026-01"
            [version] = user.find(kind=ui.select, marker="rl-split-version").elements
            with user:
                version.set_value("v002")
            await user.should_see("공유 날짜표 v002", retries=40)
            await user.should_see("학습 22일 · 건너뜀 9일")
            await user.should_see("2026-01-11 · 검증 직전일 · 다음 날 운행·정산 중첩")
            await user.should_not_see(marker="rl-date-2025-11-01")
            region = "seoul"
            await user.should_see("학습 0일 · 건너뜀 30일", retries=40)
            assert first.value == "2025-11"
            region = "daejeon"
            await user.should_see("공유 날짜표 v002", retries=40)
            assert version.value == "v002"
            [policy] = user.find(kind=ui.toggle).elements
            [roster] = user.find(
                kind=ui.select, content="신규 실행 · 선정 편성"
            ).elements
            [conflict] = user.find(
                kind=ui.select, content="신규 실행 · 선정 재고 충돌 처리"
            ).elements
            [capacities] = user.find(
                kind=ui.textarea,
                content="대전 01시 · 선정 지점별 K (JSON) · 재개 시에도 입력",
            ).elements
            with user:
                policy.set_value("T")
                roster.set_value("TRK-01")
                conflict.set_value("I02")
                capacities.set_value('{"ST0002":12}')
                [partner] = user.find(
                    kind=ui.select, content="T 학습 중 마일리지 정책"
                ).elements
                assert not partner.enabled and partner.value == "C1"
            start.click()
            for _ in range(40):
                if len(captured) == 2 and not slot.occupied:
                    break
                await asyncio.sleep(0.05)
            assert len(captured) == 2
            assert (
                captured[1].split_version == "v002"
                and captured[1].model_id is None
                and captured[1].mileage_rule == "C1"
                and captured[1].dispatch.routing_preset == "T08"
            )
            assert options[1]["capacities"] == {"ST0002": 12}
            assert options[1]["roster"] == "TRK-01" and options[1]["conflict"] == "I02"
            assert "capacities" not in options[0]

    asyncio.run(check())


def test_cuda_failure_precedes_drive_access(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        rl_training, "_prepare", lambda *args: pytest.fail("입력을 읽음")
    )
    request = RunRequest("trial", "E", DAY, DAY, 42, 2, device="cuda")
    with pytest.raises(RuntimeError, match="rl-cuda"):
        rl_training.train_region(tmp_path, request, lambda **kw: None, Event())


def _tiny_inputs(drive, days, report, region, inputs, store, audit):
    from ai_backend.rebalancing.adapters.seoul import SeoulDay
    from ai_backend.rebalancing.contracts import (
        CenterState,
        Demand,
        NetworkSnapshot,
        StationForecast,
        StationState,
        Usage,
    )
    from ai_backend.rebalancing.evaluation.dispatch import TRUCK_CAPACITY
    from ai_backend.rebalancing.predictors import FixedDemandPredictor

    start = datetime.combine(DAY, datetime.min.time(), timezone(timedelta(hours=9)))
    station = StationState(
        "A",
        "C",
        20,
        5,
        True,
        pending_delivery=0,
        pending_pickup=0,
        usage_history=(Usage(0, 0),) * 6,
    )
    snapshot = NetworkSnapshot(
        start,
        (station, replace(station, station_no="B", inventory=None)),
        (CenterState("C", 1, 0, 0, TRUCK_CAPACITY, 0, 0),),
    )
    data = SeoulDay(
        "2025-02",
        snapshot,
        {"A": (37.5, 127.0), "B": (37.501, 127.0)},
        (),
        (),
        frozenset(),
        {},
        {},
        0,
        (),
    )
    zero = Demand(0, 0)
    store.add(DAY, data, FixedDemandPredictor(StationForecast(zero, zero, zero)))


@pytest.mark.parametrize("policy", ["E", "F"])
def test_real_policy_pause_resume_and_catalog(policy, monkeypatch, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    from ai_backend.rebalancing import mileage_training
    from ai_backend.rebalancing.date_split import load_registered_split
    from ai_backend.rebalancing.date_split_sharing import publish_date_split

    monkeypatch.chdir(tmp_path)
    split = load_registered_split("seoul")
    publish_date_split(tmp_path, split)
    monkeypatch.setattr(rl_training, "_inputs", _tiny_inputs)
    settings = mileage_training.PPOSettings(rollout_steps=2, batch_size=2, epochs=1)
    monkeypatch.setattr(mileage_training, "PPOSettings", lambda **kwargs: settings)
    budget = 0 if policy == "E" else 150
    from ai_backend.rebalancing.experiment_settings import Experiment

    exp = Experiment(trucks_per_center=2, speed_kmh=17, service_seconds=40, failures=7)
    request = RunRequest(
        "trial",
        policy,
        DAY,
        DAY,
        42,
        4,
        budget=budget,
        intercept=-0.5,
        experiment=exp,
        dispatch=DispatchSettings("R06", "R4", split_mode="fixed")
        if policy == "E"
        else DispatchSettings(),
    )
    log = []

    def report(**row):
        log.append(row)

    stop = Event()
    stop.set()
    with pytest.raises(rl_training._Paused):
        rl_training.train_region(tmp_path, request, report, stop)
    [saved], errors = list_runs()
    assert saved.steps == 2 and not errors
    assert saved.spec["date_split"] == split.identity()
    assert any(row.get("device_label") == saved.device_label for row in log)
    assert saved.request(4, device="cuda").device == "cuda"
    assert saved.request(4).experiment == exp and saved.request(4).intercept == -0.5
    assert saved.request(4).dispatch == request.dispatch
    dispatch = saved.spec["dispatch"]
    assert dispatch["routing_preset"] == request.dispatch.routing_preset
    assert dispatch["cadence"] == request.dispatch.cadence.value
    assert dispatch["routing"]["speed_kmh"] == 17
    assert dispatch["routing"]["service_seconds"] == 40
    assert dispatch["ortools_version"]
    from ai_backend.rebalancing import policy_checkpoints
    from ai_backend.rebalancing.resume_compatibility import LEGACY_TRAINING_HASHES

    # 구판의 전체 해시가 등록된 경우에만 화면 사전 검사를 통과해 배차 검사까지 간다.
    with monkeypatch.context() as changed:
        import ortools

        # #155 병합 후 배차 설정을 포함하는 develop 체크포인트
        old = "16f28ba65abdeb7f5c4f3a5015df9fe2da1a9181f0a37c73500fc81961cc6dfe"
        compatible = LEGACY_TRAINING_HASHES[old]
        legacy = replace(saved, spec=dict(saved.spec, code_sha256=old))
        del legacy.spec["training_sha256"]
        changed.setattr(rl_training, "read_latest", lambda *a, **kw: legacy)
        changed.setattr(
            policy_checkpoints,
            "_code_hash",
            lambda *, training_only=False: compatible if training_only else "1" * 64,
        )
        changed.setattr(ortools, "__version__", "different")
        with pytest.raises(ValueError, match="OR-Tools"):
            rl_training.train_region(
                tmp_path, saved.request(4), lambda **kw: None, stop
            )
        assert (
            "training_sha256" not in legacy.spec and legacy.spec["code_sha256"] == old
        )
        legacy.spec["code_sha256"] = (
            "8f85e26022a9649eaa450fc04e28e10795e96b7d4993198b8d633ac21fcf1fc8"
        )
        with pytest.raises(ValueError, match="보호 작업"):
            rl_training.train_region(
                tmp_path, saved.request(4), lambda **kw: None, stop
            )
        legacy.spec["code_sha256"] = "f" * 64
        with pytest.raises(ValueError, match="호환 근거"):
            rl_training.train_region(
                tmp_path, saved.request(4), lambda **kw: None, stop
            )
    for other in (
        replace(request.dispatch, routing_preset="R03"),
        replace(request.dispatch, cadence="R5"),
        replace(request.dispatch, split_mode="adaptive" if policy == "E" else "fixed"),
    ):
        with pytest.raises(ValueError, match="저장 단계"):
            rl_training.train_region(
                tmp_path,
                replace(saved.request(4), dispatch=other),
                lambda **kw: None,
                stop,
            )
    assert saved.spec["rewards"]["failures"] == 7
    assert saved.budget == saved.request(4).budget == budget
    assert log[-2]["remaining"] == budget - budget * (DAY.day - 1) // 28
    assert not saved.spec["inputs"]["days"][str(DAY)]["limits"]["show_available"]
    with pytest.raises(ValueError, match="저장 단계"):
        rl_training.train_region(
            tmp_path, replace(saved.request(4), budget=300), lambda **kw: None, stop
        )
    with pytest.raises(ValueError, match="체크포인트의 학습일"):
        next_day = DAY + timedelta(days=1)
        rl_training.train_region(
            tmp_path,
            replace(saved.request(4), last=next_day, selected_days=(DAY, next_day)),
            lambda **kw: None,
            stop,
        )
    assert saved.policy == policy and saved.days == [str(DAY)]
    assert log[-1]["mean_reward"] == pytest.approx(saved.reward(saved.updates[-1]))
    assert log[-2]["stations"] == 2 and log[-2]["missing"] == 1
    assert log[-2]["active"] == 1
    assert log[-1]["saved"] == 2
    stop.clear()
    log.clear()
    with monkeypatch.context() as changed:
        changed.setattr(policy_checkpoints, "_code_hash", lambda **kw: "2" * 64)
        with pytest.raises(ValueError, match="training_sha256"):
            rl_training.train_region(
                tmp_path, saved.request(4), lambda **kw: None, stop
            )
        # 평가 코드만 변경하면 실제 이어 학습까지 허용한다.
        changed.setattr(
            policy_checkpoints,
            "_code_hash",
            lambda *, training_only=False: (
                saved.spec["training_sha256"] if training_only else "2" * 64
            ),
        )
        rl_training.train_region(tmp_path, saved.request(4, device="cpu"), report, stop)
    assert any(row.get("device_label") == "CPU" for row in log)
    assert [x["collected"] for x in log if "collected" in x] == [2, 2, 3, 4]
    assert log[-1]["saved"] == 4
    with pytest.raises(ValueError, match="목록"):
        rl_training.train_region(tmp_path, saved.request(4), report, stop)
    root = Path("data/rebalancing_runs/trial")
    (root / ".pending-x").mkdir()
    [latest], errors = list_runs()
    assert latest.steps == 4 and len(latest.updates) == 2 and not errors
    assert latest.spec["dispatch"] == dispatch
    # 이전 형식은 실제 차량 입력을 읽어 표시하고 새 체크포인트로 덮어쓰지 않는다.
    import json
    from hashlib import sha256

    from ai_backend.rebalancing.policy_checkpoints import load_recorded_policy

    folder = root / "step-000000004"
    record = json.loads((folder / "manifest.json").read_bytes())
    record["schema"] = 2
    del record["spec"]["dispatch"]
    data = json.dumps(record).encode()
    (folder / "manifest.json").write_bytes(data)
    (folder / "COMPLETE").write_text(sha256(data).hexdigest(), encoding="ascii")
    [legacy], errors = list_runs()
    assert not errors and legacy.dispatch == request.dispatch
    assert load_recorded_policy("trial")[1]["schema"] == 2
    (root / "step-000000004/manifest.json").write_bytes(b"broken")
    assert list_runs()[0] == [] and "체크섬" in list_runs()[1][0]


def test_cache_preview_discards_result_after_seed_change(tmp_path, monkeypatch):
    from ai_backend.rebalancing.date_split import load_registered_split
    from ai_backend.rebalancing.date_split_sharing import publish_date_split
    from ai_backend.rebalancing.normalization_cache import NormalizationCache

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(rl_workspace, "available", lambda: True)
    publish_date_split(tmp_path, load_registered_split("seoul"))

    def page():
        rl_workspace.rl_workspace(TrainingJob(), lambda: tmp_path, lambda: True)

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("일치하는 캐시 없음", retries=60)
            [seed] = user.find(kind=ui.number, content="난수 시드").elements
            [hint] = user.find(marker="rl-cache-status").elements
            messages = []
            set_text = hint.set_text
            io_bound = rl_workspace.run.io_bound
            started, release = asyncio.Event(), asyncio.Event()

            def record(text):
                messages.append(text)
                return set_text(text)

            async def delayed(func, *args, **kwargs):
                if getattr(func, "__func__", None) is NormalizationCache.candidates:
                    if not started.is_set():
                        started.set()
                        await release.wait()
                        return "이전 시드 캐시"
                    return "새 시드 캐시"
                return await io_bound(func, *args, **kwargs)

            monkeypatch.setattr(hint, "set_text", record)
            monkeypatch.setattr(rl_workspace.run, "io_bound", delayed)
            user.find(kind=ui.button, content="캐시 확인").click()
            await asyncio.wait_for(started.wait(), timeout=3)
            with user:
                seed.set_value(43)
            release.set()
            await user.should_see("새 시드 캐시", retries=60)
            assert "이전 시드 캐시" not in messages

    asyncio.run(check())


def test_statistics_button_and_progress(tmp_path, monkeypatch):
    from ai_backend.rebalancing.date_split import load_registered_split
    from ai_backend.rebalancing.date_split_sharing import publish_date_split

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(rl_workspace, "available", lambda: True)
    slot = TrainingJob()
    publish_date_split(tmp_path, load_registered_split("seoul"))

    def prepare(root, request, report, stop, **kwargs):
        report(normalization="캐시 사용 가능 · 로컬 저장 · Drive 저장")

    monkeypatch.setattr(rl_training, "run_worker", prepare)

    def page():
        rl_workspace.rl_workspace(slot, lambda: tmp_path, lambda: True)

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("일치하는 캐시 없음", retries=60)
            [share] = user.find(marker="rl-cache-share").elements
            assert not share.value
            with user:
                share.set_value(True)
            user.find(marker="rl-precompute").click()
            await user.should_see("표준화 통계 준비 완료", retries=60)
            await user.should_see("캐시 사용 가능")
            assert slot.policies["seoul"].status.request.precompute_only
            assert slot.policies["seoul"].status.request.share_statistics
            assert not slot.policies["seoul"].status.saved

    asyncio.run(check())


def test_cache_preview_refreshes_after_stop_between_local_and_drive(
    tmp_path, monkeypatch
):
    pytest.importorskip("torch")
    from ai_backend.rebalancing.date_split import load_registered_split
    from ai_backend.rebalancing.date_split_sharing import publish_date_split
    from ai_backend.rebalancing.mileage_model import MileageModel
    from ai_backend.rebalancing.normalization_cache import NormalizationCache
    from ai_backend.rebalancing.observations import SlotLayout

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(rl_workspace, "available", lambda: True)
    publish_date_split(tmp_path, load_registered_split("seoul"))
    slot = TrainingJob()
    model = MileageModel(SlotLayout(("1",), ("c",)))
    model.valid_count.fill_(3)
    allow_save = Event()
    candidates = NormalizationCache.candidates

    def preview(cache):
        message = candidates(cache)
        status = slot.policies["seoul"].status
        if status and status.running:
            return f"계산 중 · {message}"
        return message

    def prepare(root, request, report, stop, **kwargs):
        cache = request.statistics_cache(root, report)

        def check_stop():
            if list(cache.local.rglob("*.json")):
                report(stage="로컬 저장 직후")
                if not stop.wait(15):
                    raise RuntimeError("중단 요청 누락")
                raise rl_training._Paused

        if not allow_save.wait(15):
            raise RuntimeError("실행 중 캐시 조회 누락")
        replace(cache, check_stop=check_stop).prepare(
            model, {"torch": "2.16"}, lambda: None
        )

    monkeypatch.setattr(NormalizationCache, "candidates", preview)
    monkeypatch.setattr(rl_training, "run_worker", prepare)

    def page():
        rl_workspace.rl_workspace(slot, lambda: tmp_path, lambda: True)

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("일치하는 캐시 없음", retries=60)
            [share] = user.find(marker="rl-cache-share").elements
            with user:
                share.set_value(True)
            user.find(marker="rl-precompute").click()
            try:
                await user.should_see("계산 중 · 일치하는 캐시 없음", retries=60)
                allow_save.set()
                await user.should_see("로컬 저장 직후", retries=60)
                user.find(kind=ui.button, content="사전 계산 중단").click()
                await user.should_see(
                    kind=ui.label, content="사전 계산 중단", retries=60
                )
                await user.should_see(
                    marker="rl-cache-status", content="로컬 캐시 후보 있음", retries=60
                )
                status = slot.policies["seoul"].status
                assert status.stage == "사전 계산 중단" and not status.normalization
                assert status.request.share_statistics
                cache = status.request.statistics_cache(tmp_path, None)
                assert "로컬" in cache.candidates()
                assert not cache.drive.exists()
            finally:
                allow_save.set()
                if slot.policies["seoul"].status:
                    slot.policies["seoul"].request_stop(
                        slot.policies["seoul"].status.attempt_id
                    )

    asyncio.run(check())


def test_stop_accepted_while_precompute_worker_exits(monkeypatch, tmp_path):
    job = rl_training.PolicyJob()
    request = RunRequest("latest", "E", DAY, DAY, 42, 288, precompute_only=True)
    job._status = rl_training.Status(request)

    def finish(*args, **kwargs):
        assert job.request_stop(job.status.attempt_id)

    monkeypatch.setattr(rl_training, "run_worker", finish)
    job._execute(tmp_path, request)
    assert job.status.stage == "사전 계산 중단"
    assert not job.status.running
    assert not job.request_stop(job.status.attempt_id)


def test_regional_rl_jobs_share_one_dashboard_and_stop_independently(
    tmp_path, monkeypatch
):
    from ai_backend.rebalancing.date_split import load_registered_split
    from ai_backend.rebalancing.date_split_sharing import publish_date_split

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(rl_workspace, "available", lambda: True)
    slot = TrainingJob()
    region = "seoul"
    for area in slot.policies:
        publish_date_split(tmp_path, load_registered_split(area))

    def train(root, request, report, stop, **options):
        steps = 17 if request.region == "seoul" else 23
        report(stage="경험 수집", collected=steps, stations=20, active=steps - 5)
        if not stop.wait(30):
            raise RuntimeError("중단 요청 누락")
        report(saved=steps)
        raise rl_training._Paused

    monkeypatch.setattr(rl_training, "run_worker", train)

    def page():
        rl_workspace.rl_workspace(
            slot, lambda: tmp_path, lambda: True, get_region_id=lambda: region
        )

    async def check():
        nonlocal region
        async with user_simulation(page) as user:
            await user.open("/")
            try:
                start = user.find(kind=ui.button, content="새 정책 학습")
                await user.should_see("서울 전역", retries=60)
                start.click()
                await user.should_see(
                    marker="rl-job-progress-seoul", content="경험 수집", retries=60
                )
                seoul = slot.policies["seoul"]
                assert slot.start_policy(tmp_path, seoul.status.request) is None
                assert slot.start_task("other", lambda: asyncio.sleep(0)) is None

                region = "daejeon"
                await user.should_see("대전 전역", retries=60)
                await user.should_see("학습 24일 · 건너뜀 7일", retries=60)
                assert next(iter(start.elements)).enabled
                start.click()
                await user.should_see(
                    marker="rl-job-progress-daejeon", content="경험 수집", retries=60
                )
                daejeon = slot.policies["daejeon"]
                assert seoul.status.running and daejeon.status.running
                assert (seoul.status.collected, daejeon.status.collected) == (17, 23)
                assert not daejeon.request_stop(seoul.status.attempt_id)
                assert slot.start_policy(tmp_path, daejeon.status.request) is None

                user.find(marker="rl-stop-seoul").click()
                await user.should_not_see(marker="rl-job-seoul", retries=60)
                assert seoul.status.saved == 17 and not seoul.status.running
                assert daejeon.status.running and not daejeon.status.stopping

                region = "seoul"
                await user.should_see("서울 전역", retries=60)
                await user.should_see(marker="rl-job-daejeon", retries=60)
                user.find(marker="rl-stop-daejeon").click()
                await user.should_not_see(marker="rl-job-daejeon", retries=60)
                assert daejeon.status.saved == 23 and not daejeon.status.running
                assert not slot.occupied

                exclusive = slot.start_task("workflow", lambda: asyncio.sleep(0))
                assert exclusive is not None
                assert not slot.can_start_policy("seoul")
                assert not slot.can_start_policy("daejeon")
                await exclusive
            finally:
                for job in slot.policies.values():
                    if job.status:
                        job.request_stop(job.status.attempt_id)

    asyncio.run(check())


def test_tashu_policy_slot_forwards_operating_options(tmp_path, monkeypatch):
    from ai_backend.rebalancing.experiment_settings import TRUCK_EXPERIMENT

    slot = TrainingJob()
    day = date(2026, 5, 2)
    request = RunRequest(
        "operating",
        "T",
        day,
        day + timedelta(days=1),
        42,
        288,
        region="daejeon",
        split_version="v002",
        parallel_envs=2,
        experiment=TRUCK_EXPERIMENT,
    )
    options = rl_workspace._training_options(request, '{"ST0002":12}', "TRK-01", "I02")
    received = []

    def worker(root, config, report, stop, *, queued_at, **kwargs):
        received.append((config, kwargs))

    monkeypatch.setattr(rl_training, "run_worker", worker)

    async def check():
        async with user_simulation(lambda: ui.label("test")) as user:
            await user.open("/")
            await slot.start_policy(tmp_path, request, **options)
            assert received == [(request, options)]
            assert slot.policies["seoul"].status is None

    asyncio.run(check())


def test_same_policy_checkpoint_cannot_be_reopened_from_another_dashboard(
    tmp_path, monkeypatch
):
    from ai_backend.preprocessing.output_lock import output_lock
    from ai_backend.rebalancing.regions import get_region

    monkeypatch.chdir(tmp_path)
    requests = [
        RunRequest("same-id", "E", DAY, DAY, 42, 288, region=area)
        for area in ("seoul", "daejeon")
    ]
    processed = []
    monkeypatch.setattr(
        rl_training,
        "_train",
        lambda _, request, *args, **options: processed.append(request.region),
    )
    folder = get_region("seoul").run_path("same-id")
    folder.parent.mkdir(parents=True)
    with output_lock(folder.with_name(".same-id.lock")):
        with pytest.raises(ValueError, match="같은 지역·실행 ID"):
            rl_training.train_region(tmp_path, requests[0], lambda **row: None, Event())
        rl_training.train_region(tmp_path, requests[1], lambda **row: None, Event())
    rl_training.train_region(tmp_path, requests[0], lambda **row: None, Event())
    assert processed == ["daejeon", "seoul"]
