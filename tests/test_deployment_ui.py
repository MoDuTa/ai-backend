"""대시보드의 지역 전환과 배포 폼 진입을 확인한다."""

import asyncio
from dataclasses import replace
from functools import partial

from nicegui import ui
from nicegui.testing import user_simulation

from ai_backend.ui import deployment_workspace as workspace
from ai_backend.ui.dashboard import dashboard
from ai_backend.ui.deployment_models import DeploymentCandidate


def test_deployment_tab_uses_dashboard_region(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    drive = tmp_path / "drive"
    (drive / "regions/daejeon").mkdir(parents=True)
    page = partial(dashboard, drive, tmp_path / "datasets", tmp_path / "models")

    async def browse():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("Drive 연결됨", retries=100)
            [tab] = user.find(kind=ui.tab, content="모델 배포").elements
            with user:
                tab.tabs.set_value("deployment")
            await user.should_see("서울 배포 모델", retries=100)
            await user.should_see("패키지 생성 및 검증")
            await user.should_see("배포 후보 0개", retries=100)
            [region] = user.find(kind=ui.select, content="지역").elements
            with user:
                region.set_value("daejeon")
            await user.should_see("대전 배포 모델", retries=100)
            await user.should_not_see("서울 배포 모델")
            await user.should_see("저장된 배포 패키지")

    asyncio.run(browse())


def _candidate(tmp_path, kind, title, tag, *, steps=None):
    folder = tmp_path / title
    if steps:
        folder /= f"step-{steps:09d}"
    return DeploymentCandidate(
        region="seoul",
        kind=kind,
        source="로컬",
        folder=folder,
        run_id=title,
        title=title,
        algorithm="LightGBM" if kind == "forecast" else "PPO",
        columns=("slot_10min",),
        training=(),
        validation=(),
        metrics={"loss": 9} if steps else {"mae": 1},
        weights=(),
        blocked_reason=None,
        steps=steps,
        available_steps=(144, 288) if steps else (),
        manifest_sha256=tag * 64,
    )


def _page(tmp_path, region="seoul"):
    refresh = workspace.deployment_workspace(tmp_path, lambda: None, region, tmp_path)
    ui.timer(0, refresh, once=True)


def _field(user, kind, label):
    [field] = [
        field
        for field in user.find(kind=kind, content=label).elements
        if field.label == label
    ]
    return field


def test_daejeon_v002_appears_only_in_exclusion_details(tmp_path, monkeypatch):
    reason = "대전 v002 운영일 정책은 현재 운영 묶음에서 지원하지 않습니다."
    old_mileage = replace(
        _candidate(tmp_path, "mileage", "v001 마일리지", "a", steps=144),
        region="daejeon",
    )
    old_truck = replace(
        _candidate(tmp_path, "truck", "v001 트럭", "b", steps=144),
        region="daejeon",
    )
    blocked = (
        replace(
            _candidate(tmp_path, "mileage", "v002 마일리지", "c", steps=144),
            region="daejeon",
            blocked_reason=reason,
        ),
        replace(
            _candidate(tmp_path, "truck", "v002 트럭", "d", steps=144),
            region="daejeon",
            blocked_reason=reason,
        ),
    )
    monkeypatch.setattr(
        workspace,
        "list_deployment_models",
        lambda *args, **kwargs: ([old_mileage, old_truck, *blocked], []),
    )

    async def browse():
        async with user_simulation(partial(_page, tmp_path, "daejeon")) as user:
            await user.open("/")
            await user.should_see("배포 후보 2개", retries=100)
            user.find(kind=ui.expansion, content="제외 및 읽기 오류 2건").click()
            for row in blocked:
                await user.should_see(f"{row.title} · {reason}")
            mileage = _field(user, ui.select, "마일리지 · E0-A")
            truck = _field(user, ui.select, "트럭 재배치")
            assert set(mileage.options) == {workspace._candidate_key(old_mileage)}
            assert set(truck.options) == {"rule", workspace._candidate_key(old_truck)}

    asyncio.run(browse())


def test_deployment_refresh_failure_keeps_matching_selection(tmp_path, monkeypatch):
    first = _candidate(tmp_path, "forecast", "원래 예측", "a")
    second = _candidate(tmp_path, "forecast", "다른 예측", "b")
    truck_run = _candidate(tmp_path, "truck", "트럭 실행", "c", steps=288)
    results = iter(([first, second, truck_run], [second, first], []))
    lookups = iter(({}, OSError("패키지 경로 접근 실패"), {}))

    def saved_packages(*args):
        del args
        result = next(lookups)
        if isinstance(result, OSError):
            raise result
        return result

    monkeypatch.setattr(
        workspace, "list_deployment_models", lambda *a, **k: (next(results), [])
    )
    monkeypatch.setattr(workspace, "saved_packages", saved_packages)

    async def browse():
        async with user_simulation(partial(_page, tmp_path)) as user:
            await user.open("/")
            await user.should_see("배포 후보 3개", retries=100)
            forecast = _field(user, ui.select, "수요 예측 · 모델 C 120분")
            truck = _field(user, ui.select, "트럭 재배치")
            refresh = user.find(kind=ui.button, content="목록 새로고침")
            with user:
                forecast.set_value(workspace._candidate_key(first))
                truck.set_value(workspace._candidate_key(truck_run))
            await user.should_see("원래 예측 · 로컬")
            refresh.click()
            await user.should_see("목록 조회 실패 · 패키지 경로 접근 실패", retries=100)
            assert forecast.value == workspace._candidate_key(first)
            assert truck.value == workspace._candidate_key(truck_run)
            await user.should_see("원래 예측 · 로컬")
            refresh.click()
            await user.should_see("배포 후보 0개", retries=100)
            assert forecast.value is None
            assert truck.value == "rule"

    asyncio.run(browse())


def test_deployment_build_uses_the_displayed_steps_and_keeps_saved_result(
    tmp_path, monkeypatch
):
    forecast_run = _candidate(tmp_path, "forecast", "예측", "a")
    mileage_run = _candidate(tmp_path, "mileage", "마일리지 실행", "b", steps=288)
    truck_run = _candidate(tmp_path, "truck", "트럭 실행", "c", steps=288)
    older = {
        row.run_id: replace(
            row,
            folder=row.folder.with_name("step-000000144"),
            steps=144,
            metrics={"loss": loss},
            manifest_sha256=tag * 64,
        )
        for row, loss, tag in ((mileage_run, 2, "d"), (truck_run, 3, "e"))
    }
    target = tmp_path / "seoul" / "test-001"
    builds = []
    fetched = []

    def policy_candidate(region, run_id, steps):
        fetched.append((region, run_id, steps))
        return older[run_id]

    def build_package(output, region, version, inputs):
        assert (output, region, version) == (tmp_path, "seoul", target.name)
        builds.append(inputs)
        target.mkdir(parents=True)
        (target / "COMPLETE").touch()
        return target, {
            "mapped": 3,
            "forecast": 1,
            "average": 1,
            "unmapped": 0,
            "mileage_center_unmapped": 1,
            "truck_mapped": 1,
            "truck_unmapped": 2,
        }

    def saved_packages(*args):
        del args
        if target.exists():
            raise OSError("패키지 목록 접근 실패")
        return {}

    monkeypatch.setattr(
        workspace,
        "list_deployment_models",
        lambda *a, **k: ([forecast_run, mileage_run, truck_run], []),
    )
    monkeypatch.setattr(workspace, "policy_candidate", policy_candidate)
    monkeypatch.setattr(workspace, "build_split_bundle", build_package)
    monkeypatch.setattr(workspace, "saved_packages", saved_packages)

    async def browse():
        async with user_simulation(partial(_page, tmp_path)) as user:
            await user.open("/")
            await user.should_see("배포 후보 3개", retries=100)
            for label, row in (
                ("수요 예측 · 모델 C 120분", forecast_run),
                ("마일리지 · E0-A", mileage_run),
                ("트럭 재배치", truck_run),
            ):
                with user:
                    _field(user, ui.select, label).set_value(
                        workspace._candidate_key(row)
                    )
            await user.should_see("마일리지 실행 · 로컬 · 288스텝")
            for label in ("마일리지 학습 단계", "트럭 학습 단계"):
                with user:
                    _field(user, ui.select, label).set_value(144)
            await user.should_see("마일리지 실행 · 로컬 · 144스텝", retries=100)
            await user.should_see("트럭 실행 · 로컬 · 144스텝", retries=100)
            await user.should_see("LOSS 2")
            await user.should_see("LOSS 3")
            await user.should_not_see("LOSS 9")
            for label, value in (
                ("배포 판본", target.name),
                ("검증 회차 KST", "2027-01-14T08:30:00"),
                ("기준정보 CSV 경로", str(tmp_path / "2027-01-14.csv")),
                ("운영 피처 Parquet 경로", str(tmp_path / "features.parquet")),
                ("배차용 과거 평균 Parquet 경로", str(tmp_path / "average.parquet")),
                ("공휴일 JSON 파일 또는 폴더", str(tmp_path / "holidays")),
            ):
                with user:
                    _field(user, ui.input, label).set_value(value)
            user.find(kind=ui.button, content="패키지 생성 및 검증").click()
            await user.should_see("패키지 생성 완료", retries=100)
            await user.should_see("마일리지 센터 미연결 1곳")
            await user.should_see("트럭 T 연결 1곳 · 트럭 T 미연결 2곳")
            await user.should_see("저장된 패키지 목록 갱신 실패", retries=100)
            await user.should_see(str(target))
            assert _field(user, ui.select, "배포 판본").value == target.name

    asyncio.run(browse())
    assert set(fetched) == {
        ("seoul", row.run_id, 144) for row in (mileage_run, truck_run)
    }
    [inputs] = builds
    assert (inputs.mileage.folder, inputs.mileage.manifest_sha256) == (
        older[mileage_run.run_id].folder,
        "d" * 64,
    )
    assert (inputs.truck.folder, inputs.truck.manifest_sha256) == (
        older[truck_run.run_id].folder,
        "e" * 64,
    )
