import asyncio
from dataclasses import replace

import pytest
from nicegui import ui
from nicegui.testing import user_simulation
from test_training_workflow import write_workflow_inputs

from ai_backend.features.registry import RENTAL_COUNTS
from ai_backend.flows.monthly_selection import MonthOptions, Period, inspect_month
from ai_backend.flows.seoul_preparation import aggregate_rental_month
from ai_backend.flows.workflow_state import month_range, workflow_months
from ai_backend.training.prediction_horizons import PredictionHorizon
from ai_backend.ui.data_workspace import dataset_workspace


def test_period_includes_boundaries_but_not_gap():
    train = month_range("2023-11", "2024-01", "학습")
    assert workflow_months(train, "2024-03", "2024-04", "seoul") == (
        ("2023-11", "2023-12", "2024-01"),
        ("2024-03", "2024-04"),
    )
    with pytest.raises(ValueError, match="학습 종료"):
        month_range("2024-02", "2024-01", "학습")
    with pytest.raises(ValueError, match="검증 종료"):
        workflow_months(train, "2024-04", "2024-03", "seoul")
    with pytest.raises(ValueError, match="앞서야"):
        workflow_months(train, "2024-01", "2024-02", "seoul")
    with pytest.raises(ValueError, match="대전 검증"):
        workflow_months(train, "2025-06", "2025-07", "daejeon")


def test_raw_month_is_only_eligible_with_preparation(tmp_path):
    write_workflow_inputs(tmp_path)
    period = Period(
        tmp_path,
        "seoul",
        PredictionHorizon(120),
        ("2024-05",),
        ("2024-06",),
        True,
        False,
        None,
    )
    assert "rentals" in inspect_month(period, "2024-05").automatic
    assert not (tmp_path / RENTAL_COUNTS / "2024-05.parquet").exists()
    with pytest.raises(ValueError, match="필수 입력"):
        inspect_month(replace(period, prepare=False), "2024-05")
    with pytest.raises(ValueError, match="판정"):
        inspect_month(replace(period, estimated=True), "2024-05")


def test_dataset_range_checks_both_periods_and_reuses_existing_month(tmp_path, monkeypatch):
    drive = tmp_path / "drive"
    write_workflow_inputs(drive)
    aggregate_rental_month(drive, "2024-05")
    output = tmp_path / "out"
    finished = []

    def page():
        region = ui.select({"seoul": "서울"}, value="seoul")
        dataset_workspace(drive, output, region, finished.append, lambda *_: None)

    async def check():
        from nicegui import run

        from ai_backend.flows.monthly_pipeline import MonthlyPipeline

        original = run.io_bound
        gate = asyncio.Event()
        entered = asyncio.Event()

        async def hold_first_month(func, *args, **kwargs):
            if getattr(func, "__func__", None) is MonthlyPipeline.generate:
                entered.set()
                await gate.wait()
            return await original(func, *args, **kwargs)

        monkeypatch.setattr(run, "io_bound", hold_first_month)
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("Drive 연결됨", retries=60)

            def set_value(key, value):
                [field] = user.find(marker=f"dataset-{key}").elements
                with user:
                    field.set_value(value)

            set_value("mode", "range")
            await user.should_see(marker="dataset-check")
            for key in (
                "train-start",
                "train-end",
                "validation-start",
                "validation-end",
            ):
                set_value(key, "2024-05" if key.startswith("train") else "2024-06")
            user.find(marker="dataset-check").click()
            await user.should_see("학습 1개월 · 검증 1개월", retries=100)
            user.find(marker="dataset-feature-month").click()
            set_value("validation-end", "2024-07")
            await user.should_not_see(marker="dataset-feature-month")
            user.find(marker="dataset-check").click()
            await user.should_see("2024-07 입력 확인 실패", retries=100)
            [button] = user.find(
                kind=ui.button, content="선택 기간 데이터셋 생성"
            ).elements
            assert not button.enabled and not finished
            set_value("validation-end", "2024-06")
            for expected in (2, 3):
                user.find(marker="dataset-check").click()
                await user.should_see(marker="dataset-feature-month", retries=100)
                user.find(marker="dataset-feature-month").click()
                user.find(kind=ui.button, content="선택 기간 데이터셋 생성").click()
                if expected == 2:
                    await asyncio.wait_for(entered.wait(), timeout=10)
                    user.find(marker="dataset-pause").click()
                    await user.should_see("중단 예약됨")
                    gate.set()
                    await user.should_see("중단 완료 · 다음 월 2024-06", retries=150)
                    await user.should_see("전체 1/2개월")
                    assert len(finished) == 1
                    # 먼저 로컬 누락을 감지하고, 복원 후에는 사라진 공유본만 다시 게시한다.
                    may = output / finished[0] / "2024-05"
                    shared = drive / "training_sets" / finished[0] / "2024-05"
                    shared.rename(tmp_path / "previous-share")
                    quality = may / "quality.json"
                    saved = quality.rename(tmp_path / "saved-quality")
                    stamp = (may / "features.parquet").stat().st_mtime_ns
                    user.find(marker="dataset-resume").click()
                    await user.should_see("실패", retries=100)
                    await user.should_see(marker="dataset-resume", retries=100)
                    assert not (may.parent / "2024-06").exists()
                    assert not shared.exists()
                    saved.rename(quality)
                    user.find(marker="dataset-resume").click()
                for _ in range(200):
                    if len(finished) == expected:
                        break
                    await asyncio.sleep(0.1)
                await user.should_see("기간 생성 완료")
                assert len(finished) == expected
                paths = [
                    output / finished[-1] / month / "manifest.json"
                    for month in ("2024-05", "2024-06")
                ]
                assert all(p.exists() for p in paths)
                assert all(
                    (drive / "training_sets" / p.relative_to(output)).exists()
                    for p in paths
                )
                if expected == 2:
                    assert (may / "features.parquet").stat().st_mtime_ns == stamp
                    await user.should_see("신규 1 · 재사용 1")
                    stamps = [p.stat().st_mtime_ns for p in paths]
                else:
                    assert stamps == [p.stat().st_mtime_ns for p in paths]

    asyncio.run(check())


def test_common_features_exclude_validation_gaps_and_reset_on_range_change(
    tmp_path, monkeypatch
):
    from ai_backend.ui.monthly_selection import MonthlySelection

    calls = []

    def inspect(period, month):
        calls.append(month)
        features = (
            {"month"} if month == "2025-02" else {"month", "weather", "custom_test"}
        )
        return MonthOptions(frozenset(features), frozenset(), False)

    monkeypatch.setattr("ai_backend.ui.monthly_selection.inspect_month", inspect)
    holder = []

    def page():
        picker = MonthlySelection(
            "dataset",
            lambda: tmp_path,
            lambda: "seoul",
            lambda: PredictionHorizon(60),
            ui.checkbox("추정 0건"),
            None,
        )
        picker.labels = {"custom_test": "사용자 기압"}
        holder.append(picker)

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            [picker] = holder
            with user:
                picker.first.set_value("2024-10")
                picker.last.set_value("2024-11")
                picker.start.set_value("2025-01")
                picker.end.set_value("2025-02")
            user.find(marker="dataset-check").click()
            await user.should_see("학습 2개월 · 검증 2개월")
            assert calls == ["2024-10", "2024-11", "2025-01", "2025-02"]
            assert set(picker.boxes) == {"month"}
            user.find(marker="dataset-feature-month").click()
            assert picker.selection()[1] == ("month",)
            user.find(marker="dataset-include-validation").click()
            assert not picker.ready()
            user.find(marker="dataset-check").click()
            await user.should_see("생성 2개월 · 공통 피처 3개")
            assert calls[4:] == ["2024-10", "2024-11"]
            assert set(picker.boxes) == {"month", "weather", "custom_test"}
            assert picker.selection()[1] == ()

    asyncio.run(check())


def test_common_inspection_allows_missing_status_but_rejects_damage(tmp_path):
    from test_target_bundle import seoul_plan

    from ai_backend.preprocessing.rental_status import build_rental_status

    plan = seoul_plan(tmp_path)
    month = "2024-01"
    period = Period(
        plan.drive, "seoul", plan.horizon, (month,), ("2024-02",), False, False, None, 1
    )
    inspect_month(period, month)
    table = build_rental_status(plan.drive, month)
    table.write_bytes(b"broken")
    inspect_month(replace(period, unified_revision=None), month)
    with pytest.raises(ValueError, match="판정표 읽기"):
        inspect_month(period, month)
