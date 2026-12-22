"""한 모델의 입력 규모, 실제 여유량과 화면 갱신을 검증한다."""

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
from nicegui import ui
from nicegui.testing.user_simulation import user_simulation
from test_training_settings_ui import dashboard_page as dashboard_page  # noqa: PLC0414
from test_training_settings_ui import select_months
from test_workflow_experiments_ui import configure, field, page_for

from ai_backend.training import resource_estimate as resources
from ai_backend.training.daejeon_policy import WEIGHTED
from ai_backend.training.prediction_horizons import PredictionHorizon


@pytest.fixture
def inputs(tmp_path):
    request = resources.EstimateInput(
        tmp_path / "sets",
        tmp_path / "models",
        ("2025-05", "2025-06"),
        ("2025-07",),
        PredictionHorizon(120),
        "lightgbm",
        (("month",), ("month", "season")),
    )
    for month, counts in zip(
        (*request.training, *request.validation),
        [(10, 80, 20, 30, 40, 30), (90, 1, 10, 20, 10, 41), (999,) * 6],
        strict=True,
    ):
        folder = request.folder / month
        folder.mkdir(parents=True)
        # 품질표가 있으면 Parquet 본문을 읽지 않아야 한다.
        for name in ("features.parquet", "targets.parquet"):
            (folder / name).write_bytes(b"abcd")
        header = {
            "dataset_id": month,
            "quality_file": "quality.json",
            "feature_groups": ["month", "season", "weekend"],
            "target_basis": WEIGHTED,
        }
        (folder / "manifest.json").write_text(json.dumps(header))
        quality = {
            "dataset_id": month,
            "key_check": "passed",
            "matched_target_rows": 1000,
            "stations": 10,
            "missing_feature_days": [],
            "missing_target_days": [],
            "feature_missing": {
                c: {"count": 0, "pct": 0}
                for c in (
                    "model_station_id",
                    "snapshot_month",
                    "weekday",
                    "slot_10min",
                    "month_of_year",
                    "season",
                    "is_weekend",
                )
            },
            "target_coverage": {
                c: {"count": n, "pct": n / 10}
                for c, n in zip(request.horizon.target_columns, counts, strict=True)
            },
        }
        (folder / "quality.json").write_text(json.dumps(quality))
    return request


@pytest.mark.parametrize(
    "algorithm", ["lightgbm", "random_forest", "catboost", "xgboost"]
)
def test_largest_target_and_feature_variant_not_total(inputs, algorithm):
    item = resources.estimate(replace(inputs, algorithm=algorithm))
    assert (item.rows, item.columns) == (100, 5)
    assert item.matrix == 100 * (5 * 4 + (8 if algorithm == "random_forest" else 4) + 4)
    assert item.scratch == 8 + (
        item.matrix if algorithm in ("lightgbm", "random_forest") else 0
    )
    assert resources.estimate(replace(inputs, variants=(None,))).columns == 6
    assert resources.estimate(replace(inputs, variants=((),))).columns == 3


def test_risk_and_unavailable_inputs_are_not_silent_underestimates(inputs, monkeypatch):
    monkeypatch.setattr(
        resources.psutil, "virtual_memory", lambda: SimpleNamespace(available=2000)
    )
    monkeypatch.setattr(resources, "disk_usage", lambda _: SimpleNamespace(free=9))
    status = resources.resource_summary(inputs)
    assert "RAM 부족 위험" in status and "임시 디스크 부족 위험" in status
    folder = inputs.folder / "2025-06"
    (folder / "quality.json").write_text("{}")
    assert "예상량 확인 불가" in resources.resource_summary(inputs)
    (folder / "targets.parquet").unlink()
    assert "월별 파일" in resources.resource_summary(inputs)


@pytest.mark.parametrize(
    ("multiplier", "expected"), [(1, "부족 위험"), (2, "여유 주의"), (3, None)]
)
def test_ram_warning_boundaries(inputs, monkeypatch, multiplier, expected):
    available = multiplier * resources.estimate(inputs).matrix
    monkeypatch.setattr(
        resources.psutil, "virtual_memory", lambda: SimpleNamespace(available=available)
    )
    summary = resources.resource_summary(inputs)
    if expected:
        assert f"RAM {expected}" in summary
    else:
        assert "RAM 부족" not in summary and "RAM 여유" not in summary


def test_only_similar_completed_catboost_workers_count(inputs):
    folder = inputs.models / ".catboost"
    folder.mkdir(parents=True)
    samples = []
    for rows, width, peak in [
        (100, 5, 4000),
        (100, 4, 8000),
        (300, 5, 9000),
        (100, 5, None),
    ]:
        samples.append(
            {
                "stage": "prepare",
                "target": "rental_0_30",
                "rows": rows,
                "features": width,
            }
        )
        if peak:
            samples.append(
                {
                    "stage": "worker_exited",
                    "target": "rental_0_30",
                    "worker_peak_sample_bytes": peak,
                }
            )
    (folder / "run-1.jsonl").write_text("\n".join(map(json.dumps, samples)))
    assert (
        resources.estimate(replace(inputs, algorithm="catboost")).previous_peak == 4000
    )
    assert resources.estimate(inputs).previous_peak is None


def test_dashboard_updates_and_hides_estimate(dashboard_page):
    async def check():
        async with user_simulation(dashboard_page) as user:
            await select_months(user)
            await user.should_see("행 수 상한", retries=50)
            await user.should_see("가용 RAM")
            user.find(marker="algorithm-catboost").click()
            await user.should_see("한 모델의 전체 Pool", retries=50)
            user.find(marker="training-memory-estimate-refresh").click()
            await user.should_see("최대 입력 환산", retries=50)
            user.find(kind=ui.checkbox, content="2024-01").click()
            await user.should_not_see("최대 입력 환산")

    asyncio.run(check())


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_workflow_preview_before_generation(tmp_path, monkeypatch, region):
    page, _ = page_for(tmp_path, monkeypatch, region)

    async def check():
        async with user_simulation(page) as user:
            await configure(user)
            user.find(marker="workflow-preview").click()
            await user.should_see("월별 파일이 모두 준비되면", retries=50)
            assert field(user, "enqueue").enabled
            with user:
                field(user, "vary-features").set_value(["season"])
            await user.should_not_see("월별 파일이 모두 준비되면")

    asyncio.run(check())
