"""학습 진단의 표본, 설정 복사와 웹 표시 회귀 검사."""

import asyncio
from types import SimpleNamespace

import duckdb
import numpy as np
import pytest
from nicegui import ui
from nicegui.testing.user_simulation import user_simulation

from ai_backend.training.inventory_benchmarks import InventoryScores
from ai_backend.training.model_diagnostics import SAMPLE_ROWS, importance, sample_split
from ai_backend.training.prediction_horizons import PredictionHorizon
from ai_backend.training.training_settings import resolve_training_settings
from ai_backend.ui.model_diagnostics import (
    advice,
    parameter_panel,
    segment_panel,
    settings_panel,
    training_panel,
)
from ai_backend.ui.training_settings_state import TrainingSettingsState


def model(algorithm="lightgbm", rounds=5):
    return SimpleNamespace(
        algorithm=algorithm,
        version="run-A",
        profile="features-base",
        horizon=PredictionHorizon(120),
        columns=("station_no",),
        validation_months=("2025-02",),
        tuning_validation_months=("2025-01",),
        manifest={
            "training_settings": resolve_training_settings(algorithm, rounds=rounds),
            "local_only": True,
        },
    )


@pytest.mark.parametrize(
    "algorithm", ["lightgbm", "catboost", "xgboost", "random_forest"]
)
def test_copy_settings_is_editable_but_retains_excluded_periods(algorithm):
    item = model(algorithm)
    state = TrainingSettingsState()
    state.load_model(item)
    assert state.mode == "custom"
    assert state.resolved() == item.manifest["training_settings"]
    assert state.copied_model.version == "run-A"
    assert state.copied_model.validation_months == ("2025-01", "2025-02")
    assert state.copied_model.local_only is True
    assert state.copied_model.training_features is None
    assert state.tab_snapshot()["reload_model"]
    assert state.tab_snapshot()["mode"] == "default"
    state.set_value("rounds", 7)
    assert item.manifest["training_settings"]["rounds"] == 5
    assert state.resolved()["rounds"] == 7
    state.reset()
    assert state.copied_model is None
    item.manifest["training_settings"] = {"rounds": 8}
    with pytest.raises(ValueError):
        state.load_model(item)


@pytest.mark.parametrize(
    "profile, metadata, expected",
    [
        ("features-base", {"tuning_origin": {"local_only": True}}, True),
        (
            "features-base",
            {"local_only": False, "feature_columns": ["elevation_m"]},
            True,
        ),
        ("features-elevation", {}, True),
        ("features-srtm_elevation", {"feature_columns": ["srtm_elevation_m"]}, False),
    ],
)
def test_copy_settings_preserves_source_restrictions(profile, metadata, expected):
    item = model()
    item.profile = profile
    item.manifest.pop("local_only")
    item.manifest.update(metadata)
    state = TrainingSettingsState()
    state.load_model(item)
    state.set_value("rounds", 7)
    assert state.copied_model.local_only is expected


def test_sample_is_repeatable_and_balanced_per_month(tmp_path):
    with duckdb.connect() as db:
        paths = []
        for month in (1, 2):
            path = tmp_path / f"{month}.parquet"
            db.sql(
                f"SELECT i station_no, {month} prediction_at_kst FROM range(5000) t(i)"
            ).write_parquet(str(path))
            paths.append(str(path))
        rows = sample_split(db, paths)
        assert rows.num_rows == SAMPLE_ROWS
        assert rows.column("prediction_at_kst").to_pylist().count(2) == SAMPLE_ROWS // 2
        assert rows.equals(sample_split(db, paths))


def test_top20_uses_all_features_for_denominator():
    forest = SimpleNamespace(estimators_=[1, 2], feature_importances_=np.arange(24))
    rounds, method, weights = importance(
        forest, "random_forest", tuple(map(str, range(24))), 1
    )
    assert (rounds, method) == (2, "impurity_decrease")
    assert list(weights) == list(map(str, range(23, 3, -1)))
    assert weights["23"] == pytest.approx(2300 / sum(range(24)))
    forest.feature_importances_ = np.zeros(24)
    assert not importance(forest, "random_forest", range(24), 1)[2]


def test_segments_keep_all_observations_without_historical_baseline():
    scores = InventoryScores()
    part = InventoryScores()
    part.add(
        np.zeros(8),
        np.ones(8),
        np.arange(8),
        np.full(8, np.nan),
        np.array([0, 0, 1, 1, 2, 2, 3, 3]),
        np.array([0, np.nan, 10, 11, 20, 21, 30, 31]),
    )
    scores.merge(part)
    assert {k: v.samples for k, v in scores.by_capacity.items()} == {
        "unknown": 2,
        "1-10": 1,
        "11-20": 2,
        "21-30": 2,
        "31+": 1,
    }
    assert scores.by_hour[0].report()["bias"] == -0.5
    assert scores.by_capacity["31+"].report()["mae"] == 6
    assert sum(v.samples for v in scores.by_hour.values()) == scores.model.samples == 8


def test_refit_rounds_in_model_detail_and_compare():
    first, second = model(rounds=300), model(rounds=7)
    best = {target: 80 + i for i, target in enumerate(first.horizon.targets)}
    first.manifest["best_rounds_by_target"] = best

    def page():
        settings_panel(first, None)
        settings_panel(second, None)
        parameter_panel(
            {"a": {}, "b": {}}, {"a": "A", "b": "B"}, {"a": first, "b": second}
        )

    async def interact():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("탐색 상한 · 300회")
            await user.should_see("학습 반복 · 7회")
            [table] = user.find(kind=ui.table).elements
            assert {"name": "● 탐색 상한", "run1": "300", "run2": "—"} in table.rows
            assert {"name": "● 반복", "run1": "—", "run2": "7"} in table.rows
            for target, count in best.items():
                name = f"최종 학습 · {first.horizon.model_labels[target]}"
                await user.should_see(f"{name} · {count}회")
                assert {
                    "name": f"● {name}",
                    "run1": str(count),
                    "run2": "—",
                } in table.rows

    asyncio.run(interact())


def test_diagnostics_in_model_detail_and_compare():
    first, second = model(), model(rounds=7)
    first.manifest["training_telemetry"] = {
        "version": 1,
        "stages": [
            {"stage": key, "seconds": 1.25, "peak_rss_bytes": 2**30}
            for key in ("prepare", *first.horizon.targets, "score", "verify")
        ],
    }
    points = [
        {"round": 1, "train": 2, "validation": 2},
        {"round": 5, "train": 1, "validation": 3},
    ]
    assert "표본" in advice(points, 29, 50)
    assert "과적합" in advice(points, 50, 50)
    target = first.horizon.targets[-1]
    report = {
        "training_diagnostics": {
            target: {
                "curve": points,
                "train_n": 50,
                "validation_n": 50,
                "importance": {"station_no": 100},
                "method": "gain",
            }
        },
        "inventory_breakdown": {
            "120": {"hour": {"7": {"samples": 50, "mae": 1, "rmse": 1, "bias": 0}}}
        },
    }
    copied = []

    def page():
        settings_panel(first, copied.append)
        training_panel(first, report)
        parameter_panel(
            {"a": report, "b": report}, {"a": "A", "b": "B"}, {"a": first, "b": second}
        )
        segment_panel(report)
        training_panel(second, {})

    async def interact():
        async with user_simulation(page) as user:
            await user.open("/")
            for title in (
                "저장된 학습 설정",
                "학습 시간과 자원 사용량",
                "학습·검증 오차와 피처 중요도",
                "모델별 파라미터 비교",
                "시간대·대여소 규모별 재고 오차",
            ):
                [box] = user.find(kind=ui.expansion, content=title).elements
                with user:
                    box.set_value(True)
            user.find(marker="reuse-model-settings").click()
            assert copied == [first]
            assert len(user.find(kind=ui.echart).elements) == 3
            rows = [
                r for table in user.find(kind=ui.table).elements for r in table.rows
            ]
            assert any(r.get("name") == "07시" for r in rows)
            assert any(r.get("관측 최대 RSS") == "1.00 GiB" for r in rows)
            assert {"name": "● 반복", "run1": "5", "run2": "7"} in rows

    asyncio.run(interact())
