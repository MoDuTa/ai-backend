"""구간 정의와 월별 준비, 모델 반복 및 진행률이 같은 순서를 사용하는지 검증한다."""

import json
from datetime import datetime, timedelta
from hashlib import sha256

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ai_backend.features.registry import GROUP_OUTPUT_COLUMNS
from ai_backend.preprocessing import daejeon_targets
from ai_backend.training.build_targets import RECORDED_TARGET_BASIS
from ai_backend.training.catboost_checkpoints import catboost_checkpoints
from ai_backend.training.model_artifacts import ModelArtifacts
from ai_backend.training.model_c_data import TARGETS
from ai_backend.training.model_c_preparation import prepare_model_c_data
from ai_backend.training.prediction_horizons import DEFAULT_HORIZON, PredictionHorizon
from ai_backend.training.train_model_c import MODEL_LABELS, fit_model_c, score_model_c

EXPECTED = (
    "rental_0_30",
    "return_0_30",
    "rental_30_60",
    "return_30_60",
    "rental_60_120",
    "return_60_120",
)


def test_default_matches_legacy_datasets_and_labels():
    assert DEFAULT_HORIZON.max_minutes == 60
    assert TARGETS == EXPECTED[:4]
    assert MODEL_LABELS == dict(
        zip(
            TARGETS,
            ("0~30분 대여", "0~30분 반납", "30~60분 대여", "30~60분 반납"),
            strict=True,
        )
    )
    assert (
        DEFAULT_HORIZON.target_columns
        == GROUP_OUTPUT_COLUMNS["rentals"]
        == daejeon_targets.TARGETS
    )


@pytest.mark.parametrize("minutes", [-30, 0, 45, 90, 150, True, 60.0, "60", None])
def test_reject_invalid_horizon(minutes):
    with pytest.raises(ValueError, match="최대 예측 시간"):
        PredictionHorizon(minutes)


def make_month(root, last_day, targets):
    month = last_day.strftime("%Y-%m")
    folder = root / "features-base" / month
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_text(
        json.dumps({"target_basis": RECORDED_TARGET_BASIS}), encoding="utf-8"
    )
    # 마지막 3시간. 종료 시각이 자정과 정확히 일치하는 행까지 학습할 수 있다.
    keys = {
        "station_no": ["1"] * 18,
        "prediction_at_kst": [last_day + timedelta(minutes=10 * i) for i in range(18)],
    }
    features, labels = folder / "features.parquet", folder / "targets.parquet"
    pq.write_table(pa.table({**keys, "slot_10min": range(126, 144)}), features)
    pq.write_table(
        pa.table({**keys, **{f"target_{t}": range(18) for t in targets}}), labels
    )
    return features, labels


def prepare(root, minutes, targets=EXPECTED):
    sources = {
        "2024-01": make_month(root, datetime(2024, 1, 31, 21), targets),
        "2024-02": make_month(root, datetime(2024, 2, 29, 21), targets),
    }
    return prepare_model_c_data(
        root,
        "features-base",
        sources,
        ("2024-01",),
        ("2024-02",),
        threads=1,
        horizon=PredictionHorizon(minutes),
    )


@pytest.mark.parametrize(("minutes", "count"), [(30, 2), (60, 4), (120, 6)])
def test_prepare_and_fit_only_selected_intervals(tmp_path, minutes, count):
    with prepare(tmp_path, minutes) as data:
        expected = EXPECTED[:count]
        assert data.horizon.targets == expected
        assert data.horizon.model_count == count
        # 각 구간은 23:30, 23:00, 22:00까지 독립적으로 유효하다.
        counts = (16, 16, 13, 13, 7, 7)[:count]
        assert (
            data.training_rows
            == data.validation_rows
            == dict(zip(expected, counts, strict=True))
        )
        events = []
        artifacts = ModelArtifacts(
            tmp_path, {"run_id": "test", "algorithm": "lightgbm"}, data.horizon
        )
        models = fit_model_c(
            data, rounds=1, threads=1, report=events.append, on_model=artifacts.save
        )
        manifest = artifacts.verified_manifest()
        assert {event.max_minutes for event in events} == {minutes}
        assert manifest["max_minutes"] == minutes
        assert tuple(manifest["models"]) == expected
        assert tuple(models) == expected
        assert [event.fraction for event in events] == pytest.approx(
            [value for i in range(count) for value in (i / count, (i + 1) / count)]
        )
        assert data.horizon.model_labels[expected[-1]] in events[-1].message
        scores = score_model_c(data, models, threads=1)
        assert set(scores["overall"]) == set(data.horizon.metric_keys)
        assert scores["overall"][f"return_0_{minutes}"]["samples"] == counts[-1]


def test_extended_fit_rejects_incomplete_legacy_targets(tmp_path):
    with (
        pytest.raises(ValueError, match="정답 열"),
        prepare(tmp_path, 120, EXPECTED[:4]),
    ):
        pytest.fail("60분 학습셋으로 120분 학습을 시작했습니다.")


def test_checkpoint_scope_and_progress_follow_horizon(tmp_path, monkeypatch):
    with (
        prepare(tmp_path, 120) as data,
        catboost_checkpoints(tmp_path, "legacy", {}) as legacy,
        catboost_checkpoints(
            tmp_path, "extended", {}, horizon=data.horizon
        ) as extended,
    ):
        assert legacy.folder != extended.folder
        with pytest.raises(ValueError, match="예측 구간"):
            fit_model_c(
                data, algorithm="catboost", report=lambda _: None, checkpoints=legacy
            )

        marker = extended.folder / "return_60_120.tmp"
        marker.touch()
        monkeypatch.setattr(extended, "restore", lambda target: object())
        events = []
        restored = fit_model_c(
            data, algorithm="catboost", report=events.append, checkpoints=extended
        )
        assert tuple(restored) == EXPECTED
        assert {event.max_minutes for event in events} == {120}
        assert [event.fitted for event in events] == list(range(1, 7))
        assert [event.fraction for event in events] == [i / 6 for i in range(1, 7)]
    assert not marker.exists()


def test_boundary_follows_consecutive_selected_months_within_each_split(tmp_path):
    # 연말은 학습 기간 안쪽, 2월은 미선택, 4월은 검증 시작이다.
    months = {
        "2023-12": datetime(2023, 12, 31, 21),
        "2024-01": datetime(2024, 1, 31, 21),
        "2024-03": datetime(2024, 3, 31, 21),
        "2024-04": datetime(2024, 4, 30, 21),
        "2024-05": datetime(2024, 5, 31, 21),
    }
    sources = {m: make_month(tmp_path, at, EXPECTED) for m, at in months.items()}
    horizon = PredictionHorizon(120)
    with prepare_model_c_data(
        tmp_path,
        "features-base",
        sources,
        ("2023-12", "2024-01", "2024-03"),
        ("2024-04", "2024-05"),
        threads=1,
        horizon=horizon,
    ) as data:
        for month in ("2023-12", "2024-04"):
            # 같은 분할의 다음 달 자료는 23:50에도 사용한다.
            rows = pq.read_table(data.staged[month]).to_pylist()
            assert len(rows) == 18
            assert all(row["target_return_60_120"] is not None for row in rows)
        for month in ("2024-01", "2024-03", "2024-05"):
            rows = {
                r["prediction_at_kst"].strftime("%H:%M"): r
                for r in pq.read_table(data.staged[month]).to_pylist()
            }
            # 자정과 끝 시각이 같으면 포함하고 10분 늦으면 해당 구간부터 제외한다.
            for time, valid, value in (
                ("22:00", 6, 6),
                ("22:10", 4, 7),
                ("22:30", 4, 9),
                ("22:40", 4, 10),
                ("23:00", 4, 12),
                ("23:10", 2, 13),
                ("23:30", 2, 15),
            ):
                assert [rows[time][col] for col in horizon.target_columns] == [
                    value
                ] * valid + [None] * (6 - valid)
            assert "23:40" not in rows and "23:50" not in rows


def test_mask_retains_observed_zero_and_drops_rows_without_any_remaining_label(
    tmp_path,
):
    sources = {
        "2024-01": make_month(tmp_path, datetime(2024, 1, 31, 21), EXPECTED),
        "2024-02": make_month(tmp_path, datetime(2024, 2, 29, 21), EXPECTED),
    }
    path = sources["2024-02"][1]
    original = pq.read_table(path).to_pydict()
    # 23:10에는 유효한 반납 0건, 23:20에는 경계 밖 정답만 있다.
    original["target_rental_0_30"][13:15] = [None, None]
    original["target_return_0_30"][13:15] = [0, None]
    pq.write_table(pa.table(original), path)
    with prepare_model_c_data(
        tmp_path,
        "features-base",
        sources,
        ("2024-01",),
        ("2024-02",),
        threads=1,
        horizon=PredictionHorizon(120),
    ) as data:
        rows = {
            row["prediction_at_kst"]: row
            for row in pq.read_table(data.staged["2024-02"]).to_pylist()
        }
        row = rows[datetime(2024, 2, 29, 23, 10)]
        assert row["target_rental_0_30"] is None
        assert row["target_return_0_30"] == 0
        assert datetime(2024, 2, 29, 23, 20) not in rows
        assert data.validation_rows["rental_0_30"] == 14
        assert data.validation_rows["return_0_30"] == 15
    assert pq.read_table(path).to_pydict() == original


@pytest.mark.parametrize("minutes", [60, 120])
def test_checkpoints_from_whole_row_filter_are_not_restored(tmp_path, minutes):
    horizon = PredictionHorizon(minutes)
    identity = {"profile": "features-base"}
    prior = [1, identity] if minutes == 60 else [2, identity, horizon.targets]
    old_key = sha256(json.dumps(prior, sort_keys=True).encode()).hexdigest()
    with catboost_checkpoints(
        tmp_path, "changed", identity, horizon=horizon
    ) as current:
        assert current.folder.name != old_key
        saved = current.folder
    with catboost_checkpoints(tmp_path, "retry", identity, horizon=horizon) as retry:
        assert retry.folder == saved


def test_two_hour_inventory_and_flow_errors_are_row_sums(tmp_path):
    from ai_backend.training.model_c_metrics import ScoringFeatures, evaluate_months

    with prepare(tmp_path, 120) as data:
        folder = tmp_path / "stock"
        folder.mkdir()
        pq.write_table(
            pa.table(
                {
                    "station_no": ["1"] * 3,
                    "observed_at_kst": [datetime(2024, 2, 29, h) for h in (21, 22, 23)],
                    "stock_count": [7, 8, 10],
                }
            ),
            folder / "2024-02.parquet",
        )

        def predict(batch):
            actual = batch.column(0).to_numpy() - 126
            return {
                k: actual
                + actual * (1 if i // 2 % 2 == 0 else -1) / 2
                + (1 if k.startswith("return") else 0)
                for i, k in enumerate(EXPECTED)
            }

        scores = evaluate_months(
            data.db,
            data.validation_features,
            data.staged,
            ("2024-02",),
            ScoringFeatures("x.slot_10min", "", 1, predict),
            folder,
            horizon=data.horizon,
        )
        overall = scores["overall"]
        assert overall["rental_0_120"]["mae"] == 1.5
        assert "rental_0_90" not in overall
        assert overall["inventory_60"]["samples"] == 2
        assert overall["inventory_120"]["samples"] == 1
        assert overall["inventory_120"]["mae"] == 0
        assert scores["inventory_comparison_120"]["overall"]["candidate_samples"] == 1


def test_six_models_have_a_distinct_dataset_directory(tmp_path):
    assert PredictionHorizon(120).intervals == ((0, 30), (30, 60), (60, 120))
    assert PredictionHorizon(120).dataset_root(tmp_path) == tmp_path / "horizon-120m-v2"
    assert DEFAULT_HORIZON.dataset_root(tmp_path) == tmp_path
    assert PredictionHorizon(30).dataset_root(tmp_path) == tmp_path / "horizon-30m"


def test_old_eight_model_layout_cannot_be_used_for_the_new_hour(tmp_path):
    from ai_backend.training.model_catalog import read_report

    old = (
        *EXPECTED[:4],
        "rental_60_90",
        "return_60_90",
        "rental_90_120",
        "return_90_120",
    )
    with (
        pytest.raises(ValueError, match="정답 열"),
        prepare(tmp_path / "old", 120, old),
    ):
        pytest.fail("구버전 120분 정답으로 학습을 시작했습니다.")
    with (
        prepare(tmp_path / "new", 120) as data,
        pytest.raises(ValueError, match="예측 구간"),
    ):
        score_model_c(data, dict.fromkeys(old), threads=1)
    path = tmp_path / "metrics.json"
    path.write_text(
        json.dumps(
            {
                "max_minutes": 120,
                "overall": {key: {"samples": 5, "mae": 1} for key in old},
                "monthly": {},
            }
        )
    )
    assert read_report(path, "features-base") is None
