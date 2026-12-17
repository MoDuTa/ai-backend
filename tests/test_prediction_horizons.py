"""구간 정의와 월별 준비, 모델 반복 및 진행률이 같은 순서를 사용하는지 검증한다."""

import json
from datetime import datetime, timedelta

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ai_backend.features.registry import GROUP_OUTPUT_COLUMNS
from ai_backend.preprocessing import daejeon_targets
from ai_backend.training.build_targets import RECORDED_TARGET_BASIS
from ai_backend.training.catboost_checkpoints import catboost_checkpoints
from ai_backend.training.model_c_data import TARGETS
from ai_backend.training.model_c_preparation import prepare_model_c_data
from ai_backend.training.prediction_horizons import DEFAULT_HORIZON, PredictionHorizon
from ai_backend.training.train_model_c import MODEL_LABELS, fit_model_c, score_model_c

EXPECTED = (
    "rental_0_30",
    "return_0_30",
    "rental_30_60",
    "return_30_60",
    "rental_60_90",
    "return_60_90",
    "rental_90_120",
    "return_90_120",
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


@pytest.mark.parametrize("minutes", [-30, 0, 45, 150, True, 60.0, "60", None])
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


@pytest.mark.parametrize(
    ("minutes", "count", "rows"), [(30, 2, 16), (60, 4, 13), (90, 6, 10), (120, 8, 7)]
)
def test_prepare_and_fit_only_selected_intervals(tmp_path, minutes, count, rows):
    with prepare(tmp_path, minutes) as data:
        expected = EXPECTED[:count]
        assert data.horizon.targets == expected
        assert data.horizon.model_count == count
        assert (
            data.training_rows == data.validation_rows == dict.fromkeys(expected, rows)
        )
        events = []
        models = fit_model_c(data, rounds=1, threads=1, report=events.append)
        assert tuple(models) == expected
        assert [event.fraction for event in events] == pytest.approx(
            [value for i in range(count) for value in (i / count, (i + 1) / count)]
        )
        assert f"{minutes - 30}~{minutes}분 반납" in events[-1].message
        if minutes != 60:
            with pytest.raises(ValueError, match="성능 평가"):
                score_model_c(data, models, threads=1)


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

        marker = extended.folder / "return_90_120.tmp"
        marker.touch()
        monkeypatch.setattr(extended, "restore", lambda target: object())
        events = []
        restored = fit_model_c(
            data, algorithm="catboost", report=events.append, checkpoints=extended
        )
        assert tuple(restored) == EXPECTED
        assert [event.fitted for event in events] == list(range(1, 9))
        assert [event.fraction for event in events] == [i / 8 for i in range(1, 9)]
    assert not marker.exists()
