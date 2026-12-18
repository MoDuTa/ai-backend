"""새 화면의 초기 선택은 기존 모델과 요청의 저장 형식과 별도로 관리한다."""

from ai_backend.training.prediction_horizons import (
    SUPPORTED_HORIZONS,
    PredictionHorizon,
)

DEFAULT_UI_MINUTES = 120


def horizon_options() -> dict[int, str]:
    return {
        n: f"{n}분 · 모델 {PredictionHorizon(n).model_count}개"
        for n in SUPPORTED_HORIZONS
    }
