"""분리 API의 모델 C 배치 추론. 모든 판본은 같은 순서로 6개 구간 값을 반환한다."""

from collections.abc import Callable
from threading import Lock
from typing import Protocol

import numpy as np
import pyarrow as pa

from ai_backend.training.prediction_horizons import PredictionHorizon

from .artifacts import Component

TARGETS = PredictionHorizon(120).targets
type ReadFile = Callable[[str, int], bytes]


class BatchPredictor(Protocol):
    def predict(self, data: np.ndarray) -> np.ndarray:
        """학습 열 순서의 입력을 받아 [대여소 수, 6] 행렬을 반환한다."""
        ...


class EncodedLightGBM:
    """기존 v1·v2 패키지의 수치 인코딩과 파일명을 유지한다."""

    def __init__(self, read: ReadFile, columns: list[str]):
        from lightgbm import Booster

        self.models = []
        self.lock = Lock()
        for target in TARGETS:
            raw = read(target + ".txt", 128 * 1024**2)
            model = Booster(model_str=raw.decode())
            if model.feature_name() != columns or model.num_model_per_iteration() != 1:
                raise ValueError("모델 C의 열 순서 또는 출력 수가 다릅니다.")
            self.models.append(model)

    def predict(self, data):
        with self.lock:
            return np.column_stack(
                [m.predict(data, num_threads=1) for m in self.models]
            )


class LiveModel:
    """학습·재검증과 동일한 알고리즘별 변환기로 여섯 타깃을 처리한다."""

    def __init__(self, component: Component):
        self.component = component
        self.columns = component.manifest["feature_columns"]

    def predict(self, data):
        batch = pa.record_batch([pa.array(col) for col in data.T], names=self.columns)
        with self.component.predict_lock:
            result = self.component.scorer.predict(batch)
        if result.keys() != set(TARGETS):
            raise ValueError("모델 C의 여섯 타깃이 필요합니다.")
        return np.stack([result[target] for target in TARGETS], axis=1)
