"""분리 API의 모델 C 배치 추론. 모든 판본은 같은 순서로 6개 구간 값을 반환한다."""

from collections.abc import Callable
from datetime import datetime, timedelta
from threading import Lock
from typing import Protocol

import numpy as np
import pyarrow as pa

from ai_backend.api.independent_input import LEAD
from ai_backend.training.prediction_horizons import PredictionHorizon

from .artifacts import Component
from .features import _encode
from .stations import station_number

TARGETS = PredictionHorizon(120).targets
type ReadFile = Callable[[str, int], bytes]


class BatchPredictor(Protocol):
    def predict(self, data: np.ndarray, indices: list[int]) -> np.ndarray:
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

    def predict(self, data, indices):
        with self.lock:
            return np.column_stack(
                [m.predict(data, num_threads=1) for m in self.models]
            )


def encode_static(table, manifest, dynamic):
    """공개 가능한 원본 값만 받아 학습 범주 사전으로 한 번 인코딩한다."""
    metadata = table.schema.metadata or {}
    if (
        metadata.get(b"region") != manifest["region"].encode()
        or metadata.get(b"run_id") != manifest["run_id"].encode()
        or metadata.get(b"local_only") != b"false"
        or not table.num_rows
    ):
        raise ValueError(
            "실시간 피처의 지역·학습 실행 ID·공유 범위·행 수를 확인하세요."
        )
    static = set(manifest["feature_columns"]) - dynamic.selected.keys()
    keys = {"sourceStationId", "predictionAt", "availableAt"}
    if dynamic.history is not None:
        keys.add("usageHistory")
    if (
        set(table.column_names) != keys | static
        or len(set(table.column_names)) != table.num_columns
    ):
        raise ValueError("실시간 피처는 식별 열과 필요한 정적 열만 포함해야 합니다.")
    encoded = {}
    for name in static:
        values = table[name].to_pylist()
        if name == "station_no":
            # 조회 키만 기준판 형식으로 비교하고 학습 범주에는 원본 번호를 쓴다.
            for key, raw in zip(
                table["sourceStationId"].to_pylist(), values, strict=True
            ):
                number = station_number(manifest["region"], raw)
                if number is None or number != key:
                    raise ValueError(
                        "모델 C의 sourceStationId와 station_no가 일치하지 않습니다."
                    )
        encoded[name] = _encode(name, values, manifest)
    return encoded


def row_index(table, sources=None):
    """게시 전과 서버 로딩 시 같은 시각 경계·키 검사를 적용한다."""
    result = {}
    for i, (key, at, observed) in enumerate(
        zip(
            table["sourceStationId"].to_pylist(),
            table["predictionAt"].to_pylist(),
            table["availableAt"].to_pylist(),
            strict=True,
        )
    ):
        if (
            not isinstance(key, str)
            or not key.strip()
            or (sources is not None and key not in sources)
            or not isinstance(at, datetime)
            or at.utcoffset() != timedelta(hours=9)
            or at.minute % 10
            or at.second
            or at.microsecond
            or not isinstance(observed, datetime)
            or observed.utcoffset() is None
            or observed >= at - LEAD
        ):
            raise ValueError("모델 C 입력의 마감 또는 대여소·시각 키 오류입니다.")
        items = result.setdefault(at, {})
        if key in items:
            raise ValueError("모델 C의 대여소·시각 키가 중복되었습니다.")
        items[key] = i
    if not result:
        raise ValueError("모델 C 피처가 없습니다.")
    return result


class LiveModel:
    """학습·재검증과 동일한 알고리즘별 변환기로 여섯 타깃을 처리한다."""

    def __init__(self, component: Component, table, dynamic):
        self.component = component
        self.columns = component.manifest["feature_columns"]
        self.static = encode_static(table, component.manifest, dynamic)

    def predict(self, data, indices):
        take = pa.array(indices, type=pa.int64())
        arrays = [
            self.static[name].take(take)
            if name in self.static
            else _encode(name, data[:, col], self.component.manifest)
            for col, name in enumerate(self.columns)
        ]
        batch = pa.record_batch(arrays, names=self.columns)
        with self.component.predict_lock:
            result = self.component.scorer.predict(batch)
        if result.keys() != set(TARGETS):
            raise ValueError("모델 C의 여섯 타깃이 필요합니다.")
        return np.stack([result[target] for target in TARGETS], axis=1)
