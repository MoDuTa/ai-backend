"""Train and score Model C with scikit-learn's CPU Random Forest."""

from collections.abc import Callable
from copy import copy
from math import ceil

import numpy as np
import pyarrow as pa
from sklearn.ensemble import RandomForestRegressor

from ai_backend.training.model_c_metrics import ScoringFeatures, feature_batch
from ai_backend.training.target_data import TargetData


def fit_random_forest_regressor(
    data: TargetData,
    target: str,
    rounds: int,
    engine_params: dict,
    on_iteration: Callable[[int], None],
) -> RandomForestRegressor:
    # 공통 설정은 네 타깃이 공유하므로 원본에서 objective를 제거하지 않는다.
    params = engine_params.copy()
    params["criterion"] = params.pop("objective")
    model = RandomForestRegressor(warm_start=True, **params)
    # sklearn이 내부에서 요구하는 float64 정답을 미리 만들어 전체 복사를 피한다.
    # 문자열은 학습 월의 정수 코드로 변환되며 미등록 값과 결측은 NaN으로 전달된다.
    with data.weighted_matrix(target, label_dtype=np.float64) as (matrix, labels, weights):
        # 트리를 추가할 때 기존 트리를 유지한다. 전체 입력 재검사는 최대 10회로 제한한다.
        step = max(10, ceil(rounds / 10))
        for start in range(0, rounds, step):
            trees = min(start + step, rounds)
            model.set_params(n_estimators=trees)
            model.fit(matrix, labels, sample_weight=weights)
            on_iteration(trees)
    return model.set_params(warm_start=False)


def random_forest_scoring(
    fields: str,
    joins: str,
    count: int,
    models: dict[str, RandomForestRegressor],
    threads: int,
    *,
    tree_limit: int = 0,
) -> ScoringFeatures:
    # 예측 스레드 설정만 분리하고 학습된 트리는 공유한다.
    predictors = {}
    for target, model in models.items():
        if model.n_features_in_ != count:
            raise ValueError("Random Forest 모델의 입력 피처 수가 일치하지 않습니다.")
        predictors[target] = copy(model).set_params(n_jobs=threads)
        if tree_limit:
            predictors[target].estimators_ = model.estimators_[:tree_limit]

    def predict(batch: pa.RecordBatch) -> dict[str, np.ndarray]:
        matrix = feature_batch(batch, count)
        return {key: model.predict(matrix) for key, model in predictors.items()}

    return ScoringFeatures(fields, joins, count, predict)
