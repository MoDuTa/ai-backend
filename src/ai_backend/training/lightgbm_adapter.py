"""LightGBM 회귀 모델 한 개를 디스크 메모리맵에서 학습한다."""

from collections.abc import Callable

import lightgbm as lgb

from ai_backend.training.target_data import TargetData


def fit_lightgbm_regressor(
    data: TargetData,
    target: str,
    rounds: int,
    engine_params: dict,
    on_iteration: Callable[[int], None],
) -> lgb.Booster:
    with data.weighted_matrix(target) as (matrix, labels, weights):
        # Dataset 생성은 지연될 수 있으므로 구성 비용까지 fit으로 측정한다.
        return lgb.train(
            engine_params,
            lgb.Dataset(
                matrix,
                label=labels,
                weight=weights,
                feature_name=list(data.columns),
                categorical_feature=data.categorical,
            ),
            num_boost_round=rounds,
            callbacks=[lambda env: on_iteration(env.iteration + 1)],
        )
