"""LightGBM 회귀 모델 한 개를 디스크 메모리맵에서 학습한다."""

from collections.abc import Callable
from time import monotonic

import lightgbm as lgb

from ai_backend.training.lightgbm_early_stopping import EarlyStopping, EarlyStoppingSpec
from ai_backend.training.target_data import TargetData
from ai_backend.training.tuning_monitor import TuningMonitor

# 학습 월 순서와 월별 (station_no, prediction_at_kst) 정렬 규칙이 바뀌면 갱신한다.
LIGHTGBM_TRAINING_ORDER_VERSION = "month-station-time-v1"


def fit_lightgbm_regressor(
    data: TargetData,
    target: str,
    rounds: int,
    engine_params: dict,
    on_iteration: Callable[[int], None],
    *,
    monitor: TuningMonitor | None = None,
    early_stopping: EarlyStoppingSpec | None = None,
    on_best_round: Callable[[int], None] | None = None,
) -> lgb.Booster:
    if early_stopping is not None and monitor is None:
        raise ValueError("조기 종료에는 검증 표본이 필요합니다.")
    with data.weighted_matrix(target, stable_order=True) as (matrix, labels, weights):
        # Dataset 생성은 지연될 수 있으므로 구성 비용까지 fit으로 측정한다.
        training = lgb.Dataset(
            matrix,
            label=labels,
            weight=weights,
            feature_name=list(data.columns),
            categorical_feature=data.categorical,
        )
        if early_stopping is None:
            return lgb.train(
                engine_params,
                training,
                num_boost_round=rounds,
                callbacks=[lambda env: on_iteration(env.iteration + 1)],
            )

        sample = monitor.for_target(target)
        validation = training.create_valid(sample.X, label=sample.y)
        state = EarlyStopping(early_stopping)
        metric = monitor.spec.selection_metric
        best_results = None
        best_trees = 0

        def evaluate(predictions, dataset):
            start = monotonic()
            try:
                return metric, monitor.score(target, predictions), False
            finally:
                if data.on_monitor_seconds:
                    data.on_monitor_seconds(monotonic() - start)

        def after_iteration(env):
            nonlocal best_results, best_trees
            iteration = env.iteration + 1
            # 같은 반복에서 즉시 중지가 먼저 전파되어야 한다.
            on_iteration(iteration)
            [result] = env.evaluation_result_list
            stop = state.observe(iteration, result.metric_value)
            if state.best_round == iteration:
                best_results = env.evaluation_result_list
                # 행 샘플링 등으로 분할이 불가능한 반복에서는 트리가 늘지 않는다.
                best_trees = env.model.current_iteration()
            if stop or iteration == rounds:
                # train은 반환 전에 best_iteration개 트리만 직렬화해 다시 읽는다.
                raise lgb.callback.EarlyStopException(best_trees - 1, best_results)

        model = lgb.train(
            {**engine_params, "metric": "None"},
            training,
            num_boost_round=rounds,
            valid_sets=[validation],
            valid_names=["monitor"],
            feval=evaluate,
            callbacks=[after_iteration],
            keep_training_booster=False,
        )
        if (
            not 1 <= best_trees <= state.best_round
            or model.current_iteration() != best_trees
        ):
            raise ValueError(f"{target} 최적 반복 모델을 확인할 수 없습니다.")
        if on_best_round is not None:
            on_best_round(state.best_round)
        return model
