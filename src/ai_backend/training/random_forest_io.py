"""Persist one Model C forest with its input contract for cross-PC scoring."""

from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import sklearn
import skops.io as sio
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor


def _contract(
    run_id: str, target: str, columns: tuple[str, ...], encoding: dict[str, list[str]]
) -> dict:
    # sklearn은 배열로 학습하므로 피처 이름·순서와 범주 코드를 모델마다 함께 보관한다.
    return {
        "run_id": run_id,
        "target": target,
        "feature_columns": list(columns),
        "category_values": encoding,
        "sklearn_version": sklearn.__version__,
    }


def save_random_forest(
    model: RandomForestRegressor,
    path: Path,
    run_id: str,
    target: str,
    columns: tuple[str, ...],
    encoding: dict[str, list[str]],
) -> None:
    contract = _contract(run_id, target, columns, encoding)
    sio.dump({"model": model, "contract": contract}, path)


def _validate_tree(estimator: DecisionTreeRegressor, width: int) -> None:
    # Tree의 네이티브 예측 루프에 들어가기 전에 자식·피처 인덱스를 검증한다.
    if type(estimator) is not DecisionTreeRegressor:
        raise ValueError("회귀 트리가 필요합니다.")
    tree = estimator.tree_
    if tree.n_features != width or tree.n_outputs != 1 or tree.node_count < 1:
        raise ValueError("트리의 입력 또는 출력 크기가 다릅니다.")
    left, right = tree.children_left, tree.children_right
    internal = left != -1
    parents = np.flatnonzero(internal)
    features = tree.feature[internal]
    if (
        np.any(right[~internal] != -1)
        or np.any(features < 0)
        or np.any(features >= width)
        or any(
            np.any(children[internal] <= parents) or np.any(children >= tree.node_count)
            for children in (left, right)
        )
    ):
        raise ValueError("유효하지 않은 트리 인덱스입니다.")


def load_random_forest(
    path: Path,
    run_id: str,
    target: str,
    columns: tuple[str, ...],
    encoding: dict[str, list[str]],
) -> RandomForestRegressor:
    """Load team-generated artifacts only. Never trust types suggested by the file."""
    try:
        saved = sio.load(path, trusted=["sklearn.tree._tree.Tree"])
        if saved["contract"] != _contract(run_id, target, columns, encoding):
            raise ValueError("실행 ID, 정답, 피처 순서 또는 범주 코드가 다릅니다.")
        model = saved["model"]
        if (
            type(model) is not RandomForestRegressor
            or model.n_outputs_ != 1
            or model.n_features_in_ != len(columns)
            or not model.estimators_
            or len(model.estimators_) != model.n_estimators
        ):
            raise ValueError("학습된 단일 출력 회귀 모델이 필요합니다.")
        for estimator in model.estimators_:
            _validate_tree(estimator, len(columns))
    except (
        AttributeError,
        BadZipFile,
        EOFError,
        IndexError,
        KeyError,
        TypeError,
        ValueError,
    ) as exc:
        raise ValueError(
            f"Random Forest 모델을 읽을 수 없습니다 ({target}). {exc}"
        ) from exc
    return model
