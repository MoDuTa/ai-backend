import numpy as np
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

from ai_backend.training.random_forest_io import load_random_forest, save_random_forest


def test_saved_forest_preserves_predictions_and_rejects_invalid_tree(tmp_path):
    x = np.array([[0], [1], [2], [3], [np.nan]], dtype=np.float32)
    model = RandomForestRegressor(n_estimators=3, random_state=42).fit(
        x, [0, 1, 2, 3, 1]
    )
    args = (tmp_path / "모델.skops", "run-test", "rental_0_30", ("weekday",), {})
    save_random_forest(model, *args)
    restored = load_random_forest(*args)
    np.testing.assert_array_equal(restored.predict(x), model.predict(x))

    # 잘못된 분기 인덱스가 있으면 predict 호출 전에 로드를 차단한다.
    tree = model.estimators_[0].tree_
    tree.feature[0] = x.shape[1]
    save_random_forest(model, *args)
    with pytest.raises(ValueError, match="트리 인덱스"):
        load_random_forest(*args)


def test_rejects_a_different_estimator_in_a_forest_bundle(tmp_path):
    args = (tmp_path / "model.skops", "run-test", "return_0_30", ("weekday",), {})
    tree = DecisionTreeRegressor().fit([[1], [2]], [1, 2])
    save_random_forest(tree, *args)
    with pytest.raises(ValueError, match="단일 출력 회귀 모델"):
        load_random_forest(*args)
