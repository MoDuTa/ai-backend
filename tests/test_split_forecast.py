"""분리 API 모델 C의 학습 사본과 CPU 복원 결과를 대조한다."""

import json
from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_inference_package import digest, other_forecast_candidate, write_record
from test_split_api import AT

pytest.importorskip("gymnasium")
pytest.importorskip("torch")
from ai_backend.api.independent_artifacts import Ref, _Forecast
from ai_backend.inference.artifacts import LIVE_FORMAT
from ai_backend.inference.package import build_package


def load(root, path, region="daejeon"):
    ref = Ref(version=path.name, sha256=digest(path / "manifest.json"))
    release = SimpleNamespace(
        region=region, forecast=ref, format="split-v2", probe=SimpleNamespace(at=AT)
    )
    return _Forecast(
        lambda k, limit: (root / k).read_bytes(), release, {"ST0003", "ST0004", "101"}
    )


@pytest.mark.parametrize("algorithm", ["random_forest", "xgboost", "catboost"])
def test_split_restores_six_targets(tmp_path, algorithm):
    import xgboost

    source, model, x = other_forecast_candidate(tmp_path, algorithm)
    path = build_package(source, tmp_path, "daejeon", "forecast", "v02")
    manifest = json.loads((path / "manifest.json").read_bytes())
    manifest["format"] = LIVE_FORMAT
    table = pa.table(
        {
            "sourceStationId": ["ST0003", "ST0004"],
            "predictionAt": [AT] * 2,
            "availableAt": [AT - timedelta(minutes=3)] * 2,
            "slot": [0, 9],
        }
    ).replace_schema_metadata({"region": "daejeon", "run_id": "v02"})
    pq.write_table(table, path / "features.parquet")
    manifest["sha256"]["features.parquet"] = digest(path / "features.parquet")
    write_record(path, manifest)
    (path / "COMPLETE").write_bytes(digest(path / "manifest.json").encode())
    forecast = load(tmp_path, path)
    sample = x[[0, 9]]
    if algorithm == "xgboost":
        sample = xgboost.DMatrix(sample, feature_names=["slot"], nthread=1)
    expected = np.repeat(model.predict(sample)[:, None], 6, axis=1)
    np.testing.assert_allclose(forecast.predictor.predict(forecast.data), expected)
    (path / "COMPLETE").write_bytes(b"a" * 64)
    with pytest.raises(ValueError, match="완료 표시"):
        load(tmp_path, path)
