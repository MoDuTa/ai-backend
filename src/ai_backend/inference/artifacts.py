"""04번 패키지의 무결성을 확인한 다음 CPU 모델을 복원한다."""

import json
import math
import re
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import TYPE_CHECKING, Annotated

from pydantic import Field

from ai_backend.api.prediction_input import WireModel
from ai_backend.training.model_artifacts import read_model
from ai_backend.training.prediction_horizons import PredictionHorizon

from .package import PREFIXES
from .package_e0a import inference_spec, validate_weights

if TYPE_CHECKING:
    from ai_backend.training.model_c_metrics import ScoringFeatures

type Read = Callable[[str, int], bytes]
Version = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$")]
HEX = r"^[0-9a-f]{64}$"
MIB = 1024**2
HORIZON = PredictionHorizon(120)
LIVE_FORMAT = "model-c-live-120m-v3"
SUFFIXES = {
    "lightgbm": ("txt",),
    "catboost": ("cbm",),
    "random_forest": ("skops",),
    "xgboost": ("ubj", "json"),
}


class Reference(WireModel, frozen=True):
    version: Version
    sha256: Annotated[str, Field(pattern=HEX)]


@dataclass(frozen=True)
class Component:
    ref: Reference
    manifest: dict
    # 예측기는 타깃별 회귀 모델, 마일리지는 검증된 CPU state_dict.
    models: dict
    scorer: "ScoringFeatures | None" = None
    # 같은 CPU 모델의 동시 호출만 직렬화한다. 다른 지역·판본의 로딩과 예측은 독립이다.
    predict_lock: Lock = field(default_factory=Lock, compare=False, repr=False)


def read_s3(
    client, bucket: str, key: str, limit: int, *, etag: str | None = None
) -> bytes:
    condition = {"IfMatch": etag} if etag is not None else {}
    response = client.get_object(Bucket=bucket, Key=key, **condition)
    with closing(response["Body"]) as body:
        size = response["ContentLength"]
        if not 0 < size <= limit:
            raise ValueError("S3 객체 크기를 확인하세요.")
        raw = body.read(size + 1)
        if len(raw) != size:
            raise ValueError("S3 객체 전송이 완료되지 않았습니다.")
        return raw


def _verified(read: Read, key: str, limit: int, expected: str) -> bytes:
    data = read(key, limit)
    if len(data) > limit or sha256(data).hexdigest() != expected:
        raise ValueError("모델 파일 체크섬 또는 크기가 다릅니다.")
    return data


def _forecast_files(record: dict, *, split=False) -> dict:
    columns = record["feature_columns"]
    categorical = record["categorical"]
    algorithm = record["algorithm"]
    models = record["models"]
    if (
        record["format"] != (LIVE_FORMAT if split else "model-c-120m-v1")
        or algorithm not in SUFFIXES
        or record["max_minutes"] != 120
        or record["prediction_intervals"] != [list(pair) for pair in HORIZON.intervals]
        or not isinstance(columns, list)
        or not columns
        or not all(isinstance(c, str) and c for c in columns)
        or len(set(columns)) != len(columns)
        or not isinstance(categorical, list)
        or len(set(categorical)) != len(categorical)
        or not set(categorical) <= set(columns)
        or set(models) != set(HORIZON.targets)
        or any(
            models[t] not in {f"{t}.{s}" for s in SUFFIXES[algorithm]} for t in models
        )
    ):
        raise ValueError("모델 C의 타깃·피처·파일명이 올바르지 않습니다.")
    if algorithm != "catboost":
        values = record["category_values"]
        expected = (
            set(categorical)
            if algorithm == "xgboost"
            else set(columns) & {"station_no", "model_station_id", "holiday_name"}
        )
        if set(values) != expected or any(
            not isinstance(labels, list)
            or len(set(labels)) != len(labels)
            or not all(
                isinstance(x, str) or (algorithm == "xgboost" and type(x) is int)
                for x in labels
            )
            for labels in values.values()
        ):
            raise ValueError("학습 시점의 범주 사전이 필요합니다.")
    return models


def _forecast_model(path: Path, target: str, record: dict):
    import numpy as np

    algorithm = record["algorithm"]
    names = record["feature_columns"]
    categorical = record["categorical"]
    row = np.zeros((1, len(names)), dtype=np.float32)
    model = read_model(path, target, record, threads=1)
    if algorithm == "lightgbm":
        valid = model.feature_name() == names and model.num_model_per_iteration() == 1
        result = model.predict(row, num_threads=1)
    elif algorithm == "catboost":
        indices = [i for i, name in enumerate(names) if name in categorical]
        meta = model.get_metadata()
        valid = (
            model.feature_names_ == names
            and model.get_cat_feature_indices() == indices
            and meta.get("moduta.category_encoding") == record.get("category_encoding")
            and meta.get("moduta.category_missing_token")
            == record.get("category_missing_token")
        )
        result = model.predict(
            [
                [
                    record.get("category_missing_token") if c in categorical else 0
                    for c in names
                ]
            ],
            thread_count=1,
        )
    elif algorithm == "xgboost":
        import xgboost as xgb

        vocab = {
            k: v.to_pylist()
            for k, v in model.get_categories(export_to_arrow=True).to_arrow()
            if v is not None
        }
        valid = (
            model.feature_names == names
            and set(vocab) == set(categorical)
            and all(
                vocab[k] == values if values else vocab[k] in ([0], [""])
                for k, values in record["category_values"].items()
            )
        )
        result = model.predict(
            xgb.DMatrix(
                row, feature_names=names, feature_types=model.feature_types, nthread=1
            )
        )
    else:
        import sklearn

        valid = record["random_forest_version"] == sklearn.__version__
        result = model.predict(row)
    if not valid or result.shape != (1,) or not math.isfinite(result[0]):
        raise ValueError("모델 C 입력 순서·범주 또는 시험 예측이 잘못되었습니다.")
    return model


def _forecast_scorer(record: dict, models: dict) -> "ScoringFeatures":
    """기존 평가 변환기를 판본당 한 번 준비한다. 운영 입력은 이미 Arrow 배치다."""
    names = tuple(record["feature_columns"])
    match record["algorithm"]:
        case "lightgbm":
            from ai_backend.training.model_c_metrics import lightgbm_scoring

            return lightgbm_scoring("", "", len(names), models, threads=1)
        case "random_forest":
            from ai_backend.training.random_forest_adapter import random_forest_scoring

            return random_forest_scoring("", "", len(names), models, threads=1)
        case "xgboost":
            from ai_backend.training.xgboost_adapter import xgboost_scoring

            return xgboost_scoring(names, record["category_values"], models, threads=1)
        case "catboost":
            from ai_backend.training.catboost_adapter import catboost_scoring

            return catboost_scoring(
                names,
                record["categorical"],
                models,
                threads=1,
                missing_token=record.get("category_missing_token"),
                encoding=record.get("category_encoding"),
            )
        case _:
            raise ValueError("지원하지 않는 모델 C 알고리즘입니다.")


def load_component(read: Read, region: str, kind: str, ref: Reference) -> Component:
    root = f"models/{region}/{PREFIXES[kind]}/{ref.version}/"
    if read(root + "COMPLETE", 64) != ref.sha256.encode("ascii"):
        raise ValueError("승인된 명세와 완료 표시가 다릅니다.")
    record = json.loads(_verified(read, root + "manifest.json", 16 * MIB, ref.sha256))
    return restore_component(read, root, region, kind, ref, record)


def restore_component(
    read: Read,
    root: str,
    region: str,
    kind: str,
    ref: Reference,
    record: dict,
    *,
    split=False,
) -> Component:
    """완료 표시와 명세 해시를 확인한 호출자에게 CPU 모델을 복원한다."""
    if (
        record["region"] != region
        or record["version"] != ref.version
        or record.get("local_only") is not False
        or not re.fullmatch(HEX, record["source_manifest_sha256"])
    ):
        raise ValueError("패키지 지역·판본·공유 조건이 다릅니다.")
    if kind == "forecast":
        files = _forecast_files(record, split=split)
        limit = 256 * MIB
    else:
        if (
            record["format"] != "mileage-e0-a-v1"
            or inference_spec(record)["region"] != region
        ):
            raise ValueError("E0-A 패키지와 학습 지역이 다릅니다.")
        files = {"policy": "policy.pt"}
        limit = 8 * MIB
    hashes = record["sha256"]
    expected = set(files.values())
    if split:
        expected.add("features.parquet")
    if set(hashes) != expected:
        raise ValueError("필수 파일과 체크섬 목록이 다릅니다.")
    models = {}
    # 파일명은 계약과 대조했다. 지역·판본별로 사본을 격리하고 복원 즉시 지운다.
    with TemporaryDirectory(prefix="moduta-") as tmp:
        for target, name in files.items():
            path = Path(tmp) / name
            path.write_bytes(_verified(read, root + name, limit, hashes[name]))
            if kind == "forecast":
                models[target] = _forecast_model(path, target, record)
            else:
                models = validate_weights(path, record["normalization"])
            path.unlink()
    scorer = _forecast_scorer(record, models) if kind == "forecast" else None
    return Component(ref, record, models, scorer)
