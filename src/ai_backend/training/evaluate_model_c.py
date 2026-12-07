"""Re-evaluate a saved Model C run on monthly data without fitting it again."""

import json
import os
from collections.abc import Callable
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from uuid import uuid4

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
from mlflow.entities import DatasetInput

from ai_backend.duckdb_config import duckdb_memory_limit
from ai_backend.features.dataset_catalog import output_profiles
from ai_backend.training.lightgbm_io import load_lightgbm_model
from ai_backend.training.model_c_data import (
    encoded_sql,
    feature_columns,
    identifier,
    install_encoding,
    month_end,
    read_target_basis,
    snapshot_validation_sources,
    stage_month,
    validation_months,
)
from ai_backend.training.model_c_metrics import (
    ScoringFeatures,
    evaluate_months,
    lightgbm_scoring,
)
from ai_backend.training.model_catalog import ModelRun, read_model_run
from ai_backend.training.run_history import (
    HISTORY_ERRORS,
    Operator,
    TrackedRun,
    dataset_reference,
    dataset_version,
    local_tracking_dir,
    publish_run,
    redact_user_home,
    tracked_run,
)


def saved_categories(run: ModelRun) -> tuple[str, ...]:
    values = run.manifest.get("categorical", [])
    if (
        not isinstance(values, list)
        or not all(isinstance(value, str) and value in run.columns for value in values)
        or len(set(values)) != len(values)
    ):
        raise ValueError("모델의 범주형 컬럼 정보를 확인할 수 없습니다.")
    return tuple(values)


def restore_lightgbm(
    db: duckdb.DuckDBPyConnection,
    run: ModelRun,
    threads: int,
) -> ScoringFeatures:
    encoding = run.manifest.get("category_values")
    required = {"station_no", "holiday_name"}.intersection(run.columns)
    if (
        not isinstance(encoding, dict)
        or encoding.keys() != required
        or any(
            not isinstance(labels, list)
            or not all(isinstance(label, str) for label in labels)
            or len(set(labels)) != len(labels)
            for labels in encoding.values()
        )
    ):
        raise ValueError("LightGBM 학습에 사용한 범주 코드가 필요합니다.")
    models = {target: load_lightgbm_model(path) for target, path in run.files.items()}
    if any(tuple(model.feature_name()) != run.columns for model in models.values()):
        raise ValueError("LightGBM 모델과 manifest의 피처 순서가 다릅니다.")
    install_encoding(db, encoding)
    fields, joins = encoded_sql(run.columns, encoding)
    return lightgbm_scoring(fields, joins, len(run.columns), models, threads)


def model_frame(batch: pa.RecordBatch, columns: tuple[str, ...]) -> pd.DataFrame:
    return batch.select(list(columns)).to_pandas()


def raw_fields(columns: tuple[str, ...], string_columns: tuple[str, ...]) -> str:
    fields = []
    for name in columns:
        quoted = identifier(name)
        fields.append(
            f"x.{quoted}::VARCHAR AS {quoted}"
            if name in string_columns
            else f"x.{quoted}"
        )
    return ", ".join(fields)


def restore_catboost(run: ModelRun, threads: int) -> ScoringFeatures:
    from catboost import CatBoostError, CatBoostRegressor

    categorical = saved_categories(run)
    token = run.manifest.get("category_missing_token")
    if categorical and (not isinstance(token, str) or not token):
        raise ValueError(
            "CatBoost manifest에 학습 시 사용한 category_missing_token이 필요합니다."
        )
    try:
        models = {
            target: CatBoostRegressor().load_model(str(path))
            for target, path in run.files.items()
        }
    except CatBoostError as exc:
        raise ValueError(f"CatBoost 모델을 읽을 수 없습니다. {exc}") from exc
    indexes = [
        index for index, column in enumerate(run.columns) if column in categorical
    ]
    if any(
        tuple(model.feature_names_) != run.columns
        or model.get_cat_feature_indices() != indexes
        for model in models.values()
    ):
        raise ValueError(
            "CatBoost 모델과 manifest의 피처 순서 또는 범주형 컬럼이 다릅니다."
        )

    def predict(batch: pa.RecordBatch) -> dict[str, np.ndarray]:
        frame = model_frame(batch, run.columns)
        for column in categorical:
            frame[column] = frame[column].fillna(token)
        try:
            return {
                key: model.predict(frame, thread_count=threads)
                for key, model in models.items()
            }
        except CatBoostError as exc:
            raise ValueError(f"CatBoost 예측을 실행할 수 없습니다. {exc}") from exc

    return ScoringFeatures(
        raw_fields(run.columns, categorical), "", len(run.columns), predict
    )


def restore_xgboost(run: ModelRun, threads: int) -> ScoringFeatures:
    import xgboost as xgb

    categorical = saved_categories(run)
    categories = run.manifest.get("category_values", {})
    if (
        not isinstance(categories, dict)
        or categories.keys() != set(categorical)
        or any(
            not isinstance(values, list)
            or not all(type(value) in (str, int) for value in values)
            or len({type(value) for value in values}) > 1
            or len(set(values)) != len(values)
            for values in categories.values()
        )
    ):
        raise ValueError("XGBoost manifest에 학습 시 사용한 범주 값이 필요합니다.")
    models_by_dtype = {}
    for target, path in run.files.items():
        model = xgb.Booster(params={"device": "cpu", "nthread": threads})
        try:
            model.load_model(path)
            saved = model.get_categories(export_to_arrow=True).to_arrow() or []
        except xgb.core.XGBoostError as exc:
            raise ValueError(f"XGBoost 모델을 읽을 수 없습니다. {exc}") from exc
        model.set_param({"device": "cpu", "nthread": threads})
        types = model.feature_types or []
        stored_categories = tuple(
            name for name, kind in zip(model.feature_names or (), types) if kind == "c"
        )
        if tuple(model.feature_names or ()) != run.columns or set(
            stored_categories
        ) != set(categorical):
            raise ValueError(
                "XGBoost 모델과 manifest의 피처 순서 또는 범주형 컬럼이 다릅니다."
            )
        integer_types = {
            column: values.type.to_pandas_dtype()
            for column, values in saved
            if values is not None and pa.types.is_integer(values.type)
        }
        dtypes = tuple(integer_types.get(column) for column in categories)
        models_by_dtype.setdefault(dtypes, {})[target] = model
    string_columns = tuple(
        key
        for key, values in categories.items()
        if values and isinstance(values[0], str)
    )

    typed_models = [
        (
            {
                column: pd.Index(values, dtype=dtype) if dtype is not None else values
                for (column, values), dtype in zip(
                    categories.items(), dtypes, strict=True
                )
            },
            models,
        )
        for dtypes, models in models_by_dtype.items()
    ]

    def predict(batch: pa.RecordBatch) -> dict[str, np.ndarray]:
        frame = model_frame(batch, run.columns)
        raw_categories = {column: frame[column] for column in categories}
        predictions = {}
        try:
            for typed, models in typed_models:
                for column, values in typed.items():
                    frame[column] = pd.Categorical(
                        raw_categories[column], categories=values
                    )
                data = xgb.DMatrix(frame, enable_categorical=True, nthread=threads)
                predictions.update(
                    {key: model.predict(data) for key, model in models.items()}
                )
        except xgb.core.XGBoostError as exc:
            raise ValueError(f"XGBoost 예측을 실행할 수 없습니다. {exc}") from exc
        return predictions

    return ScoringFeatures(
        raw_fields(run.columns, string_columns), "", len(run.columns), predict
    )


def snapshot_model(run: ModelRun, folder: Path) -> ModelRun:
    """목록에서 선택한 모델과 내용이 같은 로컬 사본을 검증에 사용합니다."""
    current = read_model_run(run.folder, run.source)
    folder.mkdir()
    # 읽어 둔 manifest가 가리키는 모델만 복사해 같은 입력 세트를 구성합니다.
    (folder / "manifest.json").write_text(
        json.dumps(current.manifest, ensure_ascii=False), encoding="utf-8"
    )
    for path in current.files.values():
        copyfile(path, folder / path.name)
    snapshot = read_model_run(folder, run.source)
    if snapshot.identity != run.identity:
        raise ValueError(
            "목록 조회 후 모델 파일이 변경됐습니다. 모델 목록을 새로고침하세요."
        )
    return snapshot


def evaluate_saved_model(
    run: ModelRun,
    dataset_dir: Path,
    start: str,
    end: str,
    *,
    inventory_dir: Path | None = None,
    rental_dir: Path | None = None,
    progress: Callable[[str], None] | None = None,
    record_to: Path | None = None,
    operator: Operator | None = None,
    tracking_dir: Path | None = None,
    share_drive: Path | None = None,
) -> dict:
    sources = output_profiles(dataset_dir).get(run.profile, {})
    # 팀원은 검증 월의 파일만 보유해도 평가할 수 있도록 원래 학습 파일은 요구하지 않습니다.
    months = validation_months(
        run.training_months, start, end, set(sources) | set(run.training_months)
    )
    identity = run.identity
    threads = min(2, os.cpu_count() or 1)
    started = datetime.now(timezone(timedelta(hours=9)))
    evaluation_id = f"eval-{started:%Y%m%d-%H%M%S}-{uuid4().hex[:8]}"
    operator = operator if operator is not None else Operator.configured()
    tracking_context = (
        tracked_run(
            tracking_dir or local_tracking_dir(),
            evaluation_id,
            started,
            operator,
            {
                "algorithm": run.algorithm,
                "profile": run.profile,
                "validation_months": ",".join(months),
            },
            model_run_id=run.version,
            model_identity=identity,
        )
        if record_to is not None
        else nullcontext()
    )
    if progress:
        progress("저장된 모델 읽는 중")
    with (
        tracking_context as tracking,
        TemporaryDirectory(prefix="moduta-evaluate-") as temp,
        duckdb.connect(
            config={
                "temp_directory": temp,
                "memory_limit": duckdb_memory_limit(),
                "threads": threads,
                "preserve_insertion_order": False,
            },
        ) as db,
    ):
        scratch = Path(temp)
        model = snapshot_model(run, scratch / "model")
        validation_sources = snapshot_validation_sources(sources, months, scratch)
        target_bases = {
            read_target_basis(paths[1].with_name("manifest.json"))
            for paths in validation_sources.values()
        }
        target_basis = next(iter(target_bases)) if len(target_bases) == 1 else None
        if set(
            feature_columns([validation_sources[month][0] for month in months])
        ) != set(model.columns):
            raise ValueError("선택한 학습셋의 피처 컬럼이 저장된 모델과 다릅니다.")
        if model.algorithm == "lightgbm":
            scoring = restore_lightgbm(db, model, threads)
        elif model.algorithm == "catboost":
            scoring = restore_catboost(model, threads)
        else:
            scoring = restore_xgboost(model, threads)
        staged, observed, inputs = {}, 0, []
        cutoff = month_end(months[-1])
        for month in months:
            if progress:
                progress(f"{month} 피처·정답 결합 중")
            path = scratch / f"{month}.parquet"
            staged[month] = path
            source = validation_sources[month]
            if tracking is not None:
                inputs.append(
                    dataset_version(
                        run.profile,
                        month,
                        sources[month],
                        dataset_dir,
                        "validation",
                        content_paths=source,
                    )
                )
            counts = stage_month(db, source, path, month, cutoff, model.columns)
            observed += sum(counts.values())
        if not observed:
            raise ValueError("선택한 기간에 사용할 수 있는 검증 정답이 없습니다.")
        scores = evaluate_months(
            db,
            {month: validation_sources[month][0] for month in months},
            staged,
            months,
            scoring,
            inventory_dir,
            lambda month: (
                progress(f"{month} 검증 지표와 기준 모델 계산 중") if progress else None
            ),
            rental_dir=rental_dir,
            drive_root=share_drive,
        )
        result = {
            "run_id": run.version,
            "profile": run.profile,
            "target_basis": target_basis,
            **scores,
        }
        if tracking is not None and record_to is not None:
            if progress:
                progress("재검증 이력 저장 중")
            manifest = {
                "schema_version": 1,
                "run_id": evaluation_id,
                "model_run_id": run.version,
                "model_identity": identity,
                "mlflow_run_id": tracking.id,
                "operator_id": operator.id or None,
                "operator_name": operator.name or None,
                "algorithm": run.algorithm,
                "profile": run.profile,
                "created_at_kst": started.isoformat(timespec="seconds"),
                "validation_months": months,
                "target_basis": target_basis,
                "datasets": [dataset_reference(item) for item in inputs],
            }
            result["evaluation_id"] = evaluation_id
            result["record_warning"] = store_evaluation(
                record_to / "evaluations" / identity,
                manifest,
                result,
                tracking,
                share_drive,
                inputs=inputs,
            )
    return result


def store_evaluation(
    parent: Path,
    manifest: dict,
    report: dict,
    tracking: TrackedRun,
    drive: Path | None,
    *,
    inputs: list[DatasetInput],
) -> str | None:
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / manifest["run_id"]
    warning = None
    with TemporaryDirectory(dir=parent, prefix=".eval-") as temp:
        prepared = Path(temp)
        for name, content in (("manifest", manifest), ("metrics", report)):
            (prepared / f"{name}.json").write_text(
                json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False),
                encoding="utf-8",
            )
        try:
            tracking.stage = "data"
            tracking.client.log_inputs(tracking.id, datasets=inputs)
            tracking.stage = "tracking"
            tracking.finish(prepared, report, {})
        except HISTORY_ERRORS as exc:
            tracking.fail(exc)
            warning = f"MLflow 기록·내보내기 실패 · {redact_user_home(str(exc))}"
        prepared.rename(destination)
    if drive is not None and warning is None:
        try:
            publish_run(destination, drive)
        except (OSError, ValueError) as exc:
            warning = f"공유 Drive 게시 실패 · {exc}"
    return warning
