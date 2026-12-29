"""Native categorical XGBoost training and inference for Model C bundles."""

from collections.abc import Callable

import numpy as np
import pandas as pd
import pyarrow as pa
import xgboost as xgb

from ai_backend.training.model_c_data import BATCH_ROWS, identifier
from ai_backend.training.model_c_metrics import ScoringFeatures
from ai_backend.training.target_data import TargetData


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


def categorical_frame(
    batch: pa.RecordBatch, columns: tuple[str, ...], categories: dict[str, pd.Index]
) -> pd.DataFrame:
    # Keep Arrow boolean NULLs missing across batches, including all-NULL columns.
    frame = batch.select(list(columns)).to_pandas(
        types_mapper={pa.bool_(): pd.BooleanDtype()}.get
    )
    for column, values in categories.items():
        # Explicit dictionaries give every batch the same codes. Unseen and NULL
        # values both receive pandas' missing code (-1).
        if len(values):
            frame[column] = pd.Categorical(frame[column], categories=values)
        else:
            # XGBoost requires a nonempty native dictionary even for an all-NULL
            # training column. Keep every input missing, including future labels.
            placeholder = (
                pd.Index([0], dtype=values.dtype)
                if pd.api.types.is_integer_dtype(values.dtype)
                else [""]
            )
            frame[column] = pd.Categorical.from_codes(
                np.full(len(frame), -1, dtype=np.int8), categories=placeholder
            )
    return frame


class _TrainingBatches(xgb.DataIter):
    def __init__(
        self, data: TargetData, target: str, categories: dict[str, pd.Index]
    ) -> None:
        super().__init__()
        self.data = data
        self.target = target
        self.categories = categories
        self.fields = raw_fields(data.columns, tuple(data.encoding))
        self.weight = data.weight_sql(target)
        self.reader = None

    def reset(self) -> None:
        if self.reader is not None:
            self.reader.close()
            self.reader = None

    def next(self, input_data: Callable) -> bool:
        # QuantileDMatrix는 마지막 순회 뒤에도 reset한다. 실제 요청이 있을 때만 읽는다.
        if self.data.check_stop:
            self.data.check_stop()
        if self.reader is None:
            self.reader = self.data.db.sql(
                f"SELECT {self.fields}, x.target_{self.target}{self.weight} FROM read_parquet(?) x "
                f"WHERE x.target_{self.target} IS NOT NULL",
                params=[self.data.train_files],
            ).to_arrow_reader(BATCH_ROWS)
        batch = next(self.reader, None)
        if batch is None:
            return False
        frame = categorical_frame(batch, self.data.columns, self.categories)
        width = len(self.data.columns)
        weight = batch.column(width + 1).to_numpy() if self.weight else None
        input_data(data=frame, label=batch.column(width).to_numpy(), weight=weight)
        return True


def fit_xgboost_regressor(
    data: TargetData,
    target: str,
    rounds: int,
    engine_params: dict,
    on_iteration: Callable[[int], None],
    *,
    categories: dict[str, list],
) -> xgb.Booster:
    if target not in data.horizon.targets:
        raise ValueError(f"지원하지 않는 Model C 정답입니다. {target}")
    if data.on_stage:
        data.on_stage("matrix", target)
    typed = {
        column: pd.Index(values, dtype="str" if column in data.encoding else "int64")
        for column, values in categories.items()
    }
    if data.check_stop:
        data.check_stop(force=True)
    batches = _TrainingBatches(data, target, typed)
    try:
        matrix = xgb.QuantileDMatrix(
            batches,
            enable_categorical=True,
            nthread=engine_params["nthread"],
            max_bin=engine_params["max_bin"],
        )
    finally:
        batches.reset()
    if data.check_stop:
        data.check_stop(force=True)

    if data.on_stage:
        data.on_stage("fit", target)
    class ProgressCallback(xgb.callback.TrainingCallback):
        def after_iteration(self, model, epoch, evals_log):
            on_iteration(epoch + 1)
            return False

    return xgb.train(
        engine_params, matrix, num_boost_round=rounds, callbacks=[ProgressCallback()]
    )


def xgboost_scoring(
    columns: tuple[str, ...],
    categories: dict[str, list],
    models: dict[str, xgb.Booster],
    threads: int,
    *,
    verify_categories: bool = True,
    tree_limit: int = 0,
) -> ScoringFeatures:
    models_by_dtype = {}
    for target, model in models.items():
        model.set_param({"device": "cpu", "nthread": threads})
        types = model.feature_types or []
        stored = {
            name for name, kind in zip(model.feature_names or (), types) if kind == "c"
        }
        if tuple(model.feature_names or ()) != tuple(columns) or stored != set(
            categories
        ):
            raise ValueError(
                "XGBoost 모델과 manifest의 피처 순서 또는 범주형 컬럼이 다릅니다."
            )
        saved = model.get_categories(export_to_arrow=True).to_arrow() or []
        if verify_categories:
            vocabulary = {
                column: values for column, values in saved if values is not None
            }
            for column, labels in categories.items():
                values = vocabulary.get(column)
                # An unobserved column has one internal placeholder, but its
                # manifest retains the actual (empty) training vocabulary.
                if values is None or values.to_pylist() != (
                    labels or ([0] if pa.types.is_integer(values.type) else [""])
                ):
                    raise ValueError(
                        f"XGBoost 모델과 manifest의 범주 값이 다릅니다: {column}"
                    )
        dtypes = {
            column: values.type.to_pandas_dtype()
            for column, values in saved
            if values is not None
        }
        key = tuple(dtypes.get(column) for column in categories)
        models_by_dtype.setdefault(key, {})[target] = model

    typed_models = [
        (
            {
                column: pd.Index(values, dtype=dtype)
                for (column, values), dtype in zip(
                    categories.items(), dtypes, strict=True
                )
            },
            group,
        )
        for dtypes, group in models_by_dtype.items()
    ]
    string_columns = tuple(
        key
        for key, values in categories.items()
        if values and isinstance(values[0], str)
    )

    def predict(batch: pa.RecordBatch) -> dict[str, np.ndarray]:
        predictions = {}
        try:
            for typed, group in typed_models:
                frame = categorical_frame(batch, columns, typed)
                matrix = xgb.DMatrix(frame, enable_categorical=True, nthread=threads)
                predictions.update(
                    {
                        key: model.predict(matrix, iteration_range=(0, tree_limit))
                        for key, model in group.items()
                    }
                )
        except xgb.core.XGBoostError as exc:
            raise ValueError(f"XGBoost 예측을 실행할 수 없습니다. {exc}") from exc
        return predictions

    return ScoringFeatures(
        raw_fields(columns, string_columns), "", len(columns), predict
    )
