"""Native categorical CatBoost training and inference for Model C bundles."""

import json
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
from catboost import CatBoostError, CatBoostRegressor

from ai_backend.scratch import check_space, scratch_root
from ai_backend.training.catboost_worker import CANDIDATE_ERROR_EXIT
from ai_backend.training.model_c_data import TARGETS, identifier
from ai_backend.training.model_c_metrics import ScoringFeatures
from ai_backend.training.model_c_preparation import PreparedModelCData

CATBOOST_MISSING_TOKEN = "m"
CATBOOST_CATEGORY_ENCODING = "utf8_hex_v1"
_ENCODING_KEY = "moduta.category_encoding"
_MISSING_KEY = "moduta.category_missing_token"


def _feature_fields(
    columns: tuple[str, ...], categorical: Sequence[str], encoding: str | None
) -> str:
    fields = []
    for column in columns:
        name = identifier(column)
        value = f"x.{name}"
        if column in categorical:
            value += "::VARCHAR"
            if encoding == CATBOOST_CATEGORY_ENCODING:
                # Every real category, including an empty string, starts with 'v'.
                # Hex also keeps arbitrary text (tabs, newlines, quotes) TSV-safe.
                value = f"coalesce('v' || hex({value}), '{CATBOOST_MISSING_TOKEN}')"
        elif encoding == CATBOOST_CATEGORY_ENCODING:
            value += "::DOUBLE"
        fields.append(f"{value} AS {name}")
    return ", ".join(fields)


def fit_catboost_regressor(
    data: PreparedModelCData,
    target: str,
    rounds: int,
    engine_params: dict,
    on_iteration: Callable[[int], None],
    *,
    on_memory: Callable[[dict], None] | None = None,
) -> CatBoostRegressor:
    if target not in TARGETS:
        raise ValueError(f"지원하지 않는 Model C 정답입니다. {target}")
    fields = _feature_fields(data.columns, data.categorical, CATBOOST_CATEGORY_ENCODING)

    # DuckDB exports only observed labels for this target. CatBoost reads a
    # native Pool from disk without a second multi-month pandas representation.
    with TemporaryDirectory(prefix="moduta-catboost-", dir=scratch_root()) as scratch:
        folder = Path(scratch)
        source = folder / "training.tsv"
        description = folder / "columns.cd"
        free = check_space(folder)
        if on_memory:
            on_memory(
                {
                    "stage": "export_start",
                    "scratch_dir": str(folder),
                    "disk_free_bytes": free,
                }
            )
        weight = data.weight_sql(target)
        rows = data.db.sql(
            f"SELECT x.target_{target}, {fields}{weight} FROM read_parquet(?) x "
            f"WHERE x.target_{target} IS NOT NULL",
            params=[data.train_files],
        )
        rows.write_csv(str(source), sep="\t", header=False, na_rep="nan")
        types = [
            "Label",
            *("Categ" if c in data.categorical else "Num" for c in data.columns),
        ]
        if weight:
            types.append("Weight")
        description.write_text(
            "".join(f"{index}\t{kind}\n" for index, kind in enumerate(types)),
            encoding="utf-8",
        )
        request = {
            "columns": data.columns,
            "rounds": rounds,
            "params": engine_params,
            "metadata": {
                _ENCODING_KEY: CATBOOST_CATEGORY_ENCODING,
                _MISSING_KEY: CATBOOST_MISSING_TOKEN,
            },
        }
        (folder / "request.json").write_text(json.dumps(request), encoding="utf-8")
        if on_memory:
            on_memory(
                {
                    "stage": "export_done",
                    "scratch_dir": str(folder),
                    "tsv_bytes": source.stat().st_size,
                    "disk_free_bytes": check_space(folder),
                }
            )
        _run_worker(folder, target, on_iteration, on_memory)
        if on_memory:
            on_memory({"stage": "worker_exited"})
        return CatBoostRegressor().load_model(str(folder / "model.cbm"))


def _run_worker(
    folder: Path,
    target: str,
    on_iteration: Callable[[int], None],
    on_memory: Callable[[dict], None] | None,
) -> None:
    # Use a fresh interpreter without starting the dashboard or Prefect again.
    # stderr goes to disk so native warnings cannot fill an unread pipe.
    with (
        (folder / "worker.log").open("w+b") as errors,
        subprocess.Popen(
            [
                sys.executable,
                "-m",
                "ai_backend.training.catboost_worker",
                str(folder),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errors,
        ) as worker,
    ):
        original_error = None
        candidate_error = None
        try:
            if on_memory:
                on_memory({"stage": "worker_started", "pid": worker.pid})
            for line in worker.stdout:
                try:
                    event = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                    # A broken worker protocol must interrupt the study.
                    raise RuntimeError(
                        "CatBoost 워커의 진행 메시지를 읽을 수 없습니다."
                    ) from exc
                if event["stage"] == "candidate_error":
                    candidate_error = event["message"]
                if event["stage"] == "worker_ready":
                    worker.stdin.write(b"1")
                    worker.stdin.flush()
                if on_memory:
                    on_memory(event)
                if event["iteration"]:
                    on_iteration(event["iteration"])
            code = worker.wait()
            if code == CANDIDATE_ERROR_EXIT and isinstance(candidate_error, str):
                # Restore the native exception handled by Optuna's candidate boundary.
                raise CatBoostError(candidate_error)
            if code:
                errors.seek(max(0, errors.tell() - 4096))
                detail = errors.read().decode(errors="replace").strip()
                raise RuntimeError(
                    f"CatBoost {target} 작업 종료 (코드 {code}). {detail}"
                )
        except BaseException as exc:
            original_error = exc
            raise
        finally:
            if worker.poll() is None:
                worker.kill()
            code = worker.wait()
            if on_memory:
                try:
                    on_memory({"stage": "worker_exit", "exit_code": code})
                except Exception as log_error:
                    if original_error is None:
                        raise
                    original_error.add_note(f"종료 코드 {code} 기록 실패: {log_error}")


def save_catboost_model(model: CatBoostRegressor, path: Path) -> None:
    model.save_model(str(path), format="cbm")


def catboost_scoring(
    columns: tuple[str, ...],
    categorical: Sequence[str],
    models: dict[str, CatBoostRegressor],
    threads: int,
    *,
    missing_token: str | None,
    encoding: str | None = None,
) -> ScoringFeatures:
    if encoding is not None and (
        encoding != CATBOOST_CATEGORY_ENCODING
        or missing_token != CATBOOST_MISSING_TOKEN
    ):
        raise ValueError(
            "CatBoost manifest의 category_encoding 또는 category_missing_token이 잘못됐습니다."
        )
    if categorical and (not isinstance(missing_token, str) or not missing_token):
        raise ValueError(
            "CatBoost manifest에 학습 시 사용한 category_missing_token이 필요합니다."
        )
    indices = [i for i, column in enumerate(columns) if column in categorical]
    for model in models.values():
        if (
            tuple(model.feature_names_) != columns
            or model.get_cat_feature_indices() != indices
        ):
            raise ValueError(
                "CatBoost 모델과 manifest의 피처 순서 또는 범주형 컬럼이 다릅니다."
            )
        metadata = model.get_metadata()
        stored_encoding = metadata.get(_ENCODING_KEY)
        stored_token = metadata.get(_MISSING_KEY)
        # Legacy external CBM bundles lack these keys and use raw strings.
        if stored_encoding != encoding or (
            (stored_encoding is not None or stored_token is not None)
            and stored_token != missing_token
        ):
            raise ValueError(
                "CatBoost 모델과 manifest의 범주형 인코딩 정보가 다릅니다."
            )

    def predict(batch: pa.RecordBatch) -> dict[str, np.ndarray]:
        frame = batch.select(list(columns)).to_pandas()
        if encoding is None:
            for column in categorical:
                frame[column] = frame[column].fillna(missing_token)
        try:
            return {
                key: model.predict(frame, thread_count=threads)
                for key, model in models.items()
            }
        except CatBoostError as exc:
            raise ValueError(f"CatBoost 예측을 실행할 수 없습니다. {exc}") from exc

    return ScoringFeatures(
        _feature_fields(columns, categorical, encoding), "", len(columns), predict
    )
