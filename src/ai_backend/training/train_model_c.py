"""Train and evaluate Model C from a single profile of generated monthly datasets."""

import argparse
import json
import os
import re
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from uuid import uuid4

import duckdb
import lightgbm as lgb
import numpy as np

from ai_backend.duckdb_config import duckdb_memory_limit
from ai_backend.features.data_versions import file_versions
from ai_backend.features.dataset_catalog import output_profiles
from ai_backend.training.model_c_data import (
    BATCH_ROWS,
    CATEGORICAL_NUMBERS,
    TARGETS,
    encoded_sql,
    feature_columns,
    load_encoding,
    month_end,
    read_target_basis,
    snapshot_validation_sources,
    stage_month,
    validate_target_basis,
    validation_months,
)
from ai_backend.training.model_c_metrics import (
    evaluate_months,
    feature_batch,
    lightgbm_scoring,
)
from ai_backend.training.run_history import (
    HISTORY_ERRORS,
    Operator,
    dataset_reference,
    dataset_version,
    local_tracking_dir,
    publish_run,
    tracked_run,
)

MODEL_LABELS = {
    "rental_0_30": "0~30분 대여",
    "return_0_30": "0~30분 반납",
    "rental_30_60": "30~60분 대여",
    "return_30_60": "30~60분 반납",
}
DEFAULT_ROUNDS = 120
DEFAULT_MODELS_DIR = Path("data/models/model_c")
LIGHTGBM_PARAMS = {
    "objective": "regression_l1",
    "metric": "mae",
    "seed": 42,
    "force_col_wise": True,
    "verbosity": -1,
    "min_data_in_leaf": 20,
}


@dataclass(frozen=True)
class Selection:
    profile: str
    training: tuple[str, ...]
    validation_start: str
    validation_end: str


@dataclass(frozen=True)
class Progress:
    stage: str
    message: str
    fitted: int = 0
    fraction: float = 0


def fit_regressor(
    db: duckdb.DuckDBPyConnection,
    files: list[str],
    count: int,
    target: str,
    columns: tuple[str, ...],
    categorical: list[str],
    fields: str,
    joins: str,
    rounds: int,
    threads: int,
    callback: Callable,
) -> lgb.Booster:
    # 원시 행 전체를 pandas에 적재하지 않고 디스크 배열로 옮긴 후 LightGBM에 전달합니다.
    # 실패 시 traceback이 배열을 잡고 있어도 Windows에서 작업 폴더를 정리할 수 있어야 합니다.
    with TemporaryFile() as features_file, TemporaryFile() as labels_file:
        matrix = np.memmap(
            features_file, mode="w+", dtype=np.float32, shape=(count, len(columns))
        )
        labels = np.memmap(labels_file, mode="w+", dtype=np.float32, shape=(count,))
        data = db.sql(
            f"SELECT {fields}, x.target_{target} FROM read_parquet(?) x {joins} "
            f"WHERE x.target_{target} IS NOT NULL",
            params=[files],
        )
        offset = 0
        for batch in data.to_arrow_reader(BATCH_ROWS):
            end = offset + batch.num_rows
            matrix[offset:end] = feature_batch(batch, len(columns))
            labels[offset:end] = batch.column(len(columns)).to_numpy(
                zero_copy_only=False
            )
            offset = end
        return lgb.train(
            {**LIGHTGBM_PARAMS, "num_threads": threads},
            lgb.Dataset(
                matrix,
                label=labels,
                feature_name=list(columns),
                categorical_feature=categorical,
            ),
            num_boost_round=rounds,
            callbacks=[callback],
        )


def train_model_c(
    dataset_dir: Path,
    models_dir: Path,
    selection: Selection,
    *,
    inventory_dir: Path | None = None,
    rental_dir: Path | None = None,
    rounds: int = DEFAULT_ROUNDS,
    progress: Callable[[Progress], None] | None = None,
    operator: Operator | None = None,
    tracking_dir: Path | None = None,
    share_drive: Path | None = None,
    run_id: str | None = None,
    expected_datasets: dict[str, str] | None = None,
    require_tracking: bool = False,
) -> Path:
    """Save one complete run with four model files, its feature encoding and held-out metrics."""
    report = progress if progress is not None else lambda event: None
    training = tuple(sorted(set(selection.training)))
    threads = min(4, os.cpu_count() or 1)
    created_at = datetime.now(timezone(timedelta(hours=9)))
    if run_id is None:
        run_id = f"run-{created_at:%Y%m%d-%H%M%S}-{uuid4().hex[:8]}"
    elif not re.fullmatch(r"run-[0-9]{8}-[0-9]{6}-[a-f0-9]{8}", run_id):
        raise ValueError("학습 실행 ID 형식을 확인하세요.")
    destination = models_dir / run_id
    if destination.exists():
        raise FileExistsError(f"이미 저장된 학습 실행입니다. {destination}")
    operator = operator if operator is not None else Operator.configured()
    params = {
        "algorithm": "lightgbm",
        "profile": selection.profile,
        "training_months": ",".join(training),
        "rounds": rounds,
        **LIGHTGBM_PARAMS,
        "num_threads": threads,
    }
    warning = None
    tracking = None

    @contextmanager
    def record_history():
        nonlocal tracking, warning
        try:
            yield
        except HISTORY_ERRORS as exc:
            if require_tracking:
                raise
            if tracking is not None:
                tracking.fail(exc)
            tracking = None
            warning = f"MLflow 기록·내보내기 실패 · {exc}"

    with ExitStack() as temporary:
        with record_history():
            tracking = temporary.enter_context(
                tracked_run(
                    tracking_dir or local_tracking_dir(),
                    run_id,
                    created_at,
                    operator,
                    params,
                )
            )
        if tracking is not None:
            tracking.stage = "data"
        if rounds < 1:
            raise ValueError("학습 반복 횟수는 1 이상이어야 합니다.")
        sources = output_profiles(dataset_dir).get(selection.profile, {})
        validation = validation_months(
            training, selection.validation_start, selection.validation_end, set(sources)
        )
        months = (*training, *validation)
        valid_start = date.fromisoformat(f"{validation[0]}-01")
        valid_end = month_end(validation[-1])
        if tracking is not None:
            with record_history():
                tracking.client.log_param(
                    tracking.id,
                    "validation_months",
                    ",".join(validation),
                    synchronous=True,
                )
        scratch = Path(
            temporary.enter_context(TemporaryDirectory(prefix="moduta-fit-"))
        )
        validation_sources = snapshot_validation_sources(sources, validation, scratch)
        target_basis = validate_target_basis(sources | validation_sources, months)
        columns = feature_columns(
            [sources[month][0] for month in training]
            + [validation_sources[month][0] for month in validation]
        )
        models_dir.mkdir(parents=True, exist_ok=True)
        publishing = temporary.enter_context(
            TemporaryDirectory(prefix=".fit-", dir=models_dir)
        )
        saved = Path(publishing) / run_id
        saved.mkdir()
        with duckdb.connect(
            config={
                "temp_directory": str(scratch),
                "memory_limit": duckdb_memory_limit(),
                "threads": threads,
            }
        ) as db:
            staged, counts, inputs = {}, {}, []
            for month in months:
                report(
                    Progress("data", f"{month} 학습셋 버전 기록·피처와 정답 결합 중")
                )
                staged[month] = scratch / f"{month}.parquet"
                snapshot = validation_sources.get(month)
                source = snapshot if snapshot is not None else sources[month]
                versions = file_versions(source)
                purpose = "training" if month in training else "validation"
                version = dataset_version(
                    selection.profile,
                    month,
                    sources[month],
                    dataset_dir,
                    purpose,
                    content_paths=snapshot,
                )
                if expected_datasets is not None and (
                    expected_datasets.get(month) != dataset_reference(version)["sha256"]
                ):
                    raise ValueError(f"품질 확인 이후 {month} 학습셋이 변경됐습니다.")
                inputs.append(version)
                cutoff = valid_start if month in training else valid_end
                counts[month] = stage_month(
                    db, source, staged[month], month, cutoff, columns
                )
                if file_versions(source) != versions:
                    raise ValueError(
                        f"학습 준비 중 {month} 입력 파일이 변경됐습니다. 다시 실행하세요."
                    )
            if tracking is not None:
                with record_history():
                    tracking.client.log_inputs(tracking.id, datasets=inputs)
            train_counts = {
                target: sum(counts[month][target] for month in training)
                for target in TARGETS
            }
            valid_counts = {
                target: sum(counts[month][target] for month in validation)
                for target in TARGETS
            }
            for period, totals in (("학습", train_counts), ("검증", valid_counts)):
                if empty := [
                    MODEL_LABELS[key] for key, rows in totals.items() if not rows
                ]:
                    raise ValueError(
                        f"{period}에 사용할 유효 정답이 없습니다. {', '.join(empty)}"
                    )

            if tracking is not None:
                tracking.stage = "fit"
            train_files = [str(staged[month]) for month in training]
            encoding = load_encoding(db, train_files, columns)
            fields, joins = encoded_sql(columns, encoding)
            categorical = [
                key for key in columns if key in encoding or key in CATEGORICAL_NUMBERS
            ]
            models = {}
            for index, target in enumerate(TARGETS):
                title = MODEL_LABELS[target]
                report(
                    Progress("fit", f"{title} 학습 데이터 준비 중", index, index / 4)
                )

                def fit_progress(env, title=title, index=index):
                    iteration = env.iteration + 1
                    if iteration == 1 or iteration % 10 == 0 or iteration == rounds:
                        report(
                            Progress(
                                "fit",
                                f"{title} · {iteration}/{rounds} 반복",
                                index,
                                (index + iteration / rounds) / 4,
                            )
                        )

                model = fit_regressor(
                    db,
                    train_files,
                    train_counts[target],
                    target,
                    columns,
                    categorical,
                    fields,
                    joins,
                    rounds,
                    threads,
                    fit_progress,
                )
                (saved / f"{target}.txt").write_text(
                    model.model_to_string(), encoding="utf-8", newline="\n"
                )
                models[target] = model

            if tracking is not None:
                tracking.stage = "score"
            metrics = evaluate_months(
                db,
                {month: validation_sources[month][0] for month in validation},
                staged,
                validation,
                lightgbm_scoring(fields, joins, len(columns), models, threads),
                inventory_dir,
                lambda month: report(
                    Progress("score", f"{month} 검증 지표와 기준 모델 계산 중", 4, 1)
                ),
                rental_dir=rental_dir,
                drive_root=share_drive,
            )

        if tracking is not None:
            tracking.stage = "save"
        report(Progress("save", "모델과 검증 결과 저장 중", 4, 1))
        manifest = {
            "schema_version": 1,
            "run_id": run_id,
            "mlflow_run_id": tracking.id if tracking is not None else None,
            "operator_id": operator.id or None,
            "operator_name": operator.name or None,
            "algorithm": "lightgbm",
            "created_at_kst": created_at.isoformat(timespec="seconds"),
            "profile": selection.profile,
            "training_months": training,
            "validation_months": validation,
            "target_basis": target_basis,
            "rounds": rounds,
            "feature_columns": columns,
            "categorical": categorical,
            "category_values": encoding,
            "training_rows": train_counts,
            "datasets": [dataset_reference(item) for item in inputs],
            "models": {target: f"{target}.txt" for target in TARGETS},
        }
        metrics = {
            "run_id": run_id,
            "profile": selection.profile,
            **metrics,
        }
        for name, content in (("manifest", manifest), ("metrics", metrics)):
            (saved / f"{name}.json").write_text(
                json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False),
                encoding="utf-8",
            )
        if tracking is not None:
            tracking.stage = "tracking"
            with record_history():
                tracking.finish(saved, metrics, train_counts)
            if tracking is not None:
                tracking.stage = "save"
            else:
                (saved / "run.json").unlink(missing_ok=True)
        saved.rename(destination)
    if share_drive is not None and warning is None:
        try:
            publish_run(destination, share_drive)
        except (OSError, ValueError) as exc:
            warning = f"공유 Drive 게시 실패 · {exc}"
    message = f"학습과 검증 완료 · {run_id}"
    if warning:
        message += f" · 로컬 모델 저장됨 · {warning}"
    elif share_drive is not None:
        message += " · 공유 Drive 게시 완료"
    report(Progress("done", message, 4, 1))
    return destination


def load_reports(models_dir: Path) -> dict[str, dict]:
    reports = {}
    for folder in sorted(models_dir.glob("run-*"), reverse=True):
        try:
            content = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
            if (
                content["run_id"] == folder.name
                and content["monthly"]
                and content["overall"]
            ):
                content["target_basis"] = read_target_basis(folder / "manifest.json")
                reports[folder.name] = content
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/training_sets"))
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--train-months", nargs="+", required=True)
    parser.add_argument("--validation-start", required=True)
    parser.add_argument("--validation-end", required=True)
    parser.add_argument("--inventory-dir", type=Path)
    parser.add_argument(
        "--rental-dir", type=Path, help="기준 모델용 월별 10분 대여·반납 집계 폴더"
    )
    parser.add_argument(
        "--drive-root", type=Path, help="완료 실행을 게시할 공유 Drive bike-ai 폴더"
    )
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    args = parser.parse_args()
    selection = Selection(
        args.profile,
        tuple(args.train_months),
        args.validation_start,
        args.validation_end,
    )
    drive_root = args.drive_root
    if drive_root is None and (configured_drive := os.environ.get("MODUTA_DRIVE_ROOT")):
        drive_root = Path(configured_drive)
    try:
        output = train_model_c(
            args.dataset_dir,
            args.models_dir,
            selection,
            inventory_dir=args.inventory_dir,
            rental_dir=args.rental_dir,
            rounds=args.rounds,
            progress=lambda event: print(event.message, flush=True),
            share_drive=drive_root,
        )
    except (*HISTORY_ERRORS, ValueError, duckdb.Error, lgb.basic.LightGBMError) as exc:
        parser.exit(1, f"오류: {exc}\n")
    print(output)


if __name__ == "__main__":
    main()
