"""Train and evaluate Model C from a single profile of generated monthly datasets."""

import argparse
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import duckdb
import lightgbm as lgb
import numpy as np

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
    stage_month,
    validate_target_basis,
    validation_months,
)
from ai_backend.training.model_c_metrics import (
    feature_batch,
    score_flows,
    score_inventory,
    summarize,
)

MODEL_LABELS = {
    "rental_0_30": "0~30분 대여",
    "return_0_30": "0~30분 반납",
    "rental_30_60": "30~60분 대여",
    "return_30_60": "30~60분 반납",
}
DEFAULT_ROUNDS = 120
DEFAULT_MODELS_DIR = Path("data/models/model_c")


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
    scratch: Path,
    rounds: int,
    threads: int,
    callback: Callable,
) -> lgb.Booster:
    # 원시 행 전체를 pandas에 적재하지 않고 디스크 배열로 옮긴 후 LightGBM에 전달합니다.
    matrix = np.memmap(
        scratch / "features.f32",
        mode="w+",
        dtype=np.float32,
        shape=(count, len(columns)),
    )
    labels = np.memmap(
        scratch / "labels.f32", mode="w+", dtype=np.float32, shape=(count,)
    )
    data = db.sql(
        f"SELECT {fields}, x.target_{target} FROM read_parquet(?) x {joins} "
        f"WHERE x.target_{target} IS NOT NULL",
        params=[files],
    )
    offset = 0
    for batch in data.to_arrow_reader(BATCH_ROWS):
        end = offset + batch.num_rows
        matrix[offset:end] = feature_batch(batch, len(columns))
        labels[offset:end] = batch.column(len(columns)).to_numpy(zero_copy_only=False)
        offset = end
    return lgb.train(
        {
            "objective": "regression_l1",
            "metric": "mae",
            "seed": 42,
            "num_threads": threads,
            "force_col_wise": True,
            "verbosity": -1,
            "min_data_in_leaf": 20,
        },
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
    rounds: int = DEFAULT_ROUNDS,
    progress: Callable[[Progress], None] | None = None,
) -> Path:
    """Save one complete run with four model files, its feature encoding and held-out metrics."""
    if rounds < 1:
        raise ValueError("학습 반복 횟수는 1 이상이어야 합니다.")
    report = progress if progress is not None else lambda event: None
    sources = output_profiles(dataset_dir).get(selection.profile, {})
    training = tuple(sorted(set(selection.training)))
    validation = validation_months(
        training, selection.validation_start, selection.validation_end, set(sources)
    )
    months = (*training, *validation)
    target_basis = validate_target_basis(sources, months)
    valid_start = date.fromisoformat(f"{validation[0]}-01")
    valid_end = month_end(validation[-1])
    columns = feature_columns([sources[month][0] for month in months])
    threads = min(4, os.cpu_count() or 1)
    created_at = datetime.now(timezone(timedelta(hours=9)))
    run_id = f"run-{created_at:%Y%m%d-%H%M%S}-{uuid4().hex[:8]}"
    models_dir.mkdir(parents=True, exist_ok=True)
    destination = models_dir / run_id

    with (
        TemporaryDirectory(prefix="moduta-fit-") as temp,
        TemporaryDirectory(
            prefix=".fit-",
            dir=models_dir,
        ) as publishing,
    ):
        scratch, saved = Path(temp), Path(publishing) / run_id
        saved.mkdir()
        with duckdb.connect(
            config={
                "temp_directory": str(scratch),
                "memory_limit": "1GB",
                "threads": threads,
            }
        ) as db:
            staged, counts = {}, {}
            for month in months:
                report(Progress("data", f"{month} 피처와 정답 결합·검증 중"))
                staged[month] = scratch / f"{month}.parquet"
                cutoff = valid_start if month in training else valid_end
                counts[month] = stage_month(
                    db, sources[month], staged[month], month, cutoff, columns
                )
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
                    scratch,
                    rounds,
                    threads,
                    fit_progress,
                )
                model.save_model(str(saved / f"{target}.txt"))
                models[target] = model

            monthly, totals, inventory_notes = {}, {}, []
            for month in validation:
                report(Progress("score", f"{month} 검증 데이터로 MAE 계산 중", 4, 1))
                scores = score_flows(
                    db, str(staged[month]), fields, joins, len(columns), models, threads
                )
                try:
                    scores["inventory_60"] = score_inventory(
                        db,
                        inventory_dir,
                        sources[month][0],
                        month,
                        valid_end,
                        fields,
                        joins,
                        len(columns),
                        models,
                        threads,
                    )
                except (duckdb.Error, OSError) as exc:
                    inventory_notes.append(
                        f"{month} 실측 재고를 읽지 못했습니다. {exc}"
                    )
                monthly[month] = summarize(scores)
                for key, (loss, count) in scores.items():
                    old_loss, old_count = totals.get(key, (0.0, 0))
                    totals[key] = old_loss + loss, old_count + count

        report(Progress("save", "모델과 검증 결과 저장 중", 4, 1))
        manifest = {
            "run_id": run_id,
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
            "models": {target: f"{target}.txt" for target in TARGETS},
        }
        metrics = {
            "run_id": run_id,
            "profile": selection.profile,
            "monthly": monthly,
            "overall": summarize(totals),
            "inventory_notes": inventory_notes,
        }
        for name, content in (("manifest", manifest), ("metrics", metrics)):
            (saved / f"{name}.json").write_text(
                json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False),
                encoding="utf-8",
            )
        saved.rename(destination)
    report(Progress("done", "학습과 검증 완료", 4, 1))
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
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    args = parser.parse_args()
    selection = Selection(
        args.profile,
        tuple(args.train_months),
        args.validation_start,
        args.validation_end,
    )
    try:
        output = train_model_c(
            args.dataset_dir,
            args.models_dir,
            selection,
            inventory_dir=args.inventory_dir,
            rounds=args.rounds,
            progress=lambda event: print(event.message, flush=True),
        )
    except (OSError, ValueError, duckdb.Error, lgb.basic.LightGBMError) as exc:
        parser.exit(1, f"오류: {exc}\n")
    print(output)


if __name__ == "__main__":
    main()
