"""Prepare a reusable local view of the monthly data for a Model C run."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
from mlflow.entities import DatasetInput

from ai_backend.duckdb_config import duckdb_memory_limit
from ai_backend.features import local_data
from ai_backend.features.data_versions import file_versions
from ai_backend.features.sharing_policy import input_local_only, restricted
from ai_backend.scratch import scratch_root
from ai_backend.training.model_c_data import (
    CATEGORICAL_NUMBERS,
    feature_columns,
    identifier,
    load_encoding,
    period_cutoffs,
    snapshot_validation_sources,
    stage_month,
    validate_target_basis,
    validation_months,
)
from ai_backend.training.prediction_horizons import DEFAULT_HORIZON, PredictionHorizon
from ai_backend.training.run_history import dataset_reference, dataset_version
from ai_backend.training.target_data import TargetData


@dataclass(frozen=True)
class PreparedModelCData(TargetData):
    """Staged files and category tables are valid only inside the preparation context."""

    staged: dict[str, Path]
    validation_features: dict[str, Path]
    validation_rows: dict[str, int]
    target_basis: str
    inputs: list[DatasetInput]
    local_only: bool

    @cached_property
    def xgboost_categories(self) -> dict[str, list]:
        """JSON-compatible native labels fitted exclusively on this training split."""
        categories = dict(self.encoding)
        for column in self.categorical:
            if column in categories:
                continue
            field = identifier(column)
            values = self.db.sql(
                f"SELECT DISTINCT {field} FROM read_parquet(?) "
                f"WHERE {field} IS NOT NULL ORDER BY {field}",
                params=[self.train_files],
            ).fetchall()
            if any(int(value) != value for (value,) in values):
                raise ValueError(f"XGBoost 정수 범주형 열의 값을 확인하세요: {column}")
            categories[column] = [int(value) for (value,) in values]
        return categories


@contextmanager
def prepare_model_c_data(
    dataset_dir: Path,
    profile: str,
    sources: dict[str, tuple[Path, Path]],
    training: tuple[str, ...],
    validation: tuple[str, ...],
    *,
    threads: int,
    horizon: PredictionHorizon = DEFAULT_HORIZON,
    progress: Callable[[str], None] | None = None,
    expected_datasets: dict[str, str] | None = None,
) -> Iterator[PreparedModelCData]:
    """Join the selected split once; keep all validation features for inventory scoring."""
    if not validation or validation != validation_months(
        training, validation[0], validation[-1], set(sources)
    ):
        raise ValueError("검증 월은 학습 기간 이후의 연속된 월이어야 합니다.")
    months = (*training, *validation)
    # 학습 마지막 월과 검증 첫 월이 연속이어도 두 기간은 이어 붙이지 않는다.
    cutoffs = period_cutoffs(training) | period_cutoffs(validation)
    with TemporaryDirectory(prefix="moduta-fit-", dir=scratch_root()) as tmp:
        scratch = Path(tmp)
        snapshots = snapshot_validation_sources(sources, validation, scratch)
        local_sources = sources | snapshots
        target_basis = validate_target_basis(local_sources, months)
        columns = feature_columns([local_sources[month][0] for month in months])
        if ("elevation_m" in columns) != local_data.local_profile(profile):
            raise ValueError(
                "대여소 고도 열과 로컬 전용 피처 조합이 일치하지 않습니다."
            )
        with duckdb.connect(
            config={
                "temp_directory": str(scratch),
                "memory_limit": duckdb_memory_limit(),
                "threads": threads,
            }
        ) as db:
            staged, counts, inputs = {}, {}, []
            local_only = restricted(profile)
            for month in months:
                if progress is not None:
                    progress(month)
                staged[month] = scratch / f"{month}.parquet"
                source = local_sources[month]
                # 검증 월은 사본을 사용한다. 학습 월은 공유 제한을 담은 manifest도 고정한다.
                files = (*source, source[1].with_name("manifest.json"))
                versions = file_versions(files)
                local_only = local_only or input_local_only(
                    source[1].parent, original_folder=sources[month][1].parent
                )
                version = dataset_version(
                    profile,
                    month,
                    sources[month],
                    dataset_dir,
                    "training" if month in training else "validation",
                    content_paths=snapshots.get(month),
                )
                if expected_datasets is not None and (
                    expected_datasets.get(month) != dataset_reference(version)["sha256"]
                ):
                    raise ValueError(f"품질 확인 이후 {month} 학습셋이 변경됐습니다.")
                inputs.append(version)
                counts[month] = stage_month(
                    db,
                    source,
                    staged[month],
                    month,
                    cutoffs[month],
                    columns,
                    horizon=horizon,
                )
                if file_versions(files) != versions:
                    raise ValueError(
                        f"학습 준비 중 {month} 입력 파일이 변경됐습니다. 다시 실행하세요."
                    )

            train_files = [str(staged[month]) for month in training]
            encoding = load_encoding(db, train_files, columns)

            def total_rows(selected: tuple[str, ...]) -> dict[str, int]:
                return {
                    target: sum(counts[m][target] for m in selected)
                    for target in horizon.targets
                }

            yield PreparedModelCData(
                horizon=horizon,
                local_only=local_only,
                db=db,
                columns=columns,
                staged=staged,
                train_files=train_files,
                validation_features={
                    month: snapshots[month][0] for month in validation
                },
                training_rows=total_rows(training),
                validation_rows=total_rows(validation),
                target_basis=target_basis,
                inputs=inputs,
                encoding=encoding,
                categorical=[
                    key
                    for key in columns
                    if key in encoding or key in CATEGORICAL_NUMBERS
                ],
            )
