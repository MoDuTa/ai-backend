"""Prepare a reusable local view of the monthly data for a Model C run."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from functools import cached_property
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

import duckdb
import numpy as np
import pyarrow as pa
from mlflow.entities import DatasetInput

from ai_backend.duckdb_config import duckdb_memory_limit
from ai_backend.features import local_data
from ai_backend.features.daejeon_periods import SPLIT_END, check_training_periods, split
from ai_backend.features.data_versions import file_versions
from ai_backend.features.monthly_quality import read_report
from ai_backend.features.regions import (
    DAEJEON,
    SEOUL,
    artifact_region,
    regional_output,
    training_region,
)
from ai_backend.features.sharing_policy import input_local_only, restricted
from ai_backend.scratch import check_space, scratch_root
from ai_backend.training.build_targets import RECORDED_TARGET_BASIS
from ai_backend.training.model_c_data import (
    BATCH_ROWS,
    CATEGORICAL_NUMBERS,
    TARGETS,
    encoded_sql,
    feature_columns,
    identifier,
    load_encoding,
    month_end,
    snapshot_validation_sources,
    stage_month,
    validate_target_basis,
    validation_months,
)
from ai_backend.training.model_c_metrics import feature_batch
from ai_backend.training.run_history import dataset_reference, dataset_version


@dataclass(frozen=True)
class PreparedModelCData:
    """Staged files and category tables are valid only inside the preparation context."""

    db: duckdb.DuckDBPyConnection
    columns: tuple[str, ...]
    staged: dict[str, Path]
    train_files: list[str]
    validation_features: dict[str, Path]
    training_rows: dict[str, int]
    validation_rows: dict[str, int]
    target_basis: str
    inputs: list[DatasetInput]
    encoding: dict[str, list[str]]
    categorical: list[str]
    local_only: bool
    region: str = SEOUL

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

    @property
    def encoded_projection(self) -> tuple[str, str]:
        return encoded_sql(self.columns, self.encoding)

    def training_batches(self, target: str) -> pa.RecordBatchReader:
        """Stream encoded features and observed labels for one regression target."""
        if target not in TARGETS:
            raise ValueError(f"지원하지 않는 Model C 정답입니다. {target}")
        fields, joins = self.encoded_projection
        rows = self.db.sql(
            f"SELECT {fields}, x.target_{target} FROM read_parquet(?) x {joins} "
            f"WHERE x.target_{target} IS NOT NULL",
            params=[self.train_files],
        )
        return rows.to_arrow_reader(BATCH_ROWS)

    @contextmanager
    def training_matrix(
        self, target: str, *, label_dtype: type = np.float32
    ) -> Iterator[tuple[np.memmap, np.memmap]]:
        """Stage one target on disk, using the same category codes as validation."""
        if target not in TARGETS:
            raise ValueError(f"지원하지 않는 Model C 정답입니다. {target}")
        count = self.training_rows[target]
        if count == 0:
            raise ValueError(f"{target} 학습에 사용할 정답이 없습니다.")
        width = len(self.columns)
        folder = scratch_root()
        row_bytes = (
            width * np.dtype(np.float32).itemsize + np.dtype(label_dtype).itemsize
        )
        check_space(folder, count * row_bytes)
        # 임시 파일은 타깃마다 닫는다. 여러 달의 배열을 RAM에 한꺼번에 쌓지 않는다.
        with TemporaryFile(dir=folder) as x_file, TemporaryFile(dir=folder) as y_file:
            matrix = np.memmap(
                x_file, mode="w+", dtype=np.float32, shape=(count, width)
            )
            labels = np.memmap(y_file, mode="w+", dtype=label_dtype, shape=(count,))
            offset = 0
            with self.training_batches(target) as batches:
                for batch in batches:
                    end = offset + batch.num_rows
                    if end > count:
                        raise ValueError(f"{target} 학습 행 수가 준비 기록과 다릅니다.")
                    matrix[offset:end] = feature_batch(batch, width)
                    labels[offset:end] = batch.column(width).to_numpy(
                        zero_copy_only=False
                    )
                    offset = end
            if offset != count:
                raise ValueError(f"{target} 학습 행 수가 준비 기록과 다릅니다.")
            yield matrix, labels


def model_dataset_dir(
    root: Path, region: str, inventory_dir: Path | None, rental_dir: Path | None
) -> Path:
    """학습과 재검증에서 기본 로컬 루트 또는 직접 선택한 지역 폴더를 받는다."""
    if region == DAEJEON:
        if inventory_dir is not None or rental_dir is not None:
            raise ValueError("대전은 서울 전용 재고·기준 모델 경로를 사용할 수 없습니다.")
        local = regional_output(root, region)
        if local.is_dir():
            return local
    return root


def check_month_manifest(
    path: Path, month: str, region: str, basis: str, dataset_id: str
) -> None:
    """목록 조회 이후 교체된 파일도 실제 결합할 시점에 다시 확인한다."""
    info = read_report(path, preserve_io=True)
    if artifact_region(info) != region or info.get("month", month) != month:
        raise ValueError(f"{month} 학습셋의 지역 또는 월이 요청과 다릅니다.")
    if info.get("target_basis") != basis:
        raise ValueError(f"{month} 학습셋의 정답 기준이 바뀌었습니다.")
    if region == DAEJEON:
        if info.get("dataset_id", dataset_id) != dataset_id:
            raise ValueError(f"{month} 타슈 학습셋의 체크섬이 기록과 다릅니다.")
        if (
            basis != RECORDED_TARGET_BASIS
            or info.get("include_estimated_zeros")
            or info.get("split", split(month)) != split(month)
            or info.get("gap_policy", "within_split") != "within_split"
        ):
            raise ValueError(f"{month} 대전은 분할별 기록 기반 정답만 지원합니다.")


@contextmanager
def prepare_model_c_data(
    dataset_dir: Path,
    profile: str,
    sources: dict[str, tuple[Path, Path]],
    training: tuple[str, ...],
    validation: tuple[str, ...],
    *,
    threads: int,
    region: str = SEOUL,
    progress: Callable[[str], None] | None = None,
    expected_datasets: dict[str, str] | None = None,
) -> Iterator[PreparedModelCData]:
    """Join the selected split once; keep all validation features for inventory scoring."""
    if not validation or validation != validation_months(
        training, validation[0], validation[-1], set(sources)
    ):
        raise ValueError("검증 월은 학습 기간 이후의 연속된 월이어야 합니다.")
    training_region(region)
    months = (*training, *validation)
    valid_start = date.fromisoformat(f"{validation[0]}-01")
    valid_end = month_end(validation[-1])
    if region == DAEJEON:
        check_training_periods(training, validation)
        # 검증을 8월부터 선택해도 6월 정답에 7월 거래를 사용하지 않는다.
        valid_start = min(valid_start, SPLIT_END["train"])
    with TemporaryDirectory(prefix="moduta-fit-", dir=scratch_root()) as tmp:
        scratch = Path(tmp)
        snapshots = snapshot_validation_sources(sources, validation, scratch)
        local_sources = sources | snapshots
        target_basis = validate_target_basis(local_sources, months)
        columns = feature_columns([local_sources[month][0] for month in months])
        if ("elevation_m" in columns) != local_data.local_profile(profile):
            raise ValueError("대여소 고도 열과 로컬 전용 피처 조합이 일치하지 않습니다.")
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
                dataset_id = dataset_reference(version)["sha256"]
                if expected_datasets is not None and expected_datasets.get(month) != dataset_id:
                    raise ValueError(f"품질 확인 이후 {month} 학습셋이 변경됐습니다.")
                check_month_manifest(files[-1], month, region, target_basis, dataset_id)
                inputs.append(version)
                counts[month] = stage_month(
                    db,
                    source,
                    staged[month],
                    month,
                    valid_start if month in training else valid_end,
                    columns,
                    region=region,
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
                    for target in TARGETS
                }

            yield PreparedModelCData(
                region=region,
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
