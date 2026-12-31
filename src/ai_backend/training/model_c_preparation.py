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
from ai_backend.features import local_data, target_bundle, unified
from ai_backend.features.daejeon_periods import check_training_periods, split
from ai_backend.features.data_versions import checksum, file_versions
from ai_backend.features.monthly_quality import read_report
from ai_backend.features.regions import (
    DAEJEON,
    SEOUL,
    artifact_region,
    regional_output,
    training_region,
)
from ai_backend.features.sharing_policy import input_local_only, restricted
from ai_backend.scratch import scratch_root
from ai_backend.training.build_targets import ESTIMATED_TARGET_BASIS
from ai_backend.training.daejeon_policy import BASES, LABELS
from ai_backend.training.feature_coverage import check_target_samples, period_report
from ai_backend.training.feature_selection import training_columns, training_groups
from ai_backend.training.model_c_data import (
    CATEGORICAL_NUMBERS,
    feature_columns,
    identifier,
    load_encoding,
    manifest_target_basis,
    period_cutoffs,
    snapshot_validation_sources,
    stage_month,
    validate_target_basis,
    validation_months,
)
from ai_backend.training.period_evidence import target_boundaries
from ai_backend.training.prediction_horizons import DEFAULT_HORIZON, PredictionHorizon
from ai_backend.training.queue_staging import staging_for
from ai_backend.training.run_history import dataset_reference, dataset_version
from ai_backend.training.seoul_weight import checked_weight
from ai_backend.training.target_data import TargetData
from ai_backend.training.tuning_control import StopCheck


@dataclass(frozen=True)
class PreparedModelCData(TargetData):
    """Staged files and category tables are valid only inside the preparation context."""

    staged: dict[str, Path]
    validation_features: dict[str, Path]
    validation_rows: dict[str, int]
    inputs: list[DatasetInput]
    local_only: bool
    target_boundaries: list[dict]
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
    path: Path,
    month: str,
    region: str,
    basis: str,
    dataset_id: str,
    horizon: PredictionHorizon = DEFAULT_HORIZON,
    policy=None,
) -> dict:
    """목록 조회 이후 교체된 파일도 실제 결합할 시점에 다시 확인한다."""
    info = target_bundle.choose(read_report(path, preserve_io=True), policy)
    if artifact_region(info) != region or info.get("month", month) != month:
        raise ValueError(f"{month} 학습셋의 지역 또는 월이 요청과 다릅니다.")
    if manifest_target_basis(info) != basis:
        raise ValueError(f"{month} 학습셋의 정답 기준이 바뀌었습니다.")
    if region == SEOUL and (basis in LABELS or "target_policy" in info):
        raise ValueError(f"{month} 서울 학습셋에 대전 정답 정책이 포함되어 있습니다.")
    if region == DAEJEON:
        columns = list(horizon.target_columns)
        windows = [f"{lo}_{hi}" for lo, hi in horizon.intervals]
        if (
            info.get("max_minutes", 60) != horizon.max_minutes
            or info.get("target_horizon_minutes", horizon.max_minutes) != horizon.max_minutes
            or info.get("target_columns", columns) != columns
            or info.get("target_windows", windows) != windows
        ):
            raise ValueError(f"{month} 대전 학습셋과 요청한 예측 시간·정답 구간이 다릅니다.")
        if info.get("dataset_id", dataset_id) != dataset_id:
            raise ValueError(f"{month} 타슈 학습셋의 체크섬이 기록과 다릅니다.")
        if (
            basis not in BASES.values()
            or info.get("include_estimated_zeros", False) is not (basis in LABELS)
            or info.get("split", split(month)) != split(month)
            or info.get("gap_policy", "within_split") != "within_split"
        ):
            raise ValueError(f"{month} 대전 분할과 정답 정책을 확인하세요. 기록 기반 A 또는 V4 기반 B·C가 필요합니다.")
    return info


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

    horizon: PredictionHorizon = DEFAULT_HORIZON,
    progress: Callable[[str], None] | None = None,
    expected_datasets: dict[str, str] | None = None,
    training_features: tuple[str, ...] | None = None,
    policy: str | None = None,
    seoul_weight: float = 1.0,
    check_stop: StopCheck | None = None,
    keep_legacy_grid: bool = False,
) -> Iterator[PreparedModelCData]:
    """Join the selected split once; keep all validation features for inventory scoring."""
    if not validation or validation != validation_months(
        training, validation[0], validation[-1], set(sources)
    ):
        raise ValueError("검증 월은 학습 기간 이후의 연속된 월이어야 합니다.")
    training_region(region)
    groups = training_groups(training_features, region)
    months = (*training, *validation)
    if region == DAEJEON:
        check_training_periods(training, validation)
    if check_stop:
        check_stop(force=True)
    sources = target_bundle.select_sources(sources, months, policy)
    coverage = None
    if profile.startswith(unified.PREFIX):
        coverage = period_report(dataset_dir / profile, training, validation, policy)
        # 생략한 전체 열 모드는 NULL 열도 보존한다. 명시적으로 선택한 묶음만 검사한다.
        if groups is not None:
            coverage.check(groups)
    # 학습 마지막 월과 검증 첫 월이 연속이어도 두 기간은 이어 붙이지 않는다.
    cutoffs = period_cutoffs(training) | period_cutoffs(validation)
    # 분할 경계가 달라지면 같은 월의 정답도 달라진다. 기존 결합 파일을 먼저 비운다.
    split_key = (
        dataset_dir.resolve(), region, profile, horizon, tuple(training), tuple(validation)
    )
    with (
        staging_for(split_key) as cache,
        TemporaryDirectory(prefix="moduta-fit-", dir=scratch_root()) as tmp,
    ):
        scratch = Path(tmp)
        if check_stop:
            check_stop(force=True)
        snapshots = snapshot_validation_sources(
            sources, validation, scratch, check_stop=check_stop
        )
        if check_stop:
            check_stop(force=True)
        local_sources = sources | snapshots
        target_basis = validate_target_basis(local_sources, months, policy)
        seoul_weight = checked_weight(
            seoul_weight, estimated=region == SEOUL and target_basis == ESTIMATED_TARGET_BASIS
        )
        available_columns = feature_columns([local_sources[month][0] for month in months])
        # 사용하지 않는 열도 학습셋 전체의 공유 제한 및 원본 검사를 유지한다.
        columns = available_columns
        if ("elevation_m" in available_columns) != local_data.local_profile(profile):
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
                if check_stop:
                    check_stop(force=True)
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
                    content_paths=snapshots.get(month), policy=policy,
                )
                dataset_id = dataset_reference(version)["sha256"]
                if expected_datasets is not None and expected_datasets.get(month) != dataset_id:
                    raise ValueError(f"품질 확인 이후 {month} 학습셋이 변경됐습니다.")
                info = check_month_manifest(
                    files[-1], month, region, target_basis, dataset_id, horizon, policy
                )
                unified.validate_manifest(info, profile)
                if coverage:
                    unified.validate_fields(source[0], info["unified_schema"])
                if coverage and (dataset_id != coverage.datasets[month] or info["max_minutes"] != horizon.max_minutes):
                    raise ValueError(f"{month} 공통 학습셋 또는 예측 시간 판본이 변경됐습니다.")
                if groups is not None:
                    selected = training_columns(
                        available_columns, info, groups, month,
                        keep_legacy_grid=keep_legacy_grid,
                    )
                    if inputs and selected != columns:
                        raise ValueError(f"{month} 월별 학습 피처 구성이 다릅니다.")
                    columns = selected
                inputs.append(version)
                # 원본과 검증용 사본은 매번 새로 확인한다. 재사용 대상은 결합 결과뿐이다.
                key = None
                cached = None
                staged_columns = columns
                # 가중치 값은 학습 시 계산한다. 표식 유무가 같은 결합본만 재사용한다.
                keep_weight_markers = month in training and seoul_weight != 1.0
                if cache is not None:
                    if local_only:
                        cache.discard(month)
                    else:
                        key = (
                            dataset_id, checksum(files[-1]), available_columns,
                            target_basis, cutoffs[month], keep_weight_markers,
                        )
                        cached = cache.lookup(month, key, columns)
                        if cached is None:
                            # 뒤 실험의 열은 임시 Parquet에만 둔다. 행렬과 인코딩은
                            # 현재 실험의 columns로 한정한다.
                            staged_columns = cache.projection(month, info, available_columns, columns)
                if cached is not None:
                    staged[month] = cache.path(month)
                    counts[month] = cached
                else:
                    if check_stop:
                        check_stop(force=True)
                    counts[month] = stage_month(
                        db,
                        source,
                        staged[month],
                        month,
                        cutoffs[month],
                        staged_columns,
                        region=region,
                        horizon=horizon, policy=policy,
                        keep_weight_markers=keep_weight_markers,
                    )
                if file_versions(files) != versions:
                    raise ValueError(
                        f"학습 준비 중 {month} 입력 파일이 변경됐습니다. 다시 실행하세요."
                    )
                if check_stop:
                    check_stop(force=True)
                if cache is not None and key is not None and cached is None:
                    staged[month] = cache.remember(
                        month, key, staged[month], counts[month], staged_columns
                    )

            train_files = [str(staged[month]) for month in training]
            if coverage and groups is not None:
                check_target_samples(db, train_files, horizon.target_columns, groups, info["unified_schema"])
            if check_stop:
                check_stop(force=True)
            encoding = load_encoding(db, train_files, columns)
            if check_stop:
                check_stop(force=True)

            def total_rows(selected: tuple[str, ...]) -> dict[str, int]:
                return {
                    target: sum(counts[m][target] for m in selected)
                    for target in horizon.targets
                }

            yield PreparedModelCData(
                check_stop=check_stop,
                region=region,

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
                seoul_weight=seoul_weight,
                target_boundaries=(
                    target_boundaries(
                        db,
                        staged,
                        cutoffs,
                        training,
                        horizon.intervals,
                        estimates=(
                            "seoul" if target_basis == ESTIMATED_TARGET_BASIS
                            else "daejeon" if target_basis in LABELS else None
                        ),
                    )
                    if horizon.max_minutes == 120
                    else []
                ),
                inputs=inputs,
                encoding=encoding,
                categorical=[
                    key
                    for key in columns
                    if key in encoding or key in CATEGORICAL_NUMBERS
                ],
            )
