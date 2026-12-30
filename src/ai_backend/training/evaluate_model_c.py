"""Re-evaluate a saved Model C run on monthly data without fitting it again."""

import json
import os
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from uuid import uuid4

import duckdb
import sklearn
from mlflow.entities import DatasetInput

from ai_backend.duckdb_config import duckdb_memory_limit
from ai_backend.features import local_data
from ai_backend.features.daejeon_periods import check_training_periods, split
from ai_backend.features.dataset_catalog import output_profiles
from ai_backend.features.monthly_quality import read_report
from ai_backend.features.profile_versions import (
    LEGACY_ESTIMATED_SUFFIX,
    LEGACY_ESTIMATED_TARGET_BASIS,
)
from ai_backend.features.publish_directory import publish_directory
from ai_backend.features.regions import (
    DAEJEON,
    SEOUL,
    artifact_region,
    evaluation_dir,
    regional_output,
)
from ai_backend.features.sharing_policy import NOTICE, input_local_only, run_local_only
from ai_backend.local_job import local_job
from ai_backend.scratch import scratch_root
from ai_backend.training import daejeon_policy
from ai_backend.training.catboost_adapter import catboost_scoring
from ai_backend.training.evaluation_context import (
    FLOW_SCORING_VERSION,
    comparison_context,
)
from ai_backend.training.lightgbm_io import load_lightgbm_model
from ai_backend.training.model_c_data import (
    CATEGORICAL_NUMBERS,
    TEXT_CATEGORIES,
    encoded_sql,
    feature_columns,
    install_encoding,
    month_end,
    read_target_basis,
    snapshot_validation_sources,
    stage_month,
    validate_target_basis,
    validation_months,
)
from ai_backend.training.model_c_metrics import (
    ScoringFeatures,
    evaluate_months,
    lightgbm_scoring,
    normalize_selection_metric,
)
from ai_backend.training.model_c_preparation import (
    check_month_manifest,
    model_dataset_dir,
)
from ai_backend.training.model_catalog import ALGORITHMS, ModelRun, read_model_run
from ai_backend.training.random_forest_adapter import random_forest_scoring
from ai_backend.training.random_forest_io import load_random_forest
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
from ai_backend.training.seoul_weight import saved_weight, weight_metadata
from ai_backend.training.tuning_comparison import comparison_model
from ai_backend.training.xgboost_adapter import xgboost_scoring


def saved_categories(run: ModelRun) -> tuple[str, ...]:
    values = run.manifest.get("categorical", [])
    if (
        not isinstance(values, list)
        or not all(isinstance(value, str) and value in run.columns for value in values)
        or len(set(values)) != len(values)
    ):
        raise ValueError("모델의 범주형 컬럼 정보를 확인할 수 없습니다.")
    return tuple(values)


def _saved_encoding(run: ModelRun) -> dict[str, list[str]]:
    encoding = run.manifest.get("category_values")
    required = set(TEXT_CATEGORIES).intersection(run.columns)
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
        raise ValueError(
            f"{ALGORITHMS[run.algorithm]} 학습에 사용한 범주 코드가 필요합니다."
        )
    return encoding


def restore_random_forest(
    db: duckdb.DuckDBPyConnection,
    run: ModelRun,
    threads: int,
) -> ScoringFeatures:
    version = run.manifest.get("random_forest_version")
    if version != sklearn.__version__:
        raise ValueError(
            f"Random Forest 학습 환경과 scikit-learn 버전이 다릅니다. "
            f"학습 {version}, 현재 {sklearn.__version__}"
        )
    run_id = run.manifest.get("run_id")
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("Random Forest 학습 실행 ID가 필요합니다.")
    encoding = _saved_encoding(run)
    expected = {
        name for name in run.columns if name in encoding or name in CATEGORICAL_NUMBERS
    }
    if set(saved_categories(run)) != expected:
        raise ValueError("Random Forest 범주형 컬럼 정보가 피처와 다릅니다.")
    models = {
        target: load_random_forest(path, run_id, target, run.columns, encoding)
        for target, path in run.files.items()
    }
    install_encoding(db, encoding)
    fields, joins = encoded_sql(run.columns, encoding)
    return random_forest_scoring(fields, joins, len(run.columns), models, threads)


def restore_lightgbm(
    db: duckdb.DuckDBPyConnection,
    run: ModelRun,
    threads: int,
) -> ScoringFeatures:
    encoding = _saved_encoding(run)
    models = {target: load_lightgbm_model(path) for target, path in run.files.items()}
    if any(tuple(model.feature_name()) != run.columns for model in models.values()):
        raise ValueError("LightGBM 모델과 manifest의 피처 순서가 다릅니다.")
    install_encoding(db, encoding)
    fields, joins = encoded_sql(run.columns, encoding)
    return lightgbm_scoring(fields, joins, len(run.columns), models, threads)


def restore_catboost(run: ModelRun, threads: int) -> ScoringFeatures:
    from catboost import CatBoostError, CatBoostRegressor

    models = {}
    for target, path in run.files.items():
        try:
            with path.open("rb") as stream:
                models[target] = CatBoostRegressor().load_model(stream=stream)
        except CatBoostError as exc:
            raise ValueError(f"CatBoost 모델을 읽을 수 없습니다. {exc}") from exc
    return catboost_scoring(
        run.columns,
        saved_categories(run),
        models,
        threads,
        missing_token=run.manifest.get("category_missing_token"),
        encoding=run.manifest.get("category_encoding"),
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
    models = {}
    for target, path in run.files.items():
        model = xgb.Booster(params={"device": "cpu", "nthread": threads})
        try:
            model.load_model(bytearray(path.read_bytes()))
        except xgb.core.XGBoostError as exc:
            raise ValueError(f"XGBoost 모델을 읽을 수 없습니다. {exc}") from exc
        models[target] = model
    return xgboost_scoring(
        run.columns,
        categories,
        models,
        threads,
        verify_categories="xgboost_version" in run.manifest
        and "training_settings" in run.manifest,
    )


def model_selection_months(run: ModelRun) -> tuple[str, ...]:
    """Include months used to select settings in an originating tuning study."""
    return tuple(sorted(set(run.validation_months).union(run.tuning_validation_months)))


def allowed_evaluation_month(region: str, month: str, kind: str) -> bool:
    """타슈의 검증·독립 테스트 기간은 학습 월 선택과 관계없이 고정한다."""
    if region == SEOUL:
        return True
    return split(month) == ("test" if kind == "independent_test" else "validation")


def evaluation_months(
    run: ModelRun,
    start: str,
    end: str,
    available: set[str],
    evaluation_kind: str = "revalidation",
) -> tuple[str, ...]:
    """Check calendar boundaries without requiring access to the old training files."""
    if evaluation_kind not in ("revalidation", "independent_test"):
        raise ValueError(f"지원하지 않는 평가 구분입니다. {evaluation_kind}")
    if evaluation_kind == "independent_test":
        if run.manifest.get(
            "target_basis"
        ) == LEGACY_ESTIMATED_TARGET_BASIS or run.profile.endswith(
            LEGACY_ESTIMATED_SUFFIX
        ):
            raise ValueError(
                "추정 0건 v1 모델의 독립 테스트는 지원하지 않습니다. "
                "기간 경계를 적용한 v2 학습셋으로 다시 학습하세요."
            )
        reserved = model_selection_months(run)
        if not run.training_months or not reserved:
            raise ValueError(
                "학습 월과 모델 선택에 사용한 검증 월 기록이 있어야 독립 테스트를 실행할 수 있습니다."
            )
        if start <= reserved[-1]:
            raise ValueError(
                f"독립 테스트 시작 월은 모델 선택에 사용한 마지막 검증 월({reserved[-1]}) 이후여야 합니다."
            )
    months = validation_months(
        run.training_months, start, end, available | set(run.training_months)
    )
    if run.region == DAEJEON:
        check_training_periods(run.training_months, model_selection_months(run))
        if not all(
            allowed_evaluation_month(run.region, m, evaluation_kind) for m in months
        ):
            raise ValueError(
                "대전 재검증은 2025-07~12, 독립 테스트는 2026-01~06만 가능합니다."
            )
    return months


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
    if (
        snapshot.identity != run.identity
        or snapshot.manifest.get("target_basis") != run.manifest.get("target_basis")
        or snapshot.validation_months != run.validation_months
        or snapshot.tuning_validation_months != run.tuning_validation_months
        or snapshot.manifest.get("copied_validation_months")
        != run.manifest.get("copied_validation_months")
        or snapshot.manifest.get("selection_metric")
        != run.manifest.get("selection_metric")
        or snapshot.manifest.get("tuning_origin") != run.manifest.get("tuning_origin")
        or snapshot.manifest.get("period_evidence") != run.manifest.get("period_evidence")
        or comparison_model(snapshot.manifest) != comparison_model(run.manifest)
    ):
        raise ValueError(
            "목록 조회 후 모델 파일이 변경됐습니다. 모델 목록을 새로고침하세요."
        )
    return snapshot


def restore_target(db, model, threads, target):
    single = replace(model, files={target: model.files[target]})
    if model.algorithm == "lightgbm":
        return restore_lightgbm(db, single, threads)
    if model.algorithm == "random_forest":
        return restore_random_forest(db, single, threads)
    if model.algorithm == "catboost":
        return restore_catboost(single, threads)
    return restore_xgboost(single, threads)


@local_job()
def evaluate_saved_model(
    run: ModelRun,
    dataset_dir: Path,
    start: str,
    end: str,
    *,
    evaluation_kind: str = "revalidation",
    selection_metric: str | None = None,
    inventory_dir: Path | None = None,
    rental_dir: Path | None = None,
    progress: Callable[[str], None] | None = None,
    record_to: Path | None = None,
    operator: Operator | None = None,
    tracking_dir: Path | None = None,
    share_drive: Path | None = None,
) -> dict:
    dataset_dir = model_dataset_dir(dataset_dir, run.region, inventory_dir, rental_dir)
    private = local_data.local_profile(run.profile)
    if private:
        local_data.check_training_paths(
            dataset_dir / run.profile,
            record_to,
            tracking_dir or local_tracking_dir(),
            drive=share_drive,
        )
    sources = output_profiles(dataset_dir, region=run.region).get(run.profile, {})
    months = evaluation_months(run, start, end, set(sources), evaluation_kind)
    from ai_backend.features import target_bundle
    choice = target_bundle.policy_for(run.manifest)
    sources = target_bundle.select_sources(sources, months, choice)
    metric = normalize_selection_metric(
        run.manifest.get("selection_metric", "mae")
        if selection_metric is None
        else selection_metric
    )
    periods = {
        "evaluation_kind": evaluation_kind,
        "evaluation_months": list(months),
        "model_training_months": list(run.training_months),
        "model_validation_months": list(model_selection_months(run)),
    }
    # Old revalidation records used validation_months for the evaluated range.
    legacy_period = (
        {"validation_months": list(months)} if evaluation_kind == "revalidation" else {}
    )
    identity = run.identity
    threads = min(2, os.cpu_count() or 1)
    started = datetime.now(timezone(timedelta(hours=9)))
    evaluation_id = f"eval-{started:%Y%m%d-%H%M%S}-{uuid4().hex[:8]}"
    operator = operator if operator is not None else Operator.configured()
    policy = (
        daejeon_policy.metadata(run.manifest.get("target_basis"))
        if run.region == DAEJEON else {}
    )
    if choice and run.region == SEOUL:
        policy = {"selected_policy": choice, "target_policy_version": run.manifest["target_policy_version"]}
    policy.update(weight_metadata(saved_weight(run.manifest)))
    tracking_context = (
        tracked_run(
            tracking_dir or local_tracking_dir(),
            evaluation_id,
            started,
            operator,
            {
                "algorithm": run.algorithm,
                "region": run.region,
                "max_minutes": run.horizon.max_minutes,
                "model_count": run.horizon.model_count,
                "profile": run.profile,
                **policy,
                "selection_metric": metric,
                **{
                    key: ",".join(value) if isinstance(value, list) else value
                    for key, value in (periods | legacy_period).items()
                },
            },
            model_run_id=run.version,
            model_identity=identity,
            experiment=run.manifest,
        )
        if record_to is not None
        else nullcontext()
    )
    if progress:
        progress("저장된 모델 읽는 중")
    with (
        tracking_context as tracking,
        TemporaryDirectory(prefix="moduta-evaluate-", dir=scratch_root()) as temp,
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
        local_only = run_local_only(model.manifest) or any(
            input_local_only(paths[1].parent, original_folder=sources[month][1].parent)
            for month, paths in validation_sources.items()
        )
        if run.region == DAEJEON:
            target_basis = validate_target_basis(validation_sources, months, choice)
            if (
                read_target_basis(model.folder / "manifest.json") != target_basis
            ):
                raise ValueError(
                    "대전 모델과 평가 월의 정답 기준이 다릅니다. 같은 정책과 버전을 선택하세요."
                )
        elif evaluation_kind == "independent_test" or choice is not None:
            target_basis = validate_target_basis(validation_sources, months, choice)
            model_basis = model.manifest.get("target_basis")
            if model_basis is not None and model_basis != target_basis:
                raise ValueError(
                    "독립 테스트와 저장 모델의 정답 기준이 일치하지 않습니다."
                )
        else:
            target_bases = {
                read_target_basis(paths[1].with_name("manifest.json"))
                for paths in validation_sources.values()
            }
            target_basis = next(iter(target_bases)) if len(target_bases) == 1 else None
        available = feature_columns([validation_sources[month][0] for month in months])

        def scoring(target):
            return restore_target(db, model, threads, target)

        staged, observed, inputs = {}, 0, []
        cutoff = month_end(months[-1])
        for month in months:
            if progress:
                progress(f"{month} 피처·정답 결합 중")
            path = scratch / f"{month}.parquet"
            staged[month] = path
            source = validation_sources[month]
            inputs.append(
                dataset_version(
                    run.profile,
                    month,
                    sources[month],
                    dataset_dir,
                    "test" if evaluation_kind == "independent_test" else "validation",
                    content_paths=source, policy=choice,
                )
            )
            info = {}
            if run.region == DAEJEON:
                info = check_month_manifest(
                    source[1].with_name("manifest.json"),
                    month,
                    run.region,
                    target_basis,
                    dataset_reference(inputs[-1])["sha256"],
                    model.horizon, choice,
                )
            else:
                # 서울의 구형 전체 입력은 월별 명세가 없어도 허용한다.
                manifest_path = source[1].with_name("manifest.json")
                if manifest_path.is_file():
                    info = read_report(manifest_path, preserve_io=True)
                if artifact_region(info) != SEOUL:
                    raise ValueError(f"{month} 학습셋의 지역이 저장 모델과 다릅니다.")
            model.check_features(available, month, info)
            counts = stage_month(
                db, source, path, month, cutoff, model.columns, region=run.region, horizon=model.horizon, policy=choice
            )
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
            # Drive의 기본 재고·대여 집계 경로는 서울 전용이다.
            include_inventory=run.region == SEOUL,
            demand_region=run.region,
            selection_metric=metric,
            horizon=model.horizon,
        )
        if target_basis is None:
            scores["selection_unavailable_reason"] = (
                "평가 월의 정답 기준이 다르거나 확인되지 않아 전체 타깃 종합 점수를 계산할 수 없습니다."
            )
            scores["selection_score"] = None
            scores.pop("pooled_flows", None)
            for row in (
                scores["target_averages"]["overall"],
                *scores["target_averages"]["monthly"].values(),
            ):
                row.update(dict.fromkeys(row))
        result = {
            "run_id": run.version,
            "region": run.region,
            "profile": run.profile,
            **model.feature_metadata,
            "target_basis": target_basis,
            **policy,
            **periods,
            "comparison_context": comparison_context(
                region=model.manifest.get("region"),
                profile=model.profile,
                target_basis=target_basis,
                evaluation_kind=evaluation_kind,
                inputs=inputs,
            ),
            **scores,
        }
        comparable = (
            comparison_model(model.manifest)
            if evaluation_kind == "independent_test"
            else None
        )
        if comparable is not None:
            result["comparison_model"] = comparable
        if tracking is not None and record_to is not None:
            if progress:
                progress("재검증 이력 저장 중")
            manifest = {
                "local_only": local_only,
                "schema_version": 1,
                "run_id": evaluation_id,
                "model_run_id": run.version,
                "max_minutes": model.horizon.max_minutes,
                "model_identity": identity,
                **model.feature_metadata,
                "mlflow_run_id": tracking.id,
                "operator_id": operator.id or None,
                "operator_name": operator.name or None,
                "algorithm": run.algorithm,
                "profile": run.profile,
                "created_at_kst": started.isoformat(timespec="seconds"),
                **periods,
                **legacy_period,
                "selection_metric": metric,
                "region": model.manifest.get("region"),
                "scoring_version": FLOW_SCORING_VERSION,
                "target_basis": target_basis,
                **policy,
                "datasets": [dataset_reference(item) for item in inputs],
            }
            if comparable is not None:
                manifest["comparison_model"] = comparable
            result["evaluation_id"] = evaluation_id
            result["record_warning"] = store_evaluation(
                evaluation_dir(regional_output(record_to, run.region), identity),
                manifest,
                result,
                tracking,
                None if private else share_drive,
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
        publish_directory(prepared, destination)
    if drive is not None and warning is None:
        if manifest.get("local_only"):
            return NOTICE
        try:
            publish_run(destination, drive)
        except (OSError, ValueError) as exc:
            warning = f"공유 Drive 게시 실패 · {exc}"
    return warning
