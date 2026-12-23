"""Measure a local Model C run without publishing to shared storage."""

import argparse
import json
import math
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic

import psutil

from ai_backend.duckdb_config import duckdb_memory_limit
from ai_backend.features import target_bundle
from ai_backend.features.registry import TARGET_EVIDENCE_FILES
from ai_backend.local_job import local_job
from ai_backend.scratch import scratch_root
from ai_backend.training.evaluate_model_c import evaluate_saved_model
from ai_backend.training.feature_selection import training_groups
from ai_backend.training.model_c_data import month_end
from ai_backend.training.model_catalog import read_model_run, saved_report
from ai_backend.training.monthly_checkpoint import (
    InventorySnapshot,
    inventory_inputs,
    stage_inventory_inputs,
)
from ai_backend.training.prediction_horizons import (
    SUPPORTED_HORIZONS,
    PredictionHorizon,
)
from ai_backend.training.q04 import months_between
from ai_backend.training.train_model_c import Selection, train_model_c
from ai_backend.training.training_settings import (
    TRAINING_ALGORITHMS,
    load_training_settings,
    resolve_training_settings,
)


def _snapshot_inventory(
    root: Path, selection: Selection, inventory_dir: Path, rental_dir: Path | None
) -> dict:
    """두 평가에서 같은 검증 월·이력·수집 근거 사본을 읽는다."""
    evidence = None
    if rental_dir is not None:
        folder = rental_dir.resolve().parent / "features"
        paths = tuple(folder / Path(name).name for name in TARGET_EVIDENCE_FILES)
        if all(path.is_file() for path in paths):
            evidence = paths

    snapshot = InventorySnapshot()
    versions = {}
    cutoff = month_end(selection.validation_end)
    for month in months_between(selection.validation_start, selection.validation_end):
        inputs = inventory_inputs(
            month, cutoff, inventory_dir, rental_dir, evidence, snapshot=snapshot
        )
        versions[month] = inputs
        if inputs.get("stock"):
            stage_inventory_inputs(root, month, inventory_dir, rental_dir, evidence, inputs)

    # 일반 검증은 대여 집계의 형제 폴더인 features에서 수집 근거를 찾는다.
    if (root / "evidence").is_dir():
        (root / "evidence").rename(root / "features")
    return versions


def _verify_inventory(path: str, before, after) -> None:
    """방법·월·시간대별로 항목 누락과 표본 변화는 정확히, 실수는 허용오차로 비교한다."""
    if isinstance(before, dict) and isinstance(after, dict):
        if before.keys() != after.keys():
            raise ValueError(f"{path} 재검증 재고 항목이 다릅니다.")
        for key, value in before.items():
            _verify_inventory(f"{path}.{key}", value, after[key])
        return
    key = path.rsplit(".", 1)[-1]
    if key.endswith("samples") or key == "history_days":
        equal = before == after
    elif isinstance(before, (int, float)) and isinstance(after, (int, float)):
        equal = math.isclose(before, after, rel_tol=1e-10, abs_tol=1e-10)
    else:
        # 미산출(None)과 실패 월별 사유는 그대로 일치해야 한다.
        equal = before == after
    if not equal:
        raise ValueError(f"{path} 재검증 재고 결과가 다릅니다.")


def _verify_revalidation(report: dict, checked: dict, targets) -> None:
    # 학습 검증과 저장 모델 재검증은 evaluation_kind만 다르다.
    context = report.get("comparison_context")
    if not context or any(
        context[key] != checked["comparison_context"][key]
        for key in ("region", "profile", "target_basis", "datasets", "scoring_version")
    ):
        raise ValueError("재검증 데이터 판본이나 평가 조건이 다릅니다.")
    for key in ("training_features", "feature_columns", "evaluation_months"):
        if report.get(key) != checked.get(key):
            raise ValueError(f"재검증 피처 또는 검증 월이 다릅니다. {key}")
    if report.get("inventory_notes", []) != checked.get("inventory_notes", []):
        raise ValueError("재검증 재고 평가 경고가 다릅니다.")
    for key in ("inventory_comparison", "inventory_comparison_120", "inventory_breakdown"):
        _verify_inventory(key, report.get(key), checked.get(key))

    if "monthly" not in report or "monthly" not in checked:
        raise ValueError("재검증 월별 지표가 없습니다.")
    if report["monthly"].keys() != checked["monthly"].keys():
        raise ValueError("재검증 월별 지표의 평가 월이 다릅니다.")
    for month, scores in report["monthly"].items():
        # 여러 달을 함께 평가하면 개별 월에는 유효한 정답이 없는 타깃도 있다.
        _verify_scores(scores, checked["monthly"][month], ())

    if "pooled_flows" not in report or "pooled_flows" not in checked:
        raise ValueError("재검증 통합 지표 또는 월별 평가 완료 상태를 확인하세요.")
    _verify_scores(
        {**report["overall"], "pooled_flows": report["pooled_flows"]},
        {**checked["overall"], "pooled_flows": checked["pooled_flows"]},
        targets,
    )


def _verify_scores(saved: dict, restored: dict, targets) -> None:
    if saved.keys() != restored.keys():
        raise ValueError("재검증 평가 항목이 다릅니다.")
    for target, before in saved.items():
        after = restored[target]
        if before.keys() != after.keys():
            raise ValueError(f"{target} 재검증 지표 구성이 다릅니다.")
        if (
            before["samples"] != after["samples"]
            or before.get("candidate_samples") != after.get("candidate_samples")
            or (target in targets and not before["samples"])
        ):
            raise ValueError(f"{target} 검증 표본을 확인하세요.")
        for metric, value in before.items():
            if metric in ("samples", "candidate_samples"):
                continue
            actual = after[metric]
            # 표본이 있어도 정답 절댓값 합이 0이면 WAPE, 분산이 0이면 R²가 없다.
            if value is None and actual is None and (
                not before["samples"] or metric in ("wape", "r2")
            ):
                continue
            if value is None or actual is None or not math.isclose(
                value, actual, rel_tol=1e-10, abs_tol=1e-10
            ):
                raise ValueError(f"{target} 재검증 결과가 다릅니다. {metric}")


@local_job()
def benchmark(
    dataset_dir: Path,
    selection: Selection,
    settings: dict,
    *,
    algorithm: str = "random_forest",
    region: str = "seoul",
    training_features: tuple[str, ...] | None = None,
    inventory_dir: Path | None = None,
    rental_dir: Path | None = None,
) -> dict:
    """Sample parent and worker RSS at the same instant, including mapped pages."""
    process = psutil.Process()
    start = monotonic()
    stage = "prepare"
    stage_start = start
    elapsed = {}
    initial = process.memory_info().rss
    peaks = {stage: initial}
    worker_peaks = {}
    combined_peaks = {stage: initial}
    done = Event()

    def sample():
        while not done.is_set():
            key = stage
            parent_rss = process.memory_info().rss
            worker_rss = 0
            # 자식은 학습 직후 종료되므로 프로세스 조회와 RSS 읽기 사이에 사라질 수 있다.
            # Windows 가상환경의 python.exe가 실제 인터프리터를 한 번 더 실행할 수 있다.
            for child in process.children(recursive=True):
                try:
                    worker_rss += child.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            peaks[key] = max(peaks.get(key, 0), parent_rss)
            worker_peaks[key] = max(worker_peaks.get(key, 0), worker_rss)
            combined_peaks[key] = max(
                combined_peaks.get(key, 0), parent_rss + worker_rss
            )
            done.wait(0.1)

    def change_stage(name, now):
        nonlocal stage, stage_start
        elapsed[stage] = elapsed.get(stage, 0.0) + now - stage_start
        stage, stage_start = name, now

    def progress(event):
        if event.stage != stage and event.stage != "done":
            change_stage(event.stage, monotonic())
        print(
            f"{monotonic() - start:.1f}s {event.message}", file=sys.stderr, flush=True
        )

    worker = Thread(target=sample, daemon=True)
    worker.start()
    try:
        # 실험용 모델과 MLflow DB를 격리한다. 사용자 Drive와 학습 이력에 쓰지 않는다.
        with TemporaryDirectory(prefix="rf-check-", dir=scratch_root()) as tmp:
            root = Path(tmp)
            inventory_versions = {}
            if (
                region == "seoul"
                and inventory_dir is not None
                and PredictionHorizon(selection.max_minutes).inventory_minutes
            ):
                change_stage("inventory_snapshot", monotonic())
                inventory_versions = _snapshot_inventory(root, selection, inventory_dir, rental_dir)
                inventory_dir = root / "stock"
                rental_dir = root / "history" if rental_dir is not None else None
                change_stage("prepare", monotonic())
            folder = train_model_c(
                dataset_dir,
                root / "models",
                selection,
                algorithm=algorithm,
                region=region,
                training_features=training_features,
                inventory_dir=inventory_dir,
                rental_dir=rental_dir,
                settings=settings,
                tracking_dir=root / "tracking",
                require_tracking=True,
                progress=progress,
            )
            trained = monotonic()
            change_stage("reload", trained)
            run = read_model_run(folder, "로컬 점검")
            policy = target_bundle.policy_for(run.manifest)
            if selection.policy is not None and policy != selection.policy:
                raise ValueError("요청한 정답 정책과 저장된 정답 정책이 다릅니다.")
            if run.training_features != training_groups(training_features, region):
                raise ValueError("요청한 피처와 저장된 학습 피처가 다릅니다.")
            report = saved_report(run)
            if report is None:
                raise ValueError("저장된 검증 지표가 없습니다.")
            checked = evaluate_saved_model(
                run,
                dataset_dir,
                selection.validation_start,
                selection.validation_end,
                inventory_dir=inventory_dir,
                rental_dir=rental_dir,
            )
            finished = monotonic()
            change_stage("cleanup", finished)
            _verify_revalidation(report, checked, run.horizon.targets)
            result = {
                "profile": selection.profile,
                "training_months": run.training_months,
                "duckdb_memory_limit": duckdb_memory_limit(),
                "algorithm": algorithm,
                "algorithm_version": run.manifest[f"{algorithm}_version"],
                "region": run.region,
                "local_only": run.manifest["local_only"],
                "max_minutes": run.horizon.max_minutes,
                "target_basis": run.manifest["target_basis"],
                "target_policy": policy or run.manifest.get("target_policy"),
                "target_policy_version": run.manifest.get("target_policy_version"),
                "training_features": run.training_features,
                "feature_columns": run.columns,
                "validation_datasets": checked["comparison_context"]["datasets"],
                "pooled_flows": checked["pooled_flows"],
                "stage_seconds": elapsed,
                "overall": checked["overall"],
                "inventory_notes": checked.get("inventory_notes", []),
                "inventory_inputs": inventory_versions,
                **{
                    key: checked[key]
                    for key in ("inventory_comparison", "inventory_comparison_120")
                    if key in checked
                },
                "validation_months": run.validation_months,
                "settings": run.manifest["training_settings"],
                "features": len(run.columns),
                "training_rows": run.manifest["training_rows"],
                "validation_rows": {
                    key: checked["overall"][key]["samples"] for key in run.horizon.targets
                },
                "model_bytes": sum(p.stat().st_size for p in run.files.values()),
                "train_validate_save_seconds": round(trained - start, 2),
                "reload_validate_seconds": round(finished - trained, 2),
                "initial_rss_bytes": initial,
                "windows_peak_working_set_bytes": getattr(
                    process.memory_info(), "peak_wset", None
                ),
            }
            if algorithm == "random_forest":
                result["sklearn_version"] = result["algorithm_version"]
    finally:
        done.set()
        worker.join()

    # 마지막 표본의 세 최댓값이 모두 반영된 다음에만 보고서에 담는다.
    return {
        **result,
        "sampled_peak_rss_bytes": peaks.copy(),
        "sampled_worker_peak_rss_bytes": worker_peaks.copy(),
        "sampled_combined_peak_rss_bytes": combined_peaks.copy(),
    }


def main() -> None:
    # Windows에서도 측정 직후 임시 SQLite 파일을 정리할 수 있게 한다.
    os.environ["MLFLOW_SQLALCHEMYSTORE_POOLCLASS"] = "NullPool"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/training_sets"))
    parser.add_argument("--profile", required=True)
    parser.add_argument("--algorithm", choices=TRAINING_ALGORITHMS, default="random_forest")
    parser.add_argument("--region", choices=("seoul", "daejeon"), default="seoul")
    parser.add_argument("--max-minutes", type=int, choices=SUPPORTED_HORIZONS, default=60)
    parser.add_argument("--target-policy", choices=("T01", "T02", "A", "B", "C"))
    parser.add_argument(
        "--training-features", nargs="*", help="피처 묶음 ID, 값 없이 지정하면 필수 열만 사용"
    )
    parser.add_argument("--inventory-dir", type=Path)
    parser.add_argument("--rental-dir", type=Path)
    parser.add_argument("--train-months", nargs="+", required=True)
    parser.add_argument("--validation-month", required=True)
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--rounds", type=int, help="모델별 트리 수")
    args = parser.parse_args()
    selection = Selection(
        args.profile,
        tuple(args.train_months),
        args.validation_month,
        args.validation_month,
        max_minutes=args.max_minutes,
        policy=args.target_policy,
    )
    settings = load_training_settings(args.settings) if args.settings else {}
    settings = resolve_training_settings(args.algorithm, settings, rounds=args.rounds)
    report = benchmark(
        args.dataset_dir,
        selection,
        settings,
        algorithm=args.algorithm,
        region=args.region,
        training_features=training_groups(args.training_features, args.region),
        inventory_dir=args.inventory_dir,
        rental_dir=args.rental_dir,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
