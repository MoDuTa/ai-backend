"""Discover complete Model C runs and their saved validation reports."""

import json
import math
from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256
from pathlib import Path

from ai_backend.features.data_versions import checksum
from ai_backend.features.dataset_catalog import MONTH_PATTERN
from ai_backend.training.inventory_benchmarks import METHODS, PERIODS
from ai_backend.training.model_c_data import TARGETS, read_target_basis
from ai_backend.training.model_c_metrics import METRICS
from ai_backend.training.run_history import Operator

ALGORITHMS = {"lightgbm": "LightGBM", "catboost": "CatBoost", "xgboost": "XGBoost"}
MODEL_EXTENSIONS = {
    "lightgbm": {".txt"},
    "catboost": {".cbm"},
    "xgboost": {".json", ".ubj"},
}


@dataclass(frozen=True)
class ModelRun:
    folder: Path
    source: str
    algorithm: str
    profile: str
    columns: tuple[str, ...]
    training_months: tuple[str, ...]
    validation_months: tuple[str, ...]
    files: dict[str, Path]
    manifest: dict

    @property
    def version(self) -> str:
        return self.folder.name

    @cached_property
    def identity(self) -> str:
        # 복사 위치에는 의존하지 않고, 예측에 쓰는 설정과 정답별 모델을 구분합니다.
        metadata = {
            key: self.manifest.get(key)
            for key in (
                "run_id",
                "mlflow_run_id",
                "categorical",
                "category_values",
                "category_missing_token",
            )
        }
        data = {
            "algorithm": self.algorithm,
            "profile": self.profile,
            "columns": self.columns,
            "training_months": self.training_months,
            "encoding": metadata,
            "models": {target: checksum(self.files[target]) for target in TARGETS},
        }
        return (
            "model-"
            + sha256(json.dumps(data, sort_keys=True).encode("utf-8")).hexdigest()
        )

    @property
    def operator(self) -> Operator:
        return Operator.from_manifest(self.manifest)

    @property
    def artifact_dir(self) -> Path:
        return next(iter(self.files.values())).parent

    @property
    def label(self) -> str:
        return f"{ALGORITHMS[self.algorithm]} · {self.folder.name}"


def read_json(path: Path) -> dict:
    content = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(content, dict):
        raise TypeError(f"JSON 객체를 읽을 수 없습니다. {path.name}")
    return content


def parse_months(values: object) -> tuple[str, ...]:
    if not isinstance(values, list) or any(
        not isinstance(month, str) or not MONTH_PATTERN.fullmatch(month)
        for month in values
    ):
        raise ValueError("모델의 월 정보가 YYYY-MM 배열 형식이어야 합니다.")
    return tuple(sorted(set(values)))


def read_model_run(folder: Path, source: str) -> ModelRun:
    artifact_dir = artifacts_directory(folder)
    manifest = read_json(artifact_dir / "manifest.json")
    columns = manifest["feature_columns"]
    profile = manifest["profile"]
    if (
        not isinstance(profile, str)
        or not profile
        or not isinstance(columns, list)
        or not columns
        or not all(isinstance(column, str) and column for column in columns)
        or len(columns) != len(set(columns))
    ):
        raise ValueError("모델 피처 조합이나 컬럼 목록을 확인할 수 없습니다.")

    files = {}
    for target in TARGETS:
        filename = manifest["models"][target]
        if (
            not isinstance(filename, str)
            or not filename
            or any(c in filename for c in "/\\:")
        ):
            raise ValueError(f"실행 폴더 안의 모델 파일명이 필요합니다. {target}")
        path = artifact_dir / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        files[target] = path
    if len(set(files.values())) != len(TARGETS):
        raise ValueError("모델 C 정답별로 별도 모델 파일이 필요합니다.")
    suffixes = {path.suffix.lower() for path in files.values()}
    expected = next(
        (key for key, extensions in MODEL_EXTENSIONS.items() if suffixes <= extensions),
        None,
    )
    algorithm = manifest.get("algorithm", expected)
    if not isinstance(algorithm, str) or algorithm.lower() != expected:
        raise ValueError("모델 알고리즘과 파일 형식이 일치하지 않습니다.")
    return ModelRun(
        folder,
        source,
        algorithm.lower(),
        profile,
        tuple(columns),
        parse_months(manifest.get("training_months", [])),
        parse_months(manifest.get("validation_months", [])),
        files,
        manifest,
    )


def list_model_runs(models_dir: Path, drive: Path | None) -> tuple[list[ModelRun], int]:
    roots = [(models_dir, "설정 모델 폴더")]
    if drive is not None:
        roots.insert(0, (drive / "models", "공유 Drive"))
    runs, seen, identities = [], set(), set()
    unavailable = 0
    for root, source in roots:
        for parent in (root, *(root / key for key in ALGORITHMS), root / "model_c"):
            for folder in parent.glob("run-*"):
                if not folder.is_dir():
                    continue
                path = folder.resolve()
                if path in seen:
                    continue
                seen.add(path)
                try:
                    run = read_model_run(folder, source)
                    identity = run.identity
                except (OSError, KeyError, TypeError, ValueError):
                    unavailable += 1
                    continue
                if identity in identities:
                    continue
                identities.add(identity)
                runs.append(run)
    return sorted(runs, key=lambda run: run.folder.name, reverse=True), unavailable


def artifacts_directory(folder: Path) -> Path:
    shared = folder / "artifacts"
    return shared if (shared / "manifest.json").is_file() else folder


def saved_report(run: ModelRun) -> dict | None:
    return read_report(run.artifact_dir / "metrics.json", run.profile)


def read_report(path: Path, profile: str) -> dict | None:
    def metric_row(row: dict) -> dict:
        metrics = {}
        for key in METRICS:
            metric = row.get(key, {})
            value, samples = metric.get("mae"), metric.get("samples", 0)
            if value is not None and (
                not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"검증 지표 값이 올바르지 않습니다. {key}")
            if not isinstance(samples, int) or samples < 0:
                raise ValueError(f"검증 행 수가 올바르지 않습니다. {key}")
            metrics[key] = {"mae": value, "samples": samples}
            if key == "inventory_60":
                for field in ("rmse", "bias"):
                    if field in metric:
                        metrics[key][field] = finite_value(metric[field])
        return metrics

    try:
        report = read_json(path)
        result = {
            "profile": profile,
            "target_basis": read_target_basis(path.with_name("manifest.json")),
            "overall": metric_row(report["overall"]),
            "monthly": {
                month: metric_row(row)
                for month, row in report["monthly"].items()
                if MONTH_PATTERN.fullmatch(month)
            },
            "inventory_notes": report.get("inventory_notes", []),
        }
    except (OSError, AttributeError, KeyError, TypeError, ValueError):
        return None
    if comparison := read_inventory_comparison(report.get("inventory_comparison")):
        result["inventory_comparison"] = comparison
    return result


def finite_value(value: object) -> float | int | None:
    if value is not None and (
        not isinstance(value, (float, int)) or not math.isfinite(value)
    ):
        raise ValueError("재고 비교 지표는 유한한 수여야 합니다.")
    return value


def sample_count(value: object) -> int:
    if not isinstance(value, int) or value < 0:
        raise ValueError("재고 비교 행 수가 올바르지 않습니다.")
    return value


def read_inventory_comparison(report: object) -> dict | None:
    def score(row: dict, *, stock_coverage: bool) -> dict:
        fields = {
            method: {
                "samples": sample_count(row[method]["samples"]),
                **{
                    metric: finite_value(row[method][metric])
                    for metric in ("mae", "rmse", "bias")
                },
            }
            for method in METHODS
        }
        samples = sample_count(row["samples"])
        if any(metric["samples"] != samples for metric in fields.values()):
            raise ValueError("기준별 공통 표본 수가 다릅니다.")
        result = {
            "samples": samples,
            **fields,
            "improvement_pct": {
                method: finite_value(row["improvement_pct"][method])
                for method in ("persistence", "historical")
            },
        }
        if stock_coverage:
            candidates = sample_count(row["candidate_samples"])
            observed = sample_count(row["observed_samples"])
            if not samples <= observed <= candidates:
                raise ValueError("재고 비교 표본 범위를 확인하세요.")
            result.update(
                candidate_samples=candidates,
                observed_samples=observed,
                observation_coverage_pct=finite_value(row["observation_coverage_pct"]),
            )
        return result

    if not isinstance(report, dict):
        return None
    try:
        return {
            "history_days": sample_count(report["history_days"]),
            "overall": score(report["overall"], stock_coverage=True),
            "monthly": {
                month: score(row, stock_coverage=True)
                for month, row in report["monthly"].items()
                if MONTH_PATTERN.fullmatch(month)
            },
            "periods": {
                period: score(report["periods"][period], stock_coverage=False)
                for period in (*PERIODS, "other")
            },
        }
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


def evaluation_reports(
    run: ModelRun,
    models_dir: Path,
    drive: Path | None,
    *,
    catalog: list[ModelRun] | None = None,
) -> dict[str, tuple[str, dict]]:
    roots = [models_dir]
    if drive is not None:
        roots.insert(0, drive / "models")
    reports = {}
    for root in roots:
        identity_folders = (root / "evaluations" / run.identity).glob("eval-*")
        legacy_folders = tuple((root / "evaluations" / run.version).glob("eval-*"))
        if legacy_folders and catalog is None:
            catalog, _ = list_model_runs(models_dir, drive)
        if legacy_folders and any(
            item.version == run.version
            and item.algorithm == run.algorithm
            and item.profile == run.profile
            and item.identity != run.identity
            for item in catalog or ()
        ):
            legacy_folders = ()
        for folder in (*identity_folders, *legacy_folders):
            key = f"evaluated:{run.identity}:{folder.name}"
            if key in reports:
                continue
            artifacts = artifacts_directory(folder)
            try:
                manifest = read_json(artifacts / "manifest.json")
                months = parse_months(manifest.get("validation_months", []))
                identity = manifest.get("model_identity")
                linked = (
                    identity == run.identity
                    if folder.parent.name == run.identity
                    else identity is None
                    and manifest.get("model_run_id") == run.version
                )
                if (
                    manifest.get("run_id") != folder.name
                    or not linked
                    or manifest.get("profile") != run.profile
                    or manifest.get("algorithm") != run.algorithm
                    or not months
                ):
                    continue
            except (OSError, TypeError, ValueError):
                continue
            report = read_report(artifacts / "metrics.json", run.profile)
            if report:
                operator = Operator.from_manifest(manifest)
                label = f"{run.label} · 재검증 {months[0]}~{months[-1]} · {operator.label} · {folder.name}"
                reports[key] = (label, report)
    return reports
