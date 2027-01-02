"""Discover complete Model C runs and their saved validation reports."""

import json
import math
import os
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from functools import cached_property
from hashlib import sha256
from pathlib import Path

from ai_backend.features.data_versions import checksum, file_versions
from ai_backend.features.dataset_catalog import MONTH_PATTERN
from ai_backend.features.regions import (
    SEOUL,
    artifact_path,
    artifact_region,
    evaluation_dir,
    regional_output,
    shared_artifact_dir,
)
from ai_backend.training.demand_baselines import saved_provenance
from ai_backend.training.evaluation_context import (
    FLOW_SCORING_VERSION,
    comparison_context_from_references,
)
from ai_backend.training.experiment_metadata import experiment_metadata
from ai_backend.training.feature_selection import (
    GRID_COLUMNS,
    training_columns,
    training_groups,
)
from ai_backend.training.inventory_benchmarks import (
    METHODS,
    PERIODS,
    inventory_sample_basis,
)
from ai_backend.training.model_c_data import manifest_target_basis, parse_months
from ai_backend.training.model_c_metrics import (
    SELECTION_METRICS,
    target_average,
)
from ai_backend.training.prediction_horizons import (
    SUPPORTED_HORIZONS,
    PredictionHorizon,
)
from ai_backend.training.run_history import SELECTED_FEATURE_MODELS, Operator
from ai_backend.training.seoul_weight import saved_weight, weight_metadata
from ai_backend.training.training_settings import ALGORITHM_LABELS as ALGORITHMS
from ai_backend.training.tuning_comparison import comparison_model
from ai_backend.training.tuning_origin import tuning_validation_periods

EVALUATION_LABELS = {
    "training_validation": "학습 시 검증",
    "revalidation": "재검증",
    "independent_test": "독립 테스트",
}
MODEL_EXTENSIONS = {
    "lightgbm": {".txt"},
    "catboost": {".cbm"},
    "xgboost": {".json", ".ubj"},
    "random_forest": {".skops"},
}


def _record_time(value: object, identifier: str) -> datetime | None:
    """기존 기록은 KST 생성 시각을 우선하고, 없으면 실행 ID의 날짜를 읽는다."""
    if isinstance(value, str):
        try:
            stamp = datetime.fromisoformat(value)
            return (
                stamp.astimezone(timezone(timedelta(hours=9)))
                if stamp.tzinfo
                else stamp
            )
        except (ValueError, OverflowError):
            pass
    try:
        return datetime.strptime(identifier.split("-", 1)[1][:15], "%Y%m%d-%H%M%S")
    except (ValueError, IndexError):
        return None


def _saved_groups(manifest: dict) -> tuple[str, ...] | None:
    if "training_features" not in manifest:
        return None
    groups = manifest["training_features"]
    if not isinstance(groups, list):
        raise TypeError("저장 모델의 학습 피처 목록을 확인하세요.")
    return training_groups(groups, artifact_region(manifest))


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
    report_fallbacks: list[tuple[Path, str]] = field(
        default_factory=list, compare=False, repr=False
    )
    manifest_sha256: str = field(default="", compare=False, kw_only=True)

    @property
    def region(self) -> str:
        return artifact_region(self.manifest)

    @property
    def horizon(self):
        return PredictionHorizon(self.manifest.get("max_minutes", 60))

    @property
    def version(self) -> str:
        return self.folder.name

    @cached_property
    def training_features(self) -> tuple[str, ...] | None:
        """선택 기록이 없는 전체 입력과 기본 열만 쓰는 빈 목록을 구분한다."""
        return _saved_groups(self.manifest)

    @property
    def feature_metadata(self) -> dict:
        groups = self.training_features
        link = experiment_metadata(self.manifest.get("workflow_experiment"))
        if groups is None:
            return link
        return {
            **link,
            "training_features": list(groups),
            "feature_columns": list(self.columns),
        }

    def check_features(self, available: tuple[str, ...], month: str, info: dict) -> None:
        """월별 묶음을 다시 해석한다. 실제 예측 열 순서는 항상 모델의 columns를 쓴다."""
        from ai_backend.features.unified import validate_manifest
        validate_manifest(info, self.profile)
        groups = self.training_features
        if groups is not None:
            if artifact_region(info) != self.region or info.get("month", month) != month:
                raise ValueError(f"{month} 평가 피처의 지역 또는 월이 저장 모델과 다릅니다.")
            available = training_columns(
                available, info, groups, month,
                keep_legacy_grid=bool(GRID_COLUMNS.intersection(self.columns)),
            )
        if set(available) != set(self.columns):
            raise ValueError(f"{month} 선택한 학습셋의 피처 컬럼이 저장된 모델과 다릅니다.")

    @property
    def tuning_validation_months(self) -> tuple[str, ...]:
        return tuning_validation_periods(
            self.manifest.get("tuning_validation_months", []),
            self.manifest.get("tuning_origin"),
        )

    @cached_property
    def identity(self) -> str:
        if any(
            isinstance(value, str) and value.strip()
            for value in (
                self.manifest.get("run_id"),
                self.manifest.get("mlflow_run_id"),
            )
        ):
            return self.previous_identity

        # 실행 ID가 없는 모델도 학습 실행이 다르면 보고서를 각각 보관합니다.
        data = {
            "model": self.previous_identity,
            "operator_id": self.manifest.get("operator_id"),
            "operator_name": self.manifest.get("operator_name"),
            "created_at_kst": self.manifest.get("created_at_kst"),
            "validation_months": self.validation_months,
        }
        return "model-" + sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()

    @cached_property
    def previous_identity(self) -> str:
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
        # 명시적 선택만 식별자에 추가해 기존 전체 입력 모델의 평가 이력을 유지한다.
        if self.training_features is not None:
            metadata["training_features"] = self.training_features
        if "category_encoding" in self.manifest:
            metadata["category_encoding"] = self.manifest["category_encoding"]
        # 서울 모델의 기존 식별자는 유지해 과거 재검증 기록과의 연결을 보존한다.
        if self.region != SEOUL:
            metadata["region"] = self.region
        data = {
            "algorithm": self.algorithm,
            "profile": self.profile,
            "columns": self.columns,
            "training_months": self.training_months,
            "encoding": metadata,
            "models": {
                target: checksum(self.files[target]) for target in self.horizon.targets
            },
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
    def title(self) -> str:
        value = self.manifest.get("run_title")
        if isinstance(value, str) and value.strip():
            return value.strip()
        return self.created.date().isoformat() if self.created else "날짜 미기록"

    @property
    def description(self) -> str:
        value = self.manifest.get("run_description")
        return value.strip() if isinstance(value, str) else ""

    @cached_property
    def created(self) -> datetime | None:
        return _record_time(
            self.manifest.get("created_at_kst"),
            str(self.manifest.get("run_id") or self.version),
        )

    @property
    def label(self) -> str:
        return f"{ALGORITHMS[self.algorithm]} · {self.title}"


def model_labels(runs: list[ModelRun]) -> dict[str, str]:
    """제목이 겹칠 때만 시각을 붙인다. 같은 초에 시작한 실행도 구분한다."""
    counts = Counter(item.label for item in runs)
    labels = {}
    for item in runs:
        label = item.label
        if counts[label] > 1 and item.created:
            stamp = item.created
            fmt = (
                "%H:%M:%S"
                if item.title == stamp.date().isoformat()
                else "%Y-%m-%d %H:%M:%S"
            )
            label += f" · {stamp.strftime(fmt)}"
        labels[item.identity] = label
    collisions = Counter(labels.values())
    # 사용자가 접미사까지 제목으로 입력했을 수 있어 기존 이름을 먼저 예약한다.
    used = set(labels.values())
    for key in sorted(labels):
        if collisions[labels[key]] == 1:
            continue
        base = f"{labels[key]} · {key[-8:]}"
        candidate = base
        index = 2
        while candidate in used:
            candidate = f"{base} ({index})"
            index += 1
        labels[key] = candidate
        used.add(candidate)
    return labels


def evaluation_label(
    model_label: str,
    phase: str,
    first: str,
    last: str,
    operator: Operator,
    evaluation_id: str,
) -> str:
    stamp = _record_time(None, evaluation_id)
    # 같은 초에 실행한 평가를 구분하고, 시각 형식이 다른 기존 ID는 그대로 표시한다.
    identifier = evaluation_id
    if stamp and evaluation_id.count("-") == 3:
        suffix = evaluation_id.rsplit("-", 1)[1]
        identifier = f"{stamp:%Y-%m-%d %H:%M:%S} · {suffix}"
    return f"{model_label} · {phase} {first}~{last} · {operator.label} · {identifier}"


def read_json(path: Path) -> dict:
    content = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(content, dict):
        raise TypeError(f"JSON 객체를 읽을 수 없습니다. {path.name}")
    return content


def read_model_run(folder: Path, source: str) -> ModelRun:
    artifact_dir = artifacts_directory(folder)
    raw_manifest = (artifact_dir / "manifest.json").read_bytes()
    manifest = json.loads(raw_manifest.decode("utf-8-sig"))
    if not isinstance(manifest, dict):
        raise TypeError("JSON 객체를 읽을 수 없습니다. manifest.json")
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
    horizon = PredictionHorizon(manifest.get("max_minutes", 60))
    targets = horizon.targets
    from ai_backend.training.lightgbm_early_stopping import validate_model_rounds

    validate_model_rounds(manifest, targets)
    if "prediction_intervals" in manifest and manifest["prediction_intervals"] != [
        list(pair) for pair in horizon.intervals
    ]:
        raise ValueError("모델에 기록된 예측 구간이 현재 설정과 다릅니다.")
    if set(manifest["models"]) != set(targets):
        raise ValueError("예측 구간과 모델 목록이 다릅니다.")
    for target in targets:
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
    if len(set(files.values())) != len(targets):
        raise ValueError("모델 C 정답별로 별도 모델 파일이 필요합니다.")
    suffixes = {path.suffix.lower() for path in files.values()}
    expected = next(
        (key for key, extensions in MODEL_EXTENSIONS.items() if suffixes <= extensions),
        None,
    )
    algorithm = manifest.get("algorithm", expected)
    if not isinstance(algorithm, str) or algorithm.lower() != expected:
        raise ValueError("모델 알고리즘과 파일 형식이 일치하지 않습니다.")
    # 잘못된 선택 기록을 전체 열 모델로 취급해 목록에 노출하지 않는다.
    _saved_groups(manifest)
    experiment_metadata(manifest.get("workflow_experiment"))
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
        manifest_sha256=sha256(raw_manifest).hexdigest(),
    )


def _model_roots(models_dir: Path, drive: Path | None, region: str) -> list[tuple[Path, str, int | None]]:
    roots = [(regional_output(models_dir, region), "설정 모델 폴더", None)]
    if drive is not None:
        for minutes in SUPPORTED_HORIZONS:
            root = shared_artifact_dir(drive, "models", region)
            roots.insert(0, (PredictionHorizon(minutes).dataset_root(root), "공유 Drive", minutes))
    return roots


def discover_model_runs(
    models_dir: Path, drive: Path | None, *, region: str = SEOUL
) -> tuple[list[ModelRun], list[str]]:
    """파일 본문을 읽기 전에 보관 위치별 실행과 읽기 실패 사유를 조회한다."""
    roots = _model_roots(models_dir, drive, region)
    runs = []
    seen: set[Path] = set()
    errors = []
    for root, source, minutes in roots:
        parents = [root, *(root / key for key in ALGORITHMS), root / "model_c"]
        if minutes is not None:
            # 공유 모델만 새 경로를 사용한다. 기존 경로와 평가 이력은 그대로 읽는다.
            try:
                selected = artifact_path(root, SELECTED_FEATURE_MODELS)
                if selected.is_dir():
                    parents.extend(selected / key for key in ALGORITHMS)
            except (OSError, ValueError) as exc:
                errors.append(f"{source} · {root} · {exc}")
        for parent in parents:
            for folder in parent.glob("run-*"):
                if not folder.is_dir():
                    continue
                try:
                    artifact_path(root, *folder.relative_to(root).parts)
                    path = folder.resolve()
                    if path in seen:
                        continue
                    seen.add(path)
                    run = read_model_run(folder, source)
                    if run.region != region:
                        raise ValueError("모델과 보관 폴더의 지역이 다릅니다.")

                    if minutes is not None and run.horizon.max_minutes != minutes:
                        raise ValueError("공유 모델 경로와 예측 시간이 다릅니다.")
                    runs.append(run)
                except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
                    errors.append(f"{source} · {folder} · {exc}")
    return runs, errors


def list_model_runs(
    models_dir: Path, drive: Path | None, *, region: str = SEOUL
) -> tuple[list[ModelRun], int]:
    rows, errors = discover_model_runs(models_dir, drive, region=region)
    runs: dict[str, ModelRun] = {}
    unavailable = len(errors)
    for run in rows:
        try:
            identity = run.identity
        except (OSError, KeyError, TypeError, ValueError):
            unavailable += 1
            continue
        if identity in runs:
            runs[identity].report_fallbacks.append((run.folder, identity))
        else:
            runs[identity] = run
    return sorted(runs.values(), key=lambda run: run.version, reverse=True), unavailable


def artifacts_directory(folder: Path) -> Path:
    # Drive에 게시한 평가 폴더는 짧은 임시 이름에서 실행 ID로 바뀐 뒤
    # artifacts/manifest.json이 Windows의 기본 경로 길이를 넘을 수 있다.
    if os.name == "nt":
        absolute = os.path.abspath(folder)
        if len(absolute + "\\artifacts\\manifest.json") >= 260 and not absolute.startswith(
            ("\\\\?\\", "\\\\.\\")
        ):
            if absolute.startswith("\\\\"):
                absolute = "UNC\\" + absolute[2:]
            folder = Path("\\\\?\\" + absolute)
    shared = folder / "artifacts"
    return shared if (shared / "manifest.json").is_file() else folder


def saved_report(run: ModelRun) -> dict | None:
    if (
        report := read_report(run.artifact_dir / "metrics.json", run.profile, region=run.region)
    ) and report.get("max_minutes", 60) == run.horizon.max_minutes:
        return report
    for folder, expected_identity in run.report_fallbacks:
        try:
            copy = read_model_run(folder, run.source)
            manifest = copy.artifact_dir / "manifest.json"
            metrics = copy.artifact_dir / "metrics.json"
            paths = (manifest, metrics, *copy.files.values())
            versions = file_versions(paths)
            # 목록을 읽은 뒤 사본의 manifest나 모델이 교체될 수 있습니다.
            if (
                copy.identity != expected_identity
                or read_json(manifest) != copy.manifest
            ):
                continue
            if (
                (report := read_report(metrics, run.profile, region=run.region))
                and report.get("max_minutes", 60) == run.horizon.max_minutes
                and file_versions(paths) == versions
            ):
                return report
        except (OSError, KeyError, TypeError, ValueError):
            continue
    return None


def flow_counts_match(report: dict) -> bool:
    """Compare only known counts. Older reports may omit candidate counts."""
    horizon = PredictionHorizon(report.get("max_minutes", 60))
    for target in horizon.flow_metrics:
        overall = report["overall"].get(target, {})
        for key in ("samples", "candidate_samples"):
            total = overall.get(key)
            if total is None:
                continue
            counts = [row.get(target, {}).get(key) for row in report["monthly"].values()]
            if None not in counts and sum(counts) != total:
                return False
    return True


def read_report(
    path: Path,
    profile: str,
    *,
    region: str = SEOUL,
    expected_run_id: str | None = None,
    legacy_model_run_id: str | None = None,
) -> dict | None:
    def read_metric(metric: dict, key: str) -> dict:
        samples = metric.get("samples", 0)
        if type(samples) is not int or samples < 0:
            raise ValueError(f"검증 행 수가 올바르지 않습니다. {key}")
        values = {"samples": samples}
        if metric.get("candidate_samples") is not None:
            candidates = metric["candidate_samples"]
            if type(candidates) is not int or candidates < samples:
                raise ValueError("이용량 후보 표본 수가 올바르지 않습니다.")
            values["candidate_samples"] = candidates
        for metric_name in (
            "mae",
            "mse",
            "rmse",
            "bias",
            "wape",
            "r2",
            "within_1_pct",
            "within_2_pct",
        ):
            if metric_name != "mae" and metric_name not in metric:
                continue
            value = finite_value(metric.get(metric_name))
            if value is not None and (
                (metric_name not in ("bias", "r2") and value < 0)
                or (metric_name == "r2" and (value > 1 or samples < 2))
                or (metric_name in ("bias", "wape") and not samples)
            ):
                raise ValueError(f"검증 지표 값이 올바르지 않습니다. {key}")
            values[metric_name] = value
        return values

    def metric_row(row: dict) -> dict:
        # 이전 120분 기록은 마지막 한 시간의 두 점수를 단일 모델 점수로 환산할 수 없다.
        if horizon.max_minutes == 120 and not set(horizon.targets).issubset(row):
            raise ValueError("120분 평가에 필요한 구간별 지표가 없습니다.")
        metrics = {}
        for key in horizon.metric_keys:
            if (
                region != SEOUL or report.get("inventory_included") is False
            ) and key.startswith("inventory_"):
                continue
            metric = row.get(key, {})
            metrics[key] = read_metric(metric, key)
        return metrics

    def demand_row(row: dict, flow: dict) -> dict:
        comparisons = {}
        for key in horizon.flow_metrics:
            entry = row[key]
            methods = {
                method: read_metric(entry["methods"][method], key)
                for method in ("model", "zero_demand", "historical_mean")
            }
            cohort = {
                (score["samples"], score["candidate_samples"])
                for score in methods.values()
            }
            if len(cohort) != 1:
                raise ValueError("대여·반납 기준선의 공통 표본 수가 다릅니다.")
            (samples, candidates), = cohort
            if any(not {"rmse", "wape"}.issubset(score) for score in methods.values()):
                raise ValueError("대여·반납 기준선의 필수 지표가 누락됐습니다.")
            if candidates != flow[key]["samples"] or (
                samples and any(
                    score.get("mae") is None or score.get("rmse") is None
                    for score in methods.values()
                )
            ):
                raise ValueError("대여·반납 기준선의 평가 지표가 불완전합니다.")
            model_mae = methods["model"]["mae"]
            comparisons[key] = {
                "methods": methods,
                "mae_improvement_pct": {
                    name: finite_value((baseline["mae"] - model_mae) / baseline["mae"] * 100)
                    if samples and baseline["mae"] else None
                    for name, baseline in methods.items() if name != "model"
                },
            }
        return comparisons

    manifest_path = path.with_name("manifest.json")
    try:
        report = read_json(path)
        # 지역 정보가 없는 기존 지표는 같은 폴더의 manifest를 따른다.
        manifest = read_json(manifest_path) if manifest_path.is_file() else {}
        if manifest.get("workflow_experiment") != report.get("workflow_experiment"):
            return None
        # 이전 모델 실행 ID 경로에 복사된 평가는 원래 평가 ID가 남을 수 있다.
        # 카탈로그에서 모델을 하나로 확정한 경우에만 개별 점수 조회를 허용한다.
        evaluation_id = report.get("evaluation_id", manifest.get("run_id"))
        legacy_copy = (
            manifest.get("run_id") is not None and evaluation_id != manifest["run_id"]
        )
        if legacy_copy and not (
            legacy_model_run_id
            and "model_identity" not in manifest
            and manifest.get("model_run_id") == legacy_model_run_id
            and report.get("run_id") == legacy_model_run_id
            and isinstance(evaluation_id, str)
            and evaluation_id.startswith("eval-")
        ):
            return None
        identity = {
            "run_id": manifest.get("model_run_id", manifest.get("run_id")),
            "profile": profile,
            **{k: manifest[k] for k in ("max_minutes", "target_basis") if k in manifest},
        }
        if manifest.get("profile", profile) != profile or any(
            value is not None and key in report and report[key] != value
            for key, value in identity.items()
        ):
            return None
        if expected_run_id is not None and any(
            item.get("run_id") != expected_run_id or item.get("profile") != profile
            for item in (report, manifest)
        ):
            return None
        if artifact_region(manifest) != region or (
            "region" in report and artifact_region(report) != region
        ):
            return None
        horizon = PredictionHorizon(report.get("max_minutes", 60))
        result = {
            "max_minutes": horizon.max_minutes,
            "region": region,
            "profile": profile,
            "target_basis": manifest_target_basis(manifest),
            **weight_metadata(saved_weight(manifest)),
            "overall": metric_row(report["overall"]),
            "monthly": {
                month: metric_row(row)
                for month, row in report["monthly"].items()
                if MONTH_PATTERN.fullmatch(month)
            },
        }
        if "pooled_flows" in report:
            pooled = read_metric(report["pooled_flows"], "pooled_flows")
            if pooled["samples"] != sum(
                result["overall"][t]["samples"] for t in horizon.targets
            ) or pooled.get("candidate_samples") != sum(
                result["overall"][t]["candidate_samples"] for t in horizon.targets
            ):
                raise ValueError("구간별 표본 수와 통합 표본 수가 다릅니다.")
            result["pooled_flows"] = pooled
        if region == SEOUL and type(report.get("inventory_included")) is bool:
            result["inventory_included"] = report["inventory_included"]
        # 선택 기능 초기 모델은 manifest에만 피처를 기록했다.
        groups = _saved_groups(manifest)
        if groups is not None:
            columns = manifest["feature_columns"]
            if (
                not isinstance(columns, list)
                or not columns
                or not all(isinstance(c, str) and c for c in columns)
                or len(columns) != len(set(columns))
                or report.get("training_features", list(groups)) != list(groups)
                or report.get("feature_columns", columns) != columns
            ):
                return None
            result.update(training_features=list(groups), feature_columns=columns)
        elif "training_features" in report:
            return None
    except (OSError, AttributeError, KeyError, TypeError, ValueError):
        return None
    if isinstance(comparison := report.get("demand_comparison"), dict):
        try:
            if comparison["monthly"].keys() == result["monthly"].keys():
                overall = demand_row(comparison["overall"], result["overall"])
                monthly = {
                    month: demand_row(comparison["monthly"][month], row)
                    for month, row in result["monthly"].items()
                }
                # demand_row에서 세 방법의 공통·후보 표본 수가 같음을 확인했다.
                for target in horizon.flow_metrics:
                    total = overall[target]["methods"]["model"]
                    for count in ("samples", "candidate_samples"):
                        if total[count] != sum(
                            row[target]["methods"]["model"][count] for row in monthly.values()
                        ):
                            raise ValueError("기준선의 월별·전체 표본 수가 다릅니다.")
                result["demand_comparison"] = {
                    "overall": overall,
                    "monthly": monthly,
                    **saved_provenance(comparison, monthly, region),
                    "notes": {
                        month: note for month, note in comparison.get("notes", {}).items()
                        if month in result["monthly"] and isinstance(note, str) and note
                    },
                }
        except (AttributeError, KeyError, TypeError, ValueError):
            # 손상된 추가 평가 기록은 기존 모델 지표의 조회를 막지 않는다.
            pass
    if isinstance(report.get("training_diagnostics"), dict):
        result["training_diagnostics"] = report["training_diagnostics"]
    if region == SEOUL and result.get("inventory_included") is not False:
        if isinstance(report.get("inventory_breakdown"), dict):
            result["inventory_breakdown"] = report["inventory_breakdown"]
        result["inventory_notes"] = report.get("inventory_notes", [])
        if comparison := read_inventory_comparison(report.get("inventory_comparison")):
            result["inventory_comparison"] = comparison
        if comparison := read_inventory_comparison(
            report.get("inventory_comparison_120")
        ):
            result["inventory_comparison_120"] = comparison
    try:
        requested = parse_months(
            manifest.get("evaluation_months", manifest.get("validation_months", []))
        )
        recorded = parse_months(report.get("evaluation_months", []))
        if requested or recorded:
            result["evaluation_months"] = list(requested or recorded)
        if (requested and recorded and requested != recorded) or (
            (requested or recorded)
            and set(requested or recorded) != set(result["monthly"])
        ):
            result["period_issue"] = "요청 월과 평가 기록이 다릅니다."
            if requested and recorded and requested != recorded:
                result["period_issue"] += f" 결과 파일 요청 월 {', '.join(recorded)}"
    except ValueError:
        result["period_issue"] = "평가 요청 기간을 확인할 수 없습니다."
    reason = report.get("selection_unavailable_reason")
    if legacy_copy:
        reason = "이전 기록의 평가 ID가 달라 개별 점수만 표시합니다."
    elif result.get("period_issue"):
        reason = result["period_issue"] + " 부분 결과는 순위에서 제외합니다."
    elif not flow_counts_match(result):
        reason = "월별·전체 표본 수가 일치하지 않아 순위에서 제외합니다."
    if isinstance(reason, str) and reason:
        result["selection_unavailable_reason"] = reason
        result.pop("pooled_flows", None)
    if (metric := report.get("selection_metric")) in SELECTION_METRICS:

        def averages(row: dict) -> dict:
            if result.get("selection_unavailable_reason"):
                return dict.fromkeys(SELECTION_METRICS)
            return {key: target_average(row, key, horizon) for key in SELECTION_METRICS}

        overall = averages(result["overall"])
        result.update(
            selection_metric=metric,
            selection_score=overall[metric],
            target_averages={
                "overall": overall,
                "monthly": {
                    month: averages(row) for month, row in result["monthly"].items()
                },
            },
        )
    if (kind := report.get("evaluation_kind")) in tuple(EVALUATION_LABELS):
        result["evaluation_kind"] = kind
    for key in (
        "model_training_months",
        "model_validation_months",
    ):
        if key in report:
            try:
                result[key] = list(parse_months(report[key]))
            except ValueError:
                pass
    context = report.get("comparison_context")
    if isinstance(context, dict) and not legacy_copy:
        # A copied or partially synced metrics file must match its manifest before ranking.
        try:
            expected = comparison_context_from_references(
                region=manifest["region"],
                profile=manifest["profile"],
                target_basis=result["target_basis"],
                evaluation_kind=manifest["evaluation_kind"],
                references=manifest["datasets"],
            )
            months = parse_months(
                manifest.get("evaluation_months", manifest.get("validation_months", []))
            )
            if (
                manifest["scoring_version"] == FLOW_SCORING_VERSION
                and expected == context
                and expected["profile"] == profile
                and expected["evaluation_kind"] == result.get("evaluation_kind")
                and set(months) == set(result["monthly"])
            ):
                result["comparison_context"] = context
                comparable = manifest.get("comparison_model")
                if (
                    result["evaluation_kind"] == "independent_test"
                    and isinstance(comparable, dict)
                    and comparable == report.get("comparison_model")
                ):
                    # 구판 서울 T02 평가의 가중치는 평가 manifest에만 있다.
                    conditions = comparable.get("conditions")
                    if isinstance(conditions, dict) and "estimated_weight" not in conditions:
                        comparable = {
                            **comparable,
                            "conditions": {**conditions, **weight_metadata(saved_weight(manifest))},
                        }
                    result["comparison_model"] = comparable
        except (OSError, AttributeError, KeyError, TypeError, ValueError):
            pass
    return result


def finite_value(value: object) -> float | int | None:
    if value is None:
        return None
    try:
        if type(value) in (float, int) and math.isfinite(value):
            return value
    except OverflowError as exc:
        raise ValueError("평가 지표는 유한한 수여야 합니다.") from exc
    raise ValueError("평가 지표는 유한한 수여야 합니다.")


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
                    for metric in (
                        "mae",
                        "rmse",
                        "bias",
                        "within_1_pct",
                        "within_2_pct",
                    )
                    if not metric.endswith("_pct") or metric in row[method]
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
            raw_count = row.get("candidate_samples")
            candidates = None if raw_count is None else sample_count(raw_count)
            observed = sample_count(row["observed_samples"])
            if candidates is None and row.get("observation_coverage_pct") is not None:
                raise ValueError(
                    "재고 후보 수가 불명확한 경우 확보율을 계산할 수 없습니다."
                )
            if samples > observed or (candidates is not None and observed > candidates):
                raise ValueError("재고 비교 표본 범위를 확인하세요.")
            result.update(
                candidate_samples=candidates,
                observed_samples=observed,
                observation_coverage_pct=finite_value(row.get("observation_coverage_pct")),
            )
            if basis := inventory_sample_basis(row.get("sample_basis")):
                result["sample_basis"] = basis
        return result

    if not isinstance(report, dict):
        return None
    try:
        failures = report.get("failures", {})
        if any(
            month not in report["monthly"] or reason not in ("history", "stock")
            for month, reason in failures.items()
        ):
            return None
        return {
            "history_days": sample_count(report["history_days"]),
            **({"failures": failures} if failures else {}),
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
    model_label: str | None = None,
) -> dict[str, tuple[str, dict]]:
    reports = {}
    for root, _, minutes in _model_roots(models_dir, drive, run.region):
        if minutes is not None and minutes != run.horizon.max_minutes:
            continue
        identity_folders = list(evaluation_dir(root, run.identity).glob("eval-*"))
        previous_folders = (
            list(evaluation_dir(root, run.previous_identity).glob("eval-*"))
            if run.previous_identity != run.identity
            else []
        )
        legacy_folders = tuple(evaluation_dir(root, run.version).glob("eval-*"))
        if (previous_folders or legacy_folders) and catalog is None:
            catalog, _ = list_model_runs(models_dir, drive, region=run.region)
        if previous_folders and not any(
            item.identity != run.identity
            and item.previous_identity == run.previous_identity
            for item in catalog or ()
        ):
            identity_folders.extend(previous_folders)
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
                months = parse_months(
                    manifest.get(
                        "evaluation_months", manifest.get("validation_months", [])
                    )
                )
                identity = manifest.get("model_identity")
                parent = folder.parent.name
                linked = identity == (None if parent == run.version else parent) and (
                    parent == run.identity
                    or manifest.get("model_run_id") == run.version
                )
                if (
                    artifact_region(manifest) != run.region
                    or manifest.get("run_id") != folder.name
                    or manifest.get("max_minutes", 60) != run.horizon.max_minutes
                    or not linked
                    or manifest.get("profile") != run.profile
                    or manifest.get("algorithm") != run.algorithm
                    or not months
                ):
                    continue
            except (OSError, TypeError, ValueError):
                continue
            report = read_report(
                artifacts / "metrics.json",
                run.profile,
                region=run.region,
                legacy_model_run_id=run.version if folder in legacy_folders else None,
            )
            if report and report.get("max_minutes", 60) == run.horizon.max_minutes:
                # Reloaded evaluations must still belong to the baseline/Trial used to score them.
                if "comparison_model" in report and report[
                    "comparison_model"
                ] != comparison_model(run.manifest):
                    report.pop("comparison_model")
                operator = Operator.from_manifest(manifest)
                kind = manifest.get("evaluation_kind")
                phase = (
                    EVALUATION_LABELS[kind]
                    if kind in tuple(EVALUATION_LABELS)
                    else "재검증"
                )
                label = evaluation_label(
                    model_label or run.label,
                    phase,
                    months[0],
                    months[-1],
                    operator,
                    folder.name,
                )
                reports[key] = (label, report)
    return reports
