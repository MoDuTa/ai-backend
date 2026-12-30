"""학습 전 한 타깃의 입력 규모와 이 PC의 여유 자원을 비교한다."""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from shutil import disk_usage

import psutil
import pyarrow.parquet as pq

from ai_backend.features import target_bundle
from ai_backend.features.monthly_quality import read_quality, read_report
from ai_backend.scratch import scratch_root
from ai_backend.training.daejeon_policy import WEIGHTED
from ai_backend.training.feature_selection import training_columns
from ai_backend.training.prediction_horizons import PredictionHorizon

GIB = 1024**3
NOTES = {
    "lightgbm": "디스크 메모리맵을 사용합니다. 학습용 구간화 데이터는 별도입니다.",
    "random_forest": "메모리맵 외에 트리 수·깊이와 병렬 작업에 따라 RAM이 늘어납니다.",
    "catboost": "한 모델의 전체 Pool과 범주 통계, 임시 TSV 공간이 추가로 필요합니다.",
    "xgboost": "배치에서 만드는 QuantileDMatrix와 히스토그램의 메모리는 별도입니다.",
}


@dataclass(frozen=True)
class EstimateInput:
    folder: Path
    models: Path
    training: tuple[str, ...]
    validation: tuple[str, ...]
    horizon: PredictionHorizon
    algorithm: str
    variants: tuple[tuple[str, ...] | None, ...]
    policy: str | None = None
    seoul_weight: float = 1.0


@dataclass(frozen=True)
class Estimate:
    rows: int
    columns: int
    matrix: int
    validation_copy: int
    scratch: int
    upper_bound: bool
    previous_peak: int | None


def _previous_peak(folder: Path, rows: int, width: int) -> int | None:
    """최근 비슷한 크기의 완료 워커만 참고한다. 실패·중단 표본은 최대치로 쓰지 않는다."""
    peaks = []
    for log in sorted((folder / ".catboost").glob("run-*.jsonl"), reverse=True)[:5]:
        try:
            if log.stat().st_size > 8 * 1024**2:
                continue
            target = None
            with log.open(encoding="utf-8") as stream:
                for line in stream:
                    event = json.loads(line)
                    if event["stage"] == "prepare":
                        target = None
                        if (
                            event["features"] == width
                            and rows * 0.8 <= event["rows"] <= rows * 1.2
                        ):
                            target = event["target"]
                    elif (
                        target
                        and event["stage"] == "worker_exited"
                        and event["target"] == target
                    ):
                        peak = event.get("worker_peak_sample_bytes")
                        if type(peak) is int and peak > 0:
                            peaks.append(peak)
                        target = None
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return max(peaks, default=None)


def _local_path(folder: Path) -> Path:
    # Windows 기본 경로 한도를 넘는 긴 피처 조합도 통계 파일을 읽을 수 있게 한다.
    if os.name == "nt" and folder.is_absolute() and len(folder.drive) == 2:
        return Path("\\\\?\\" + os.path.abspath(folder))
    return folder


def _month(folder: Path, horizon: PredictionHorizon, policy=None):
    """품질표는 이미 대여소·시각으로 결합한 개수다. 구버전은 파일 하단 메타데이터만 읽는다."""
    manifest = read_report(folder / "manifest.json")
    if target_bundle.is_bundle(manifest):
        from ai_backend.features.unified import read_coverage_snapshot

        manifest, quality = read_coverage_snapshot(folder, manifest)
        manifest = target_bundle.choose(manifest, policy)
        quality = {**quality, **quality["target_files"][manifest["target_file"]],
                   "dataset_id": manifest["dataset_id"]}
    elif policy is not None:
        raise ValueError("단일 정답 학습셋의 정책은 변경할 수 없습니다.")
    else:
        quality = read_quality(folder / "quality.json")
    if quality and quality["dataset_id"] == manifest.get("dataset_id"):
        columns = set(quality["feature_missing"]) - {"snapshot_month"}
        if not columns:
            raise ValueError("피처 목록 누락")
        if "model_station_id" not in columns:
            columns.add("station_no")
        coverage = quality["target_coverage"]
        counts = [coverage[key]["count"] for key in horizon.target_columns]
        if not all(
            type(n) is int and 0 <= n <= quality["matched_target_rows"] for n in counts
        ):
            raise ValueError("정답 수 오류")
        return manifest, columns, counts, False
    if manifest.get("quality_file"):
        raise ValueError("품질 기록 누락 또는 판본 불일치")
    # 이전 파일은 유효 정답 개수가 없어 두 파일 중 더 작은 행 수로 상한을 잡는다.
    with (folder / "features.parquet").open("rb") as source:
        features = pq.read_metadata(source)
    with (folder / "targets.parquet").open("rb") as source:
        targets = pq.read_metadata(source)
    if not set(horizon.target_columns) <= set(targets.schema.names):
        raise ValueError("정답 구간 불일치")
    columns = set(features.schema.names) - {"snapshot_month", "prediction_at_kst"}
    if "model_station_id" in columns:
        columns.discard("station_no")
    return (
        manifest,
        columns,
        [min(features.num_rows, targets.num_rows)] * horizon.model_count,
        True,
    )


def estimate(inputs: EstimateInput) -> Estimate:
    # 타깃별 월 합계를 먼저 구한다. 월별 최댓값의 합이나 여섯 모델의 합은 과대 추정한다.
    totals = [0] * inputs.horizon.model_count
    expected = None
    upper = False
    root = _local_path(inputs.folder)
    for month in inputs.training:
        folder = root / month
        (folder / "features.parquet").stat()
        if not inputs.folder.name.startswith(target_bundle.PREFIX):
            (folder / target_bundle.LEGACY).stat()
        manifest, columns, counts, fallback = _month(folder, inputs.horizon, inputs.policy)
        if target_bundle.is_bundle(manifest):
            (folder / manifest["target_file"]).stat()
        basis = manifest.get("target_basis")
        available = tuple(sorted(columns))
        selected = tuple(
            training_columns(available, manifest, groups, month)
            if groups is not None
            else available
            for groups in inputs.variants
        )
        if expected is not None and expected != (basis, selected):
            raise ValueError("월별 입력 불일치")
        expected = basis, selected
        upper |= fallback
        totals = [a + b for a, b in zip(totals, counts, strict=True)]
    if (
        not expected
        or not all(totals)
        or len(set(inputs.training)) != len(inputs.training)
    ):
        raise ValueError("학습 정답 부족")
    rows = max(totals)
    basis, selected = expected
    width = max(map(len, selected))
    # RF 정답은 float64, 대전 C 및 가중 서울 T02는 float32 가중치가 추가된다.
    matrix = rows * (
        4 * width
        + (8 if inputs.algorithm == "random_forest" else 4)
        + (4 if basis == WEIGHTED or inputs.seoul_weight != 1 else 0)
    )
    copied = 0
    for month in inputs.validation:
        folder = root / month
        target = target_bundle.LEGACY
        if inputs.folder.name.startswith(target_bundle.PREFIX):
            info, _, _, _ = _month(folder, inputs.horizon, inputs.policy)
            if info["target_basis"] != basis:
                raise ValueError("검증 월의 정답 기준이 다릅니다.")
            target = info["target_file"]
        copied += sum((folder / name).stat().st_size for name in ("features.parquet", target))
    scratch = copied + (
        matrix if inputs.algorithm in ("lightgbm", "random_forest") else 0
    )
    peak = None
    if inputs.algorithm == "catboost":
        try:
            peak = _previous_peak(inputs.models, rows, width)
        except OSError:
            pass  # 진단 로그에 접근하지 못해도 월별 품질표의 예상량은 유효하다.
    return Estimate(rows, width, matrix, copied, scratch, upper, peak)


def size(value: int) -> str:
    if value < 1024**2:
        return f"{value:,} B"
    if value < GIB:
        return f"{value / 1024**2:.1f} MiB"
    return f"{value / GIB:.2f} GiB"


def resource_summary(inputs: EstimateInput) -> str:
    """실행 차단 조건이 아닌 가용량 대비 입력 규모 경고. 실제 최대 RSS는 보장하지 않는다."""
    try:
        ram = psutil.virtual_memory().available
    except (OSError, psutil.Error):
        ram = None
    try:
        free = disk_usage(scratch_root()).free
    except (OSError, RuntimeError, ValueError):
        free = None
    status = [
        "가용 RAM " + (size(ram) if ram is not None else "확인 불가"),
        "임시 디스크 여유 " + (size(free) if free is not None else "확인 불가"),
    ]
    try:
        result = estimate(inputs)
    except FileNotFoundError:
        return (
            " · ".join(status)
            + "\n월별 파일이 모두 준비되면 다시 계산하세요. 워크플로우는 생성 후 자동 계산합니다."
        )
    except (OSError, KeyError, TypeError, ValueError, OverflowError):
        return (
            " · ".join(status)
            + "\n예상량 확인 불가 · 월별 피처와 정답, 품질 기록을 확인하세요."
        )
    need = max(result.matrix, result.previous_peak or 0)
    warnings = []
    if ram:
        status[0] += f" (입력 환산량은 가용 RAM의 {result.matrix / ram:.0%})"
    if ram is not None and need >= ram * 0.5:
        warnings.append("RAM 부족 위험" if need >= ram else "RAM 여유 주의")
    if free is not None and result.scratch >= free:
        warnings.append("임시 디스크 부족 위험")
    label = "행 수 상한" if result.upper_bound else "기간 경계 제외 전"
    lines = [
        f"최대 입력 환산 {size(result.matrix)} · {result.rows:,}행 × 피처 {result.columns}개 ({label})",
        " · ".join(status),
        f"임시 공간 추정 {size(result.scratch)} · 검증 사본"
        + (" + 메모리맵" if result.scratch > result.validation_copy else "")
        + "만 포함",
    ]
    if result.previous_peak:
        lines.append(
            f"유사 CatBoost 워커의 이전 최대 관측 RAM {size(result.previous_peak)}"
        )
    if warnings:
        lines.insert(0, " · ".join(warnings))
    lines.append(
        "순차 학습 1개 기준이며 실제 최대 RAM과 다릅니다. "
        + NOTES.get(inputs.algorithm, "모델 내부 메모리는 별도입니다.")
    )
    return "\n".join(lines)
