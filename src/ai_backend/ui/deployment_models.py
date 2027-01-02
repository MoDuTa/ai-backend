"""배포 탭의 모델 선택 자료. 목록은 명세를 읽고 선택한 후보만 가중치를 검사한다."""

import re
from dataclasses import dataclass
from pathlib import Path

from ai_backend.checkpoint_files import direct_path
from ai_backend.features.data_versions import checksum
from ai_backend.inference.artifacts import HEX, LIVE_FORMAT, MIB, forecast_files
from ai_backend.inference.package import (
    check_policy_deployment_compatibility,
    forecast_manifest,
)
from ai_backend.rebalancing.regions import SEOUL, get_region
from ai_backend.training.model_c_metrics import SELECTION_METRICS, target_average
from ai_backend.training.model_catalog import (
    ModelRun,
    discover_model_runs,
    finite_value,
    saved_report,
)

from .rl_runs import SavedRun, checkpoint_steps, read_step

_INVALID = (
    OSError,
    KeyError,
    IndexError,
    AttributeError,
    TypeError,
    ValueError,
    OverflowError,
)


@dataclass(frozen=True)
class DeploymentCandidate:
    region: str
    kind: str
    source: str
    folder: Path
    run_id: str
    title: str
    algorithm: str
    columns: tuple[str, ...]
    training: tuple[str, ...]
    validation: tuple[str, ...]
    metrics: dict[str, float]
    weights: tuple[tuple[Path, str], ...]
    blocked_reason: str | None
    steps: int | None = None
    available_steps: tuple[int, ...] = ()
    manifest_sha256: str = ""

    @property
    def status(self) -> str:
        if self.blocked_reason is not None:
            return "제외"
        if self.steps is not None:
            return "로컬 전용 · 배포 변환 승인 필요"
        return "패키지 생성 후보"

    def verify_weights(self) -> None:
        """목록을 연 뒤 동기화 등으로 바뀐 모델은 선택 시 거절한다."""
        if self.blocked_reason is not None:
            raise ValueError(self.blocked_reason)
        for path, expected in self.weights:
            if (
                not direct_path(self.folder, path)
                or not path.is_file()
                or checksum(path) != expected
            ):
                raise ValueError(f"모델 파일 경로 또는 체크섬 불일치 · {path.name}")


def _check_file(folder: Path, path: Path, digest: str, limit: int) -> None:
    if (
        not direct_path(folder, path)
        or not path.is_file()
        or not 0 < path.stat().st_size <= limit
    ):
        raise ValueError(f"파일 경로 또는 크기 오류 · {path.name}")
    if not isinstance(digest, str) or not re.fullmatch(HEX, digest):
        raise ValueError(f"SHA-256 형식 오류 · {path.name}")


def _forecast_candidate(run: ModelRun) -> DeploymentCandidate:
    folder = run.artifact_dir
    reason = None
    weights = ()
    manifest_digest = run.manifest_sha256
    try:
        if run.manifest.get("region") != run.region:
            raise ValueError("학습 명세에 지역이 필요합니다.")
        record = forecast_manifest(run)
        forecast_files(dict(record, format=LIVE_FORMAT), split=True)
        manifest = folder / "manifest.json"
        marker = folder / "COMPLETE"
        if (
            not manifest_digest
            or not direct_path(folder, manifest)
            or not direct_path(folder, marker)
        ):
            raise ValueError("모델 명세 또는 완료 표시 경로 오류")
        if (
            marker.exists()
            and marker.read_text(encoding="ascii").strip() != manifest_digest
        ):
            raise ValueError("모델 명세의 완료 체크섬 불일치")
        weights = tuple(
            (path, run.manifest["model_sha256"][target])
            for target, path in run.files.items()
        )
        for path, weight_digest in weights:
            _check_file(folder, path, weight_digest, 256 * MIB)
    except _INVALID as exc:
        reason = str(exc) or type(exc).__name__

    metrics = {}
    try:
        report = saved_report(run)
        if report and not report.get("selection_unavailable_reason"):
            for key in SELECTION_METRICS:
                value = target_average(report["overall"], key, run.horizon)
                if value is not None:
                    metrics[key] = value
    except _INVALID:
        # 검증 보고서가 일부만 동기화된 경우 점수는 미기록으로 표시한다.
        pass
    run_id = run.manifest.get("run_id")
    return DeploymentCandidate(
        region=run.region,
        kind="forecast",
        source=run.source,
        folder=folder,
        run_id=run_id if isinstance(run_id, str) and run_id else run.version,
        title=run.title,
        algorithm=run.algorithm,
        columns=run.columns,
        training=run.training_months,
        validation=run.validation_months,
        metrics=metrics,
        weights=weights,
        blocked_reason=reason,
        manifest_sha256=manifest_digest,
    )


def _check_policy(saved: SavedRun) -> None:
    if saved.policy not in ("E0-A", "T") or saved.spec["purpose"] != "main":
        raise ValueError("본학습 E0-A 또는 T만 지원합니다.")
    check_policy_deployment_compatibility(saved.spec)
    if saved.policy == "T" and saved.spec["predictor_version"].startswith("model-c:"):
        raise ValueError("운영 트럭은 과거 평균으로 학습한 T만 지원합니다.")
    from ai_backend.rebalancing.gym_env import policy_spec
    from ai_backend.rebalancing.joint_policy import ActionSpace
    from ai_backend.rebalancing.observations import SlotLayout

    policy = saved.spec["policy"]
    layout = SlotLayout(tuple(policy["station_ids"]), tuple(policy["center_ids"]))
    space = ActionSpace.TRUCK if saved.policy == "T" else ActionSpace.MILEAGE
    if policy_spec(layout, space, len(policy["columns"])) != policy:
        raise ValueError("운영 정책의 관측 순서 또는 행동 규격이 다릅니다.")
    if saved.policy == "T" and not any(
        sum(row["actions"]) > row["forced_actions"] for row in saved.updates
    ):
        raise ValueError("T가 직접 선택한 행동 기록이 없습니다.")
    if saved.policy == "T":
        from ai_backend.inference.split_truck import check_deployment_campaign

        check_deployment_campaign(saved.spec)


def policy_candidate(
    region: str, run_id: str, steps: int | None = None
) -> DeploymentCandidate:
    """기본은 최신 단계다. 이전 단계는 요청한 번호의 명세를 다시 확인한다."""
    root = get_region(region).run_path(run_id)
    available = tuple(checkpoint_steps(root, region=region))
    if not available:
        raise ValueError("저장된 학습 단계가 없습니다.")
    saved = read_step(root, available[0] if steps is None else steps, region=region)
    folder = root / f"step-{saved.steps:09d}"
    path = folder / "policy.pt"
    reason = None
    try:
        _check_file(folder, path, saved.checksum, 8 * MIB)
        _check_policy(saved)
    except (ImportError, *_INVALID) as exc:
        reason = str(exc) or type(exc).__name__

    last = saved.updates[-1]
    metrics = {}
    for key in ("policy_loss", "value_loss"):
        if (value := finite_value(last.get(key))) is not None:
            metrics[key] = value
    if "seoul" in last and last.get("steps", 0) > 0:
        metrics["mean_reward"] = finite_value(saved.reward(last))
    return DeploymentCandidate(
        region=region,
        kind="truck" if saved.policy == "T" else "mileage",
        source="로컬 체크포인트",
        folder=folder,
        run_id=run_id,
        title=run_id,
        algorithm=saved.policy,
        columns=tuple(saved.spec["policy"]["columns"]),
        training=tuple(saved.days),
        validation=(),
        metrics=metrics,
        weights=((path, saved.checksum),),
        blocked_reason=reason,
        steps=saved.steps,
        available_steps=available,
        manifest_sha256=saved.manifest_sha256,
    )


def list_deployment_models(
    models_dir: Path, drive: Path | None = None, *, region: str = SEOUL
) -> tuple[list[DeploymentCandidate], list[str]]:
    """같은 실행의 로컬·Drive 사본도 경로별로 검사한다."""
    root = get_region(region).directory("runs")
    runs, errors = discover_model_runs(models_dir, drive, region=region)
    candidates = []
    for run in runs:
        try:
            candidates.append(_forecast_candidate(run))
        except _INVALID as exc:
            errors.append(f"{run.folder} · {exc}")
    if root.is_dir():
        for folder in root.iterdir():
            if folder.name.startswith(".") or not folder.is_dir():
                continue
            try:
                candidates.append(policy_candidate(region, folder.name))
            except _INVALID as exc:
                errors.append(f"{folder.name} · {exc}")
    candidates.sort(key=lambda row: (row.kind, row.run_id, row.source), reverse=True)
    return candidates, errors
