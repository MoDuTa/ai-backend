"""Publish versioned snapshots of completed local Optuna studies to the team Drive."""

import json
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from ai_backend.features.publish_directory import publish_directory
from ai_backend.features.regions import (
    DAEJEON,
    SEOUL,
    shared_artifact_dir,
    training_region,
)
from ai_backend.features.sharing_policy import NOTICE, restricted
from ai_backend.training.daejeon_policy import metadata as policy_metadata
from ai_backend.training.experiment_metadata import study_inputs
from ai_backend.training.lightgbm_early_stopping import trial_rounds
from ai_backend.training.model_c_data import validation_months
from ai_backend.training.model_c_metrics import SELECTION_METRICS, target_average
from ai_backend.training.prediction_horizons import PredictionHorizon
from ai_backend.training.run_history import redact_user_home
from ai_backend.training.training_settings import resolve_training_settings
from ai_backend.training.tuning_options import saved_tuning_options
from ai_backend.training.tuning_pruning import validate_pruning_history
from ai_backend.training.tuning_storage import local_study_database, rank_trial_records

UUID = re.compile(r"[a-f0-9]{32}")
DIGEST = re.compile(r"[a-f0-9]{64}")
FORMAT_VERSION = 2
MODEL_STUDY_FILE = "source_study.json"


def _json_bytes(value: object) -> bytes:
    # Stable across machines, CLI output and a fresh read of the same Optuna DB.
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")


def _validate(report: dict) -> None:
    """Refuse incomplete or inconsistent recommendations before another PC can use them."""
    study_inputs(report)
    controls = saved_tuning_options(report)
    space = None
    if controls.version == 2 or "search_space" in report:
        space = controls.space(report["algorithm"], report["search_space"])
        if controls.version == 2 and space.to_dict() != report["search_space"]:
            raise ValueError("Study의 실제 탐색 공간 전체가 필요합니다.")
    if report["status"] != "COMPLETE" or report["remaining_trials"] != 0:
        raise ValueError("완료한 Study만 공유할 수 있습니다.")
    local_study_database(Path("."), report["study_id"])
    if (
        not UUID.fullmatch(report["study_uuid"])
        or report["selection_metric"] not in SELECTION_METRICS
    ):
        raise ValueError("Study 식별자 또는 선택 지표가 올바르지 않습니다.")
    train, valid, profile = (
        report["training_months"],
        report["validation_months"],
        report["profile"],
    )
    if not valid or not all(
        isinstance(report.get(key), str) and report[key]
        for key in ("region", "profile", "target_basis", "scoring_version")
    ):
        raise ValueError("Study의 지역·학습셋·정답·평가 기준 정보가 필요합니다.")
    refs = report["datasets"]
    expected = {
        (f"{profile}/{m}", kind)
        for months, kind in ((train, "training"), (valid, "validation"))
        for m in months
    }
    actual = {
        (ref["name"], ref["context"]) for ref in refs if DIGEST.fullmatch(ref["sha256"])
    }
    if (
        actual != expected
        or len(refs) != len(expected)
        or train != sorted(set(train))
        or tuple(valid)
        != validation_months(tuple(train), valid[0], valid[-1], set(train + valid))
    ):
        raise ValueError("Study의 학습·검증 월과 데이터 버전이 일치하지 않습니다.")

    horizon = PredictionHorizon(report.get("max_minutes", 60))
    if horizon.max_minutes == 120 and (
        report.get("final_refit_fits") != horizon.model_count
        or report.get("planned_trial_fits") != report["n_trials"] * horizon.model_count
    ):
        raise ValueError("120분 Study의 학습 모델 수가 일치하지 않습니다.")
    trials = report["trials"]
    numbers = [t["number"] for t in trials]
    counts = Counter(t["state"] for t in trials)
    if (
        len(numbers) != len(set(numbers))
        or any(type(n) is not int or n < 0 for n in numbers)
        or set(counts) - {"COMPLETE", "FAIL", "PRUNED", "INTERRUPTED"}
        or counts != report["trial_counts"]
        or len(trials) - counts["INTERRUPTED"] != report["n_trials"]
    ):
        raise ValueError("공유 Study의 Trial 목록과 완료 건수가 일치하지 않습니다.")

    # Every completed trial is part of the shared snapshot, even if unranked.
    for trial in trials:
        if controls.pruning and trial["state"] == "PRUNED":
            space.validate_trial(trial.get("params"), trial["training_settings"])
            if any(k in trial for k in ("validation", "best_rounds_by_target", "executed_rounds_by_target")):
                raise ValueError("Pruning 탈락 후보에는 전체 검증이나 반복 맵을 기록할 수 없습니다.")
        if trial["state"] != "COMPLETE":
            continue
        settings = trial["training_settings"]
        if resolve_training_settings(report["algorithm"], settings) != settings:
            raise ValueError("추천 Trial에 실제 적용한 설정 전체가 필요합니다.")
        if space is not None:
            space.validate_trial(trial.get("params"), settings)
        scores = trial["validation"]
        if scores.get("max_minutes", 60) != horizon.max_minutes:
            raise ValueError("Trial과 Study의 예측 시간이 다릅니다.")
        for metric in SELECTION_METRICS:
            value = target_average(scores["overall"], metric, horizon)
            if value is None or scores["target_averages"]["overall"][metric] != value:
                raise ValueError(
                    "Trial의 타깃별 점수와 전체 검증 점수가 일치하지 않습니다."
                )
        if (
            trial["score"]
            != scores["target_averages"]["overall"][report["selection_metric"]]
        ):
            raise ValueError("Trial의 점수가 선택한 지표와 일치하지 않습니다.")
    ranked = rank_trial_records(trials, report)
    if controls.pruning:
        validate_pruning_history(report, controls.pruning, trials, set(dict(ranked)))
    if not ranked or report["ranking"] != [{"trial": n, "score": v} for n, v in ranked]:
        raise ValueError("추천 순위와 완료한 Trial의 점수가 일치하지 않습니다.")


def _portable_report(report: dict) -> dict:
    try:
        _validate(report)
        # Prefect and MLflow run IDs identify a local execution. The durable identity
        # is the Optuna UUID, even when the same named Study is resumed or extended.
        fields = (
            "study_id",
            "study_uuid",
            "local_only",
            "region",
            "profile",
            "algorithm",
            "algorithm_version",
            "optuna_version",
            "code_version",
            "training_months",
            "validation_months",
            "datasets",
            "training_rows",
            "validation_rows",
            "target_boundaries",
            "target_basis",
            "scoring_version",
            "selection_metric",
            "search_space",
            "tuning_options",
            "monitor_metadata",
            "sampler",
            "seed",
            "timeout_seconds",
            "n_trials",
            "max_minutes",
            "planned_trial_fits",
            "final_refit_fits",
            "status",
            "remaining_trials",
            "ranking",
            "trial_counts",
        )
        metadata = {k: report[k] for k in fields if k in report}
        metadata.update(study_inputs(report))
        controls = saved_tuning_options(report)
        if controls.pruning and report["region"] == DAEJEON:
            # 단일 정답도 통합 학습셋과 같은 정책 필드로 비교 해시를 복원한다.
            metadata.update(policy_metadata(report["target_basis"]))
        public_trials = []
        for t in report["trials"]:
            item = {
                k: t[k]
                for k in (
                    "number",
                    "state",
                    "score",
                    "duration_seconds",
                    "params",
                    "training_settings",
                    "validation",
                )
                if k in t
            }
            if t["state"] == "COMPLETE":
                item.update(trial_rounds(
                    t, PredictionHorizon(report.get("max_minutes", 60)).targets,
                    controls.early_stopping is not None,
                ))
            if controls.pruning and t["state"] in {"COMPLETE", "PRUNED"}:
                # _validate가 허용 필드와 값 전체를 재구성한 결과와 대조했다.
                item["pruning_context"] = t["pruning_context"]
                if "pruning_steps" in t:
                    item["pruning_steps"] = t["pruning_steps"]
                if t["state"] == "PRUNED":
                    item["score"] = None
                    item.pop("validation", None)
            # New snapshots exclude free-form local exceptions (paths and credentials).
            if t.get("error") and "tuning_options" not in report:
                item["error"] = redact_user_home(t["error"])
            public_trials.append(item)
        return {**metadata, "trials": public_trials}
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("공유에 필요한 Study 정보가 올바르지 않습니다.") from exc


def _files(report: dict) -> tuple[bytes, bytes]:
    metadata = _portable_report(report)
    trial_bytes = _json_bytes(metadata.pop("trials"))
    return _json_bytes(
        {
            "format_version": FORMAT_VERSION if "tuning_options" in metadata else 1,
            "trials_sha256": sha256(trial_bytes).hexdigest(),
            "study": metadata,
        }
    ), trial_bytes


def study_snapshot_digest(report: dict) -> str:
    """Identify the exact completed version, including every trial and its settings."""
    return sha256(_files(report)[0]).hexdigest()


def _root(drive: Path, region: str) -> Path:
    if not drive.is_dir():
        raise FileNotFoundError("연결된 공유 Drive 폴더가 없습니다.")
    return shared_artifact_dir(drive.resolve(), "tuning_studies", region)


def _child(folder: Path, name: str) -> Path:
    path = folder / name
    # The parent was already checked. Inspect the child itself so concurrent
    # creators need not resolve a Windows path whose last components do not exist yet.
    if path.is_symlink() or path.is_junction():
        raise ValueError("Study 공유 경로가 다른 위치를 가리킵니다.")
    return path


def _version_dir(root: Path, uuid: str, digest: str) -> Path:
    if not UUID.fullmatch(uuid) or not DIGEST.fullmatch(digest):
        raise ValueError("공유 Study 식별자 형식을 확인하세요.")
    return _child(_child(root, uuid), digest)


def publish_study(drive: Path, report: dict) -> str:
    """Publish immutable JSON files together. On concurrent publication verify the winner."""
    if report.get("local_only") or restricted(report.get("profile", "")):
        raise ValueError(NOTICE)
    metadata, trials = _files(report)
    digest = sha256(metadata).hexdigest()
    dest = _version_dir(_root(drive, report["region"]), report["study_uuid"], digest)
    payload = {"study.json": metadata, "trials.json": trials}

    def verify_existing() -> None:
        for name, expected in payload.items():
            path = _child(dest, name)
            if not path.is_file() or path.read_bytes() != expected:
                raise ValueError(
                    "기존 공유 Study의 파일이 누락되었거나 체크섬이 다릅니다."
                )

    if dest.exists():
        verify_existing()
        return digest
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".publish-", dir=dest.parent) as scratch:
        staged = Path(scratch)
        for name, data in payload.items():
            (staged / name).write_bytes(data)
        try:
            publish_directory(staged, dest)
        except OSError:
            if not dest.is_dir():
                raise
            verify_existing()
    return digest


def _manifest(folder: Path) -> dict:
    raw = _child(folder, "study.json").read_bytes()
    if sha256(raw).hexdigest() != folder.name:
        raise ValueError("공유 Study 요약의 체크섬이 일치하지 않습니다.")
    manifest = json.loads(raw)
    if (
        type(manifest["format_version"]) is not int
        or manifest["format_version"] != (
            FORMAT_VERSION if "tuning_options" in manifest["study"] else 1
        )
        or manifest["study"]["study_uuid"] != folder.parent.name
        or not DIGEST.fullmatch(manifest["trials_sha256"])
    ):
        raise ValueError("공유 Study의 형식 또는 식별자가 올바르지 않습니다.")
    saved_tuning_options(manifest["study"])
    return manifest


def read_shared_study(
    drive: Path, uuid: str, digest: str, *, region: str = SEOUL
) -> dict:
    folder = _version_dir(_root(drive, region), uuid, digest)
    try:
        manifest = _manifest(folder)
        if manifest["study"]["region"] != region:
            raise ValueError("공유 Study와 보관 폴더의 지역이 다릅니다.")
        raw = _child(folder, "trials.json").read_bytes()
        if sha256(raw).hexdigest() != manifest["trials_sha256"]:
            raise ValueError("공유 Study의 Trial 체크섬이 일치하지 않습니다.")
        report = {
            **manifest["study"],
            "trials": json.loads(raw),
            "share_digest": digest,
        }
        _validate(report)
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("공유 Study 파일에 필요한 정보가 없습니다.") from exc
    return report


def _verify_origin(report: dict, origin: dict) -> None:
    from ai_backend.training.tuning_origin import trial_origin

    if trial_origin(report, origin.get("trial_number")) != origin:
        raise ValueError("공유할 Study 버전 또는 Trial이 모델의 원본 기록과 다릅니다.")


def save_model_study(folder: Path, origin: dict, report: dict) -> None:
    """Store the portable snapshot inside the model's staging directory before publication."""
    snapshot = _portable_report(report)
    _verify_origin(snapshot, origin)
    (folder / MODEL_STUDY_FILE).write_bytes(_json_bytes(snapshot))


def ensure_origin_study(
    drive: Path,
    origin: dict,
    source_study: dict | None,
    *,
    local_run: Path | None = None,
) -> None:
    """Make the exact Study revision and selected Trial available before sharing its model."""
    uuid, digest = origin.get("study_uuid"), origin.get("share_digest")
    if (
        not isinstance(uuid, str)
        or not isinstance(digest, str)
        or not DIGEST.fullmatch(digest)
    ):
        raise ValueError(
            "완료한 원본 Study 버전을 확인할 수 없어 추천 모델을 공유할 수 없습니다."
        )
    if source_study is None and local_run is not None:
        snapshot = _child(local_run, MODEL_STUDY_FILE)
        if snapshot.exists():
            source_study = json.loads(snapshot.read_bytes())
            if not isinstance(source_study, dict):
                raise ValueError(
                    "로컬 모델의 원본 Study 사본 형식을 확인할 수 없습니다."
                )
    # Older bundles can still reference a verified snapshot already on this Drive.
    report = (
        source_study
        if source_study is not None
        else read_shared_study(drive, uuid, digest, region=training_region(origin.get("region")))
    )
    _verify_origin(report, origin)
    if source_study is not None:
        publish_study(drive, source_study)


def list_shared_studies(drive: Path, *, region: str = SEOUL) -> dict[str, str]:
    """List versions without fetching trial histories until a user opens a snapshot."""
    root = _root(drive, region)
    if not root.is_dir():
        return {}
    items = []
    for folder in root.glob("*/*"):
        try:
            folder = _version_dir(root, folder.parent.name, folder.name)
            if not _child(folder, "trials.json").is_file():
                continue
            data = _manifest(folder)["study"]
            if data["region"] != region:
                continue
            label = f"{data['study_id']} · {data['algorithm']} · {data['n_trials']} Trial · {folder.name[:10]}"
            items.append(
                (
                    folder.stat().st_mtime_ns,
                    f"{folder.parent.name}/{folder.name}",
                    label,
                )
            )
        except (OSError, ValueError, KeyError, TypeError):
            # Ignore staged directories and partially synchronized Drive copies.
            continue
    return {key: label for _, key, label in sorted(items, reverse=True)}
