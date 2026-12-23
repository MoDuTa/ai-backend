"""Publish a complete monthly training dataset to the team's Drive."""

import json
import shutil
import tempfile
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from ai_backend.features import target_bundle, unified
from ai_backend.features.data_versions import checksum, dataset_id_from_hashes
from ai_backend.features.dataset_catalog import MONTH_PATTERN, shared_training_dir
from ai_backend.features.publish_directory import publish_directory
from ai_backend.features.regions import DAEJEON, SEOUL
from ai_backend.features.sharing_policy import check_dataset
from ai_backend.storage.filesystem import FileStore
from ai_backend.training.prediction_horizons import PredictionHorizon

DATASET_FILES = ("features.parquet", "targets.parquet", "manifest.json")
QUALITY_FILE = "quality.json"


def _recorded_copy_matches(
    destination: Path, manifest: dict, quality: dict, *, recorded_policy: bool
) -> bool:
    """기록 정책은 추정 정답의 준비 상태와 누락 사유에 관계없이 같은 기록본을 읽는다."""
    store = FileStore(destination.parent)
    path = store.checked(destination / "manifest.json")
    for name in ("features.parquet", target_bundle.RECORDED, target_bundle.ESTIMATED, QUALITY_FILE):
        store.checked(destination / name)
    existing = json.loads(path.read_bytes())
    if not isinstance(existing, dict) or existing.get("month") != destination.name:
        raise ValueError("공유 학습셋 명세 형식이 잘못됐습니다.")
    current, report = unified.read_coverage_snapshot(destination, existing)
    if recorded_policy:
        matches = target_bundle.same_recorded_version(manifest, current)
    else:
        # 기록본만 수동 게시할 때는 같은 명세 또는 추정 정답만 추가된 공유본을 허용한다.
        matches = current == manifest or target_bundle.is_estimate_append(manifest, current)
    if not matches or (
        target_bundle.recorded_quality(report) != target_bundle.recorded_quality(quality)
    ):
        return False
    target_bundle.check_bundle(current, report, destination)
    check_dataset(destination, current)
    return True


def publish_monthly_dataset(
    folder: Path,
    output_dir: Path,
    drive: Path,
    *,
    expected_id: str | None = None,
    expected_policy: str | None = None,
    selected_policy: str | None = None,
    region: str = SEOUL,
) -> Path:
    """Keep the relative layout and protect any existing shared copy."""
    if region not in (SEOUL, DAEJEON):
        raise ValueError("지원하지 않는 학습셋 지역입니다.")
    relative = FileStore(output_dir).checked(folder).resolve().relative_to(output_dir.resolve())
    parts = relative.parts
    version = parts[0] if parts and parts[0].startswith("horizon-") else None
    if version:
        parts = parts[1:]
    if region == DAEJEON and parts[:2] == ("regions", DAEJEON):
        parts = parts[2:]
        relative = Path(version, *parts) if version else Path(*parts)
    if not MONTH_PATTERN.fullmatch(folder.name) or not (
        len(parts) == 1 or (len(parts) == 2 and parts[0].startswith("features-"))
    ):
        raise ValueError(f"공유할 월별 학습셋 경로를 확인하세요. {folder}")
    if not drive.is_dir():
        raise FileNotFoundError(f"공유 Drive 폴더를 찾을 수 없습니다. {drive}")
    drive_root = drive.resolve()
    try:
        shared = shared_training_dir(drive_root, region)
    except ValueError as exc:
        raise ValueError("학습셋 공유 경로가 Drive 범위를 벗어납니다. 지역 폴더를 확인하세요.") from exc
    destination = FileStore(drive_root).checked(
        shared / relative,
        "학습셋 공유 경로가 Drive 범위를 벗어납니다.",
    )
    manifest_bytes = (folder / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if not isinstance(manifest, dict) or manifest.get("month") != folder.name:
        raise ValueError(f"학습셋 manifest의 월이 폴더와 다릅니다. {folder}")
    # 지역 항목을 쓰기 전에 만든 서울 학습셋도 그대로 공유할 수 있다.
    if manifest.get("region", SEOUL) != region:
        raise ValueError("학습셋 지역과 공유 대상 지역이 다릅니다.")

    bundle = target_bundle.is_bundle(manifest)
    quality = None
    if manifest.get("unified_schema") or folder.parent.name.startswith(unified.PREFIX):
        quality = unified.read_coverage(folder, manifest)
        target_bundle.check_bundle(manifest, quality, folder)
        unified.validate_fields(folder / "features.parquet", manifest["unified_schema"])
    policy = (selected_policy or expected_policy) if bundle else None
    selected = target_bundle.choose(manifest, policy)
    if region == DAEJEON:
        from ai_backend.training import daejeon_policy
        from ai_backend.training.model_c_data import manifest_target_basis

        # 실제로 복사할 명세에서 검사한다. 검증 이후 바뀐 정책도 게시하지 않는다.
        basis = manifest_target_basis(selected)
        if basis not in daejeon_policy.BASES.values() or (
            expected_policy is not None and basis != daejeon_policy.BASES.get(expected_policy)
        ):
            raise ValueError("대전 정답 정책과 학습셋의 정답 기준이 일치하지 않습니다.")
    minutes = manifest.get("max_minutes", 60)
    horizon = PredictionHorizon(minutes)
    if version != horizon.dataset_folder:
        raise ValueError("공유 경로와 학습셋의 예측 시간이 다릅니다.")
    if minutes == 120 and manifest.get("target_columns") != list(
        horizon.target_columns
    ):
        raise ValueError("120분 학습셋의 60~120분 정답 열을 확인하세요.")
    check_dataset(folder, manifest)
    targets = target_bundle.names(manifest)
    names = ("features.parquet", *targets, "manifest.json")
    if manifest.get("quality_file") or (folder / QUALITY_FILE).is_file():
        names += (QUALITY_FILE,)
    hashes = {
        name: sha256(manifest_bytes).hexdigest()
        if name == "manifest.json"
        else checksum(folder / name)
        for name in names
    }
    if bundle and (
        hashes["features.parquet"] != manifest["feature_id"]
        or any(hashes[name] != manifest["target_files"][name]["sha256"] for name in targets)
    ):
        raise ValueError("공유 검사 중 공통 피처 또는 정답 파일이 변경됐습니다.")
    if manifest.get("unified_schema") and (
        not hashes.get(QUALITY_FILE) or hashes[QUALITY_FILE] != manifest.get("quality_sha256")
    ):
        raise ValueError("공통 학습셋 품질표 판본이 다릅니다.")
    dataset_id = dataset_id_from_hashes(
        hashes["features.parquet"], hashes[selected.get("target_file", "targets.parquet")]
    )
    recorded_id = selected.get("dataset_id")
    if (recorded_id is not None and dataset_id != recorded_id) or (
        expected_id is not None and dataset_id != expected_id
    ):
        raise ValueError(f"학습셋 체크섬이 기록과 다릅니다. {folder}")
    if destination == folder.resolve():
        return destination

    # 최초 게시는 전체 파일을 보낸다. 기존 월의 T01·A 실행은 추정 정답 게시에 참여하지 않는다.
    recorded_policy = policy is not None and selected["target_file"] == target_bundle.RECORDED
    publish_estimate = bundle and not recorded_policy and target_bundle.ESTIMATED in targets

    def check_existing() -> None:
        if bundle and not publish_estimate:
            if _recorded_copy_matches(
                destination, manifest, quality, recorded_policy=recorded_policy
            ):
                return
        elif all(
            (destination / name).is_file() and checksum(destination / name) == digest
            for name, digest in hashes.items()
        ):
            return
        raise FileExistsError(
            f"공유 Drive에 같은 월·피처 조합의 다른 학습셋이 있습니다. {destination}"
        )

    append = False
    if destination.exists():
        if publish_estimate:
            path = FileStore(drive_root).checked(destination / "manifest.json")
            previous = json.loads(path.read_bytes())
            append = (
                target_bundle.is_bundle(previous)
                and target_bundle.ESTIMATED not in target_bundle.names(previous)
            )
        if not append:
            check_existing()
            return destination
    local_temp = Path(tempfile.gettempdir()).resolve()
    if local_temp.is_relative_to(drive_root):
        raise ValueError("공유 전 검사에 사용할 로컬 임시 폴더가 필요합니다.")
    with TemporaryDirectory(dir=local_temp) as snapshot:
        pinned = Path(snapshot)
        # 보완할 때도 검사 이후 바뀐 원본을 Drive에 쓰지 않는다. 기존 피처와 기록 정답은 복사하지 않는다.
        for name, digest in hashes.items():
            if append and name in ("features.parquet", target_bundle.RECORDED):
                continue
            shutil.copyfile(folder / name, pinned / name)
            if checksum(pinned / name) != digest:
                raise ValueError(f"공유 중 학습셋 파일이 변경됐습니다. {folder / name}")
        if append:
            from ai_backend.features.bundle_generation import append_files

            append_files(destination, pinned)
            check_existing()
            return destination
        check_dataset(pinned, manifest)
        return _publish_snapshot(pinned, destination, check_existing)


def _publish_snapshot(pinned, destination, check_existing):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".dataset-") as temporary:
        staged = Path(temporary)
        for source in pinned.iterdir():
            shutil.copyfile(source, staged / source.name)
            if checksum(staged / source.name) != checksum(source):
                raise ValueError(f"공유 파일 체크섬 불일치 · {source.name}")
        try:
            publish_directory(staged, destination)
        except OSError:
            if not destination.is_dir():
                raise
            check_existing()
    return destination
