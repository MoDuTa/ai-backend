"""동기화된 학습셋으로 모델 C를 학습하고 로컬 실행을 팀 Drive에 게시한다."""

import json
from pathlib import Path

from ai_backend.drive.job_schema import Request, consecutive
from ai_backend.drive.training_requests import REQUIRED
from ai_backend.features.data_versions import checksum, dataset_id_from_hashes
from ai_backend.features.dataset_catalog import shared_training_dir
from ai_backend.features.registry import INVENTORY_COUNTS, RENTAL_COUNTS
from ai_backend.features.sharing_policy import check_dataset
from ai_backend.training.model_catalog import read_model_run
from ai_backend.training.run_history import (
    Operator,
    artifacts_to_publish,
    publish_run,
)
from ai_backend.training.study_sharing import read_shared_study
from ai_backend.training.train_model_c import Selection, train_model_c
from ai_backend.training.tuning_origin import trial_origin


def inside(root: Path, path: Path) -> Path:
    """공유 경로의 심볼릭 링크·정션으로 다른 위치를 읽거나 쓰지 않는다."""
    resolved = path.resolve()
    if not resolved.is_relative_to(root.resolve()) or resolved != path.absolute():
        raise ValueError("Drive 하위 폴더 연결 경로를 확인하세요.")
    return path


def checked_inputs(spec, drive, versions):
    datasets = shared_training_dir(drive)
    expected = {}
    for month in spec.training_months + spec.validation_months:
        folder = datasets / spec.profile / month
        for name in REQUIRED:
            if not inside(drive, folder / name).is_file():
                raise ValueError(f"{month} 동기화 파일이 누락됐습니다.")
        manifest = folder / "manifest.json"
        hashes = versions[month]
        if checksum(manifest) != hashes["manifest.json"]:
            raise ValueError(f"{month} 학습셋 설명 파일이 Drive와 다릅니다.")
        info = json.loads(manifest.read_bytes())
        if info.get("month") != month:
            raise ValueError(f"{month} 학습셋 기준 월이 일치하지 않습니다.")
        if (
            info.get("quality_file")
            and not inside(drive, folder / "quality.json").is_file()
        ):
            raise ValueError(f"{month} 품질 보고서가 없습니다.")
        check_dataset(folder, info)
        # 기존 학습기가 실사용 사본을 해시하므로 대용량 Parquet을 여기서 다시 읽지 않는다.
        expected[month] = dataset_id_from_hashes(
            hashes["features.parquet"], hashes["targets.parquet"]
        )
        if info.get("dataset_id") not in (None, expected[month]):
            raise ValueError(f"{month} 학습셋 버전이 다릅니다.")

    return datasets, expected


def train(request: Request, run_id, drive, models, tracking, versions, report):
    spec = request.training
    if request.kind != "train" or not spec or not consecutive(spec.validation_months):
        raise ValueError("연속된 검증 월을 가진 학습 요청이 필요합니다.")
    datasets, expected = checked_inputs(spec, drive, versions)
    origin = study = None
    if ref := spec.tuning_reference:
        study = read_shared_study(drive, ref.study_uuid, ref.share_digest)
        origin = trial_origin(study, ref.trial_number)
        if not ref.matches(origin) or origin.get("local_only"):
            raise ValueError("공유 Study의 원본 Trial을 확인할 수 없습니다.")
        # 실제 학습에 사용하는 사본의 월별 해시와 설정은 train_model_c에서 대조한다.
    train_model_c(
        datasets,
        models,
        Selection(
            spec.profile,
            spec.training_months,
            spec.validation_months[0],
            spec.validation_months[-1],
        ),
        inventory_dir=inside(drive, drive / INVENTORY_COUNTS),
        rental_dir=inside(drive, drive / RENTAL_COUNTS),
        algorithm=spec.algorithm,
        run_id=run_id,
        run_title=spec.title,
        run_description=spec.description,
        selection_metric=spec.metric,
        settings=spec.settings,
        tuning_origin=origin,
        source_study=study,
        tuning_validation_months=spec.tuning_months,
        operator=Operator(request.operator_id),
        tracking_dir=tracking,
        require_tracking=True,
        progress=report,
        expected_datasets=expected,
    )


def publish(request: Request, folder: Path, drive: Path) -> dict[str, str]:
    """재시작 때도 해당 요청의 완성된 모델만 같은 실행 ID로 게시한다."""
    spec = request.training
    model = read_model_run(folder, "Worker")
    if (
        not spec
        or model.algorithm != spec.algorithm
        or model.profile != spec.profile
        or model.training_months != spec.training_months
        or model.validation_months != spec.validation_months
        or (
            spec.tuning_reference is not None
            and not spec.tuning_reference.matches(model.manifest.get("tuning_origin"))
        )
        or model.manifest.get("operator_id") != request.operator_id
        or model.manifest.get("run_id") != folder.name
    ):
        raise ValueError("저장된 모델의 학습 조건이 요청과 다릅니다.")
    remote = inside(drive, drive / "models" / spec.algorithm / folder.name)
    expected = publication_checksums(folder)
    for key in expected:
        inside(drive, remote / key)
    publish_run(folder, drive)
    return expected


def publication_checksums(folder: Path) -> dict[str, str]:
    """Drive API에서 대조할 로컬 실행 기록과 모델의 SHA-256을 계산한다."""
    files = artifacts_to_publish(folder, False)
    expected = {"run.json": checksum(inside(folder, folder / "run.json"))}
    for file in files:
        expected["artifacts/" + file.name] = checksum(inside(folder, file))
    return expected
