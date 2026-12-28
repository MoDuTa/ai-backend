"""동기화된 학습셋으로 모델 C를 학습하고 로컬 실행을 팀 Drive에 게시한다."""

import json
from hashlib import sha256
from pathlib import Path
from typing import get_args

from ai_backend.drive.job_schema import Request, consecutive
from ai_backend.drive.training_requests import REQUIRED, ModelRoot
from ai_backend.features.data_versions import checksum, dataset_id_from_hashes
from ai_backend.features.dataset_catalog import shared_training_dir
from ai_backend.features.registry import INVENTORY_COUNTS, RENTAL_COUNTS
from ai_backend.features.sharing_policy import check_dataset
from ai_backend.storage.filesystem import FileStore
from ai_backend.storage.inputs import input_path
from ai_backend.training.model_catalog import read_model_run
from ai_backend.training.prediction_horizons import PredictionHorizon
from ai_backend.training.run_history import (
    Operator,
    artifacts_to_publish,
    publish_run,
    shared_manifest_bytes,
)
from ai_backend.training.train_model_c import Selection, train_model_c


def inside(root: Path, path: Path) -> Path:
    """공유 경로의 심볼릭 링크·정션으로 다른 위치를 읽거나 쓰지 않는다."""
    return FileStore(root).checked(path, "Drive 하위 폴더 연결 경로를 확인하세요.")


def train(request: Request, run_id, drive, models, tracking, versions, report):
    spec = request.training
    if request.kind != "train" or not spec or not consecutive(spec.validation_months):
        raise ValueError("연속된 검증 월을 가진 학습 요청이 필요합니다.")
    datasets = PredictionHorizon(spec.max_minutes).dataset_root(
        shared_training_dir(drive)
    )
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

    train_model_c(
        datasets,
        models,
        Selection(
            spec.profile,
            spec.training_months,
            spec.validation_months[0],
            spec.validation_months[-1],
            spec.max_minutes,
        ),
        inventory_dir=inside(drive, input_path(drive, INVENTORY_COUNTS)),
        rental_dir=inside(drive, input_path(drive, RENTAL_COUNTS)),
        algorithm=spec.algorithm,
        run_id=run_id,
        run_title=spec.title,
        operator=Operator(request.operator_id),
        tracking_dir=tracking,
        require_tracking=True,
        progress=report,
        expected_datasets=expected,
    )


def publish(
    request: Request, folder: Path, drive: Path
) -> tuple[dict[str, str], ModelRoot]:
    """재시작 때도 해당 요청의 완성된 모델만 같은 실행 ID로 게시한다."""
    spec = request.training
    model = read_model_run(folder, "Worker")
    if (
        not spec
        # 원격 요청은 전체 열 학습만 지원하므로 다른 작업의 선택 모델을 게시하지 않는다.
        or model.training_features is not None
        or model.algorithm != spec.algorithm
        or model.horizon.max_minutes != spec.max_minutes
        or model.profile != spec.profile
        or model.training_months != spec.training_months
        or model.validation_months != spec.validation_months
        or model.manifest.get("operator_id") != request.operator_id
        or model.manifest.get("run_id") != folder.name
    ):
        raise ValueError("저장된 모델의 학습 조건이 요청과 다릅니다.")
    remote = inside(
        drive, model.horizon.model_root(drive) / spec.algorithm / folder.name
    )
    files = artifacts_to_publish(folder, False)
    expected = {"run.json": checksum(inside(folder, folder / "run.json"))}
    for file in files:
        source = inside(folder, file)
        expected["artifacts/" + file.name] = (
            sha256(shared_manifest_bytes(source)).hexdigest()
            if file.name == "manifest.json"
            else checksum(source)
        )
    for key in expected:
        inside(drive, remote / key)
    published = inside(drive, publish_run(folder, drive))
    # 동기화 중 폴더 우선순위가 바뀌어도 실제 게시한 위치에서만 완료를 확인한다.
    for root in get_args(ModelRoot):
        if published == model.horizon.dataset_root(drive / root) / spec.algorithm / folder.name:
            return expected, root
    raise ValueError("요청한 모델의 게시 위치가 올바르지 않습니다.")
