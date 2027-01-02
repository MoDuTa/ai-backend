"""학습 PC에서 선택한 한 지역·한 모델의 배포 후보를 생성한다. 게시·승인은 별도다."""

import argparse
import json
import math
import re
from hashlib import file_digest, sha256
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from ai_backend.checkpoint_files import direct_path

PREFIXES = {"forecast": "forecast", "mileage": "policy/mileage"}
REGIONS = ("seoul", "daejeon")


def validate_deployment_version(version: str) -> None:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,39}", version):
        raise ValueError("판본은 영숫자로 시작하는 40자 이내 영숫자·밑줄·붙임표입니다.")


def check_policy_deployment_compatibility(spec: dict) -> None:
    """운영일 계약이 있는 정책에는 지점별 K·편성·시민 후보망이 필요하다."""
    if spec["execution"].get("calendar"):
        raise ValueError(
            "대전 v002 운영일 정책은 현재 운영 묶음에서 지원하지 않습니다."
        )


def _digest(path: Path) -> str:
    with path.open("rb") as fp:
        return file_digest(fp, "sha256").hexdigest()


def _copy(path: Path, output: Path, expected: str) -> None:
    # 동기화 중 원본이 바뀌어도 실제로 게시할 사본이 학습 기록과 일치해야 한다.
    if not direct_path(path.parent, path) or not path.is_file():
        raise ValueError(f"모델 파일 경로를 확인하세요. {path.name}")
    copyfile(path, output)
    if _digest(output) != expected:
        raise ValueError(f"모델 체크섬 불일치. {path.name}")


def _forecast(source: Path, stage: Path, record: dict) -> dict:
    from ai_backend.training.model_catalog import read_model_run

    run = read_model_run(source, "배포 후보")
    if run.manifest != record:
        raise ValueError("배포 후보의 학습 명세가 변경되었습니다.")
    package = forecast_manifest(run)
    for target, path in run.files.items():
        _copy(path, stage / package["models"][target], record["model_sha256"][target])
    return package


def forecast_manifest(run) -> dict:
    """목록 조회와 실제 복사에서 같은 모델 C 판정 기준을 사용한다."""
    from ai_backend.features.sharing_policy import run_local_only

    record = run.manifest
    if run.horizon.max_minutes != 120:
        raise ValueError("동일 실행의 120분 모델 C가 필요합니다.")
    if (
        record.get("local_only") is not False
        or run_local_only(record)
        or (record.get("source_study") or {}).get("local_only")
    ):
        raise ValueError("로컬 전용 모델은 배포할 수 없습니다.")
    if not isinstance(record.get("run_id"), str) or not record["run_id"].strip():
        raise ValueError("모델 C 학습 실행 ID가 필요합니다.")
    hashes = record.get("model_sha256")
    if not isinstance(hashes, dict) or hashes.keys() != run.files.keys():
        raise ValueError("타깃 6개의 학습 체크섬이 필요합니다.")

    names = {target: target + path.suffix.lower() for target, path in run.files.items()}

    # 학습 UI의 설명·실행자·학습셋 경로·튜닝 이력은 제외한다.
    keys = (
        "run_id",
        "profile",
        "feature_columns",
        "categorical",
        "category_values",
        "category_missing_token",
        "category_encoding",
        "target_basis",
        "selected_policy",
        "target_policy_version",
        "training_months",
        "validation_months",
        f"{run.algorithm}_version",
        "skops_version",
    )
    extra = {}
    if run.algorithm == "xgboost" and "training_settings" in record:
        # XGBoost의 자체 범주 사전 대조에 필요한 학습 판본 정보를 유지한다.
        from ai_backend.training.training_settings import resolve_training_settings

        settings = record["training_settings"]
        resolve_training_settings(run.algorithm, settings)
        extra["training_settings"] = settings
    return {
        **extra,
        **{key: record[key] for key in keys if key in record},
        "format": "model-c-120m-v1",
        "algorithm": run.algorithm,
        "max_minutes": 120,
        "prediction_intervals": [list(pair) for pair in run.horizon.intervals],
        "models": names,
        "sha256": {names[key]: value for key, value in hashes.items()},
    }


def _check_forecast(stage: Path) -> None:
    import duckdb
    import pyarrow as pa

    from ai_backend.training.evaluate_model_c import restore_target, saved_categories
    from ai_backend.training.model_catalog import read_model_run

    # 원본 폴더에 기대지 않고 최소 명세와 사본만으로 각 타깃을 복원한다.
    run = read_model_run(stage, "배포 후보")
    categorical = saved_categories(run)
    sample = {}
    for name in run.columns:
        value = 0.0
        if name in categorical and run.algorithm == "catboost":
            value = run.manifest.get("category_missing_token")
        if name in categorical and run.algorithm == "xgboost":
            value = (run.manifest["category_values"][name] or [0])[0]
        sample[name] = [value]
    batch = pa.record_batch(sample)
    with duckdb.connect() as db:
        for target in run.horizon.targets:
            output = restore_target(db, run, 1, target).predict(batch)[target]
            if output.shape != (1,) or not math.isfinite(output[0]):
                raise ValueError(f"단일 예측값을 확인할 수 없습니다. {target}")


def _mileage(source: Path, stage: Path, record: dict) -> dict:
    from .package_e0a import inference_spec, validate_weights

    spec = inference_spec(record)
    digest = record["sha256"]["policy.pt"]
    path = stage / "policy.pt"
    _copy(source / path.name, path, digest)
    validate_weights(path, record["normalization"])
    return {
        "format": "mileage-e0-a-v1",
        "schema": record["schema"],
        "steps": record["steps"],
        "spec": spec,
        "normalization": record["normalization"],
        "sha256": {path.name: digest},
    }


def _add_live_inputs(stage: Path, record: dict, features: Path, neighbors: Path | None):
    from .artifacts import LIVE_FORMAT, MIB

    if features.stat().st_size > 256 * MIB:
        raise ValueError("분리 API의 피처 파일은 256 MiB 이하여야 합니다.")
    _copy(features, stage / "features.parquet", _digest(features))
    record["sha256"]["features.parquet"] = _digest(stage / "features.parquet")
    record["format"] = LIVE_FORMAT
    if neighbors is not None:
        record["neighbors"] = json.loads(neighbors.read_bytes())


def _check_live(stage: Path, data: bytes):
    import numpy as np
    import pyarrow.parquet as pq

    from .artifacts import MIB, Reference, restore_component
    from .split_features import LiveColumns
    from .split_forecast import LiveModel, row_index

    if len(data) > 16 * MIB:
        raise ValueError("분리 API 명세의 크기가 16 MiB를 초과했습니다.")
    record = json.loads(data)
    ref = Reference(version=record["version"], sha256=sha256(data).hexdigest())
    region = record["region"]
    table = pq.read_table(stage / "features.parquet")
    row_index(table)
    columns = record["feature_columns"]
    dynamic = LiveColumns(region, columns, record.get("neighbors", {}), table)

    def read(name, limit):
        path = stage / name
        if path.stat().st_size > limit:
            raise ValueError(f"배포 파일 크기 초과 · {name}")
        return path.read_bytes()

    component = restore_component(read, "", region, "forecast", ref, record, split=True)
    model = LiveModel(component, table, dynamic)
    result = model.predict(np.zeros((1, len(columns))), [0])
    if result.shape != (1, 6) or not np.isfinite(result).all():
        raise ValueError("분리 API 모델의 시험 예측값을 확인하세요.")


def build_package(
    source: Path,
    output_dir: Path,
    region: str,
    kind: str,
    version: str,
    *,
    split_features: Path | None = None,
    neighbors: Path | None = None,
    expected_manifest: str | None = None,
) -> Path:
    """output_dir 아래에 S3와 동일한 상대 경로를 만든다. 판본은 재사용하지 않는다."""
    if region not in REGIONS or kind not in PREFIXES:
        raise ValueError("지원하지 않는 지역 또는 모델 종류입니다.")
    if (split_features is not None and kind != "forecast") or (
        neighbors is not None and split_features is None
    ):
        raise ValueError(
            "분리 API 피처와 이웃 정보는 forecast 패키지에 함께 지정하세요."
        )
    validate_deployment_version(version)
    destination = output_dir / "models" / region / PREFIXES[kind] / version
    if not direct_path(output_dir, destination) or destination.exists():
        raise FileExistsError(f"비어 있는 새 판본 경로가 필요합니다. {destination}")

    if kind == "forecast":
        from ai_backend.training.model_catalog import artifacts_directory

        source = artifacts_directory(source)
    manifest = source / "manifest.json"
    if not direct_path(source, manifest):
        raise ValueError("입력 명세 경로를 확인하세요.")
    raw = manifest.read_bytes()
    record = json.loads(raw)
    digest = sha256(raw).hexdigest()
    if expected_manifest is not None and digest != expected_manifest:
        raise ValueError("선택한 원본 모델 명세가 변경되었습니다. 다시 조회하세요.")
    if not isinstance(record, dict):
        raise TypeError("모델 명세는 JSON 객체여야 합니다.")
    if record.get("local_only") is not False:
        raise ValueError("로컬 전용이거나 공유 가능 여부가 확인되지 않았습니다.")
    owner = record if kind == "forecast" else record["spec"]
    if owner.get("region") != region or record.get("region", region) != region:
        raise ValueError("선택한 지역과 모델 지역이 다릅니다.")
    marker = source / "COMPLETE"
    if marker.exists() and marker.read_text(encoding="ascii").strip() != digest:
        raise ValueError("입력 명세의 완료 체크섬이 다릅니다.")

    from ai_backend.features.publish_directory import publish_directory

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".build-") as temp:
        stage = Path(temp) / "candidate"
        stage.mkdir()
        build = _forecast if kind == "forecast" else _mileage
        package = {
            **build(source, stage, record),
            "region": region,
            "version": version,
            "local_only": False,
            "source_manifest_sha256": digest,
        }
        if split_features is not None:
            _add_live_inputs(stage, package, split_features, neighbors)
        data = json.dumps(
            package, ensure_ascii=False, allow_nan=False, sort_keys=True
        ).encode()
        (stage / "manifest.json").write_bytes(data)
        if split_features is not None:
            _check_live(stage, data)
        elif kind == "forecast":
            _check_forecast(stage)
        (stage / "COMPLETE").write_bytes(sha256(data).hexdigest().encode("ascii"))
        publish_directory(stage, destination)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--region", choices=REGIONS, required=True)
    parser.add_argument("--kind", choices=PREFIXES, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument(
        "--split-features", type=Path, help="분리 API용 원본 정적 피처 Parquet"
    )
    parser.add_argument(
        "--neighbors", type=Path, help="동적 이웃 피처가 참조할 연결표 JSON"
    )
    args = parser.parse_args()
    try:
        path = build_package(**vars(args))
    except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    print(path)
    print(f"manifest.json SHA-256  {(path / 'COMPLETE').read_text(encoding='ascii')}")


if __name__ == "__main__":
    main()
