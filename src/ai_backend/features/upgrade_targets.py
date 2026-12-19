"""기존 월별 학습셋의 피처를 그대로 복사하고 더 긴 구간의 정답을 별도 생성한다."""

import argparse
import json
import shutil
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pyarrow.parquet as pq

from ai_backend.core import settings as storage_settings
from ai_backend.duckdb_config import monthly_config
from ai_backend.features import daejeon_monthly
from ai_backend.features.data_versions import (
    checksum,
    code_version,
    dataset_id_from_hashes,
    file_versions,
)
from ai_backend.features.dataset_catalog import MONTH_PATTERN
from ai_backend.features.monthly_inputs import (
    MonthInputs,
    find_seoul_targets,
    validate_status_sources,
)
from ai_backend.features.monthly_quality import (
    check_keys,
    inspect_quality,
    read_quality,
)
from ai_backend.features.regions import DAEJEON, SEOUL, regional_output
from ai_backend.features.sharing_policy import (
    NOTICE,
    dataset_local_only,
    srtm_local_only,
)
from ai_backend.local_job import local_job
from ai_backend.preprocessing.daejeon_targets import split
from ai_backend.preprocessing.publication import commit_directory
from ai_backend.scratch import scratch_root
from ai_backend.storage.inputs import comparable_sources, seoul_source_metadata
from ai_backend.training.build_targets import (
    CONFIRMED_TARGET_BASIS,
    ESTIMATED_TARGET_BASIS,
    RECORDED_TARGET_BASIS,
    write_targets,
)
from ai_backend.training.prediction_horizons import (
    DEFAULT_HORIZON,
    SUPPORTED_HORIZONS,
    PredictionHorizon,
)

UPGRADE_HORIZON = PredictionHorizon(120)


def _read_source(folder: Path, horizon: PredictionHorizon) -> dict:
    data = json.loads((folder / "manifest.json").read_bytes())
    if (
        not isinstance(data, dict)
        or not MONTH_PATTERN.fullmatch(folder.name)
        or data.get("month") != folder.name
        or data.get("region", SEOUL) not in (SEOUL, DAEJEON)
    ):
        raise ValueError("원본 학습셋의 지역·월과 manifest를 확인하세요.")
    # 구간 정보가 없는 구버전도 정답 열과 파일 체크섬을 대조한 뒤 허용한다.
    old = PredictionHorizon(data.get("max_minutes", DEFAULT_HORIZON.max_minutes))
    actual = tuple(
        key
        for key in pq.read_schema(folder / "targets.parquet").names
        if key.startswith("target_")
    )
    if (
        old != DEFAULT_HORIZON
        or horizon.max_minutes <= old.max_minutes
        or actual != old.target_columns
        or data.get("target_columns", list(actual)) != list(actual)
    ):
        raise ValueError(
            "기존 60분 학습셋에서 더 긴 예측 구간으로만 확장할 수 있습니다."
        )
    basis = data.get("target_basis")
    if basis not in (
        RECORDED_TARGET_BASIS,
        CONFIRMED_TARGET_BASIS,
        ESTIMATED_TARGET_BASIS,
    ) or (
        data.get("include_estimated_zeros", False) != (basis == ESTIMATED_TARGET_BASIS)
    ):
        raise ValueError("원본 학습셋의 정답 기준을 확인하세요.")
    versions = data.get("source_versions", [])
    if (
        not isinstance(versions, list)
        or any(
            not isinstance(item, dict)
            or not isinstance(item.get("path"), str)
            or not isinstance(item.get("sha256"), str)
            for item in versions
        )
        or len({item["path"] for item in versions}) != len(versions)
    ):
        raise ValueError("원본 학습셋의 입력 버전 기록이 올바르지 않습니다.")
    return data


def _inputs(db, drive, original, horizon):
    month = original["month"]
    start = date.fromisoformat(f"{month}-01")
    end = (start + timedelta(days=32)).replace(day=1)
    basis = original["target_basis"]
    if original.get("region") == DAEJEON:
        if basis != RECORDED_TARGET_BASIS:
            raise ValueError("대전은 기록 기반 정답만 지원합니다.")
        files = daejeon_monthly.target_files(drive, month, horizon)
        # 월별 학습셋은 정답 파일을 복사하고 당시 manifest의 해시를 기록한다.
        # 원본 거래 파일을 다시 읽지 않고 두 판본의 집계 입력을 비교한다.
        prior = daejeon_monthly.source_path(drive, "targets", month).with_name(
            "manifest.json"
        )
        prior_key = prior.relative_to(drive).as_posix()
        pinned = any(
            entry["path"] == prior_key for entry in original.get("source_versions", ())
        )
        return MonthInputs(
            start,
            end,
            {"rentals": files},
            dependencies={"rentals": (prior,)} if pinned else {},
        )

    inputs = find_seoul_targets(
        db,
        drive,
        start,
        end,
        horizon=horizon,
        check_status=basis == ESTIMATED_TARGET_BASIS,
        allow_evidence=basis != RECORDED_TARGET_BASIS,
    )
    if "rentals" not in inputs.files:
        raise ValueError(f"{month} 10분 집계를 확인하세요.")
    if basis == CONFIRMED_TARGET_BASIS and "target_evidence" not in inputs.files:
        raise ValueError("원본 정답에 사용한 운영·수집 근거가 없습니다.")
    return inputs


def _write_targets(db, inputs, original, horizon, target, hashes):
    if original.get("region") == DAEJEON:
        table, metadata = inputs.files["rentals"]
        info = daejeon_monthly.manifest(metadata)
        month = original["month"]
        if (
            info.get("month") != month
            or info.get("split") != split(month)
            or info.get("target_basis") != original["target_basis"]
            or info.get("gap_policy") != "within_split"
            or info.get("max_minutes") != horizon.max_minutes
        ):
            raise ValueError("대전 정답의 월·기간 분할·집계 기준을 확인하세요.")
        if prior := inputs.dependencies.get("rentals"):
            earlier = daejeon_monthly.manifest(prior[0])
            if earlier.get("month") != month or daejeon_monthly.mapping(
                earlier, "sources"
            ) != daejeon_monthly.mapping(info, "sources"):
                raise ValueError("대전 60분과 확장 정답의 10분 실적 판본이 다릅니다.")
        shutil.copyfile(table, target)
        if checksum(target) != info.get("sha256"):
            raise ValueError("대전 정답 체크섬이 일치하지 않습니다.")
        return
    status = inputs.files.get("rental_status", ())
    validate_status_sources(status, hashes)
    write_targets(
        db,
        inputs.files["rentals"],
        inputs.start,
        inputs.end,
        target,
        evidence=inputs.files.get("target_evidence", ()),
        status_files=status,
        horizon=horizon,
    )


def _check_overlap(db, previous, current, inputs):
    """추가 구간만 유효해 새로 나타난 행은 허용하고, 기존 정답의 누락·변경은 막는다."""
    check_keys(db, previous, inputs.start, inputs.end)
    columns = list(DEFAULT_HORIZON.target_columns)
    if inputs.files.get("rental_status"):
        # 같은 0건이어도 추정 시점이 다르면 분할 경계에서 유효 표본이 달라진다.
        markers = [f"last_estimate_{lo}_{hi}" for lo, hi in DEFAULT_HORIZON.intervals]
        if not set(markers).issubset(pq.read_schema(previous).names):
            raise ValueError("추정 0건의 마지막 추정 시각이 없습니다. 원본 학습셋을 다시 생성하세요.")
        columns.extend(markers)
    differs = " OR ".join(
        f"old.{col} IS DISTINCT FROM new.{col}"
        for col in columns
    )
    if db.execute(
        f"""SELECT 1 FROM read_parquet(?) old FULL JOIN read_parquet(?) new
            USING (station_no, prediction_at_kst) WHERE {differs} LIMIT 1""",
        [str(previous), str(current)],
    ).fetchone():
        raise ValueError(
            "기존 60분 정답이 달라졌습니다. 원본 집계 판본과 정답 기준을 확인하세요."
        )


@local_job()
def upgrade_targets(
    drive: Path,
    source: Path,
    output_dir: Path,
    *,
    horizon: PredictionHorizon = UPGRADE_HORIZON,
) -> Path:
    """원본과 동일한 피처·정답 기준으로 새 월 폴더를 완성한 뒤 한 번에 게시한다."""
    previous = source / "targets.parquet"
    source_files = (source / "features.parquet", previous, source / "manifest.json")
    if (source / "quality.json").is_file():
        source_files += (source / "quality.json",)
    initial = file_versions(source_files)
    original = _read_source(source, horizon)
    region = original.get("region", SEOUL)
    parent = regional_output(horizon.dataset_root(output_dir), region)
    if source.parent.name.startswith("features-"):
        parent /= source.parent.name
    destination = parent / source.name
    if destination.exists():
        raise FileExistsError(f"확장 학습셋이 이미 있습니다. {destination}")
    if not destination.resolve().is_relative_to(
        output_dir.resolve()
    ) or destination.resolve().is_relative_to(source.resolve()):
        raise ValueError("원본과 분리된 출력 경로를 지정하세요.")

    with (
        TemporaryDirectory(dir=scratch_root(), prefix="moduta-upgrade-") as tmp,
        duckdb.connect(config=monthly_config(tmp)) as db,
    ):
        inputs = _inputs(db, drive, original, horizon)
        used = inputs.dataset_source_paths(
            (), include_estimated_zeros=original.get("include_estimated_zeros", False)
        )
        versions = file_versions(used)
        local_only = dataset_local_only(source, original) or srtm_local_only(used)
        if local_only and destination.resolve().is_relative_to(drive.resolve()):
            raise ValueError(NOTICE)
        hashes = {p.relative_to(drive).as_posix(): checksum(p) for p in used}
        sources = {
            entry["path"]: entry["sha256"]
            for entry in original.get("source_versions", [])
        }
        original_hashes = comparable_sources(sources)
        if any(
            path in original_hashes and original_hashes[path] != digest
            for path, digest in comparable_sources(hashes).items()
        ):
            raise ValueError("원본 학습셋과 정답 입력 버전이 다릅니다.")
        sources.update(hashes)
        parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=parent, prefix=".upgrade-") as work:
            ready = Path(work)
            features, targets = ready / "features.parquet", ready / "targets.parquet"
            # 하드 링크를 쓰면 한쪽 파일의 수정이 원본에 반영될 수 있다.
            shutil.copyfile(source_files[0], features)
            feature_hash = checksum(features)
            old_id = dataset_id_from_hashes(feature_hash, checksum(previous))
            if old_id != original.get("dataset_id"):
                raise ValueError("원본 학습셋 체크섬이 일치하지 않습니다.")
            _write_targets(db, inputs, original, horizon, targets, hashes)
            _check_overlap(db, previous, targets, inputs)
            quality = inspect_quality(
                db, features, targets, inputs.start, inputs.end, horizon=horizon
            )
            old_quality = read_quality(source / "quality.json")
            if (
                old_quality
                and old_quality["dataset_id"] == old_id
                and "neighbor_coverage" in old_quality
            ):
                quality["neighbor_coverage"] = old_quality["neighbor_coverage"]
            target_hash = checksum(targets)
            dataset_id = dataset_id_from_hashes(feature_hash, target_hash)
            quality["dataset_id"] = dataset_id
            metadata = {
                **original,
                "dataset_id": dataset_id,
                "code": code_version(),
                "max_minutes": horizon.max_minutes,
                "target_columns": horizon.target_columns,
                "quality_file": "quality.json",
                "feature_rows": quality["feature_rows"],
                "target_rows": quality["target_rows"],
                "local_only": local_only,
                "source_files": list(
                    dict.fromkeys([*original.get("source_files", []), *sources])
                ),
                "source_versions": [
                    {"path": p, "sha256": sha} for p, sha in sources.items()
                ],
                "target_upgrade": {
                    "parent_dataset_id": old_id,
                    "parent_code": original.get("code"),
                    "parent_max_minutes": DEFAULT_HORIZON.max_minutes,
                    "features_sha256": feature_hash,
                    "targets_sha256": target_hash,
                    "target_sources": list(hashes),
                },
            }
            if region == SEOUL:
                metadata.update(seoul_source_metadata(sources, parent=original, reread=hashes))
            if region == DAEJEON:
                metadata["target_horizon_minutes"] = horizon.max_minutes
                metadata["target_windows"] = [f"{lo}_{hi}" for lo, hi in horizon.intervals]
            for name, data in (("manifest", metadata), ("quality", quality)):
                (ready / f"{name}.json").write_text(
                    json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8",
                )
            if (
                file_versions(source_files) != initial
                or file_versions(used) != versions
            ):
                raise ValueError("정답 확장 중 원본 또는 입력 파일이 변경됐습니다.")
            commit_directory(ready, destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, required=True)
    parser.add_argument(
        "--source-dir",
        type=Path,
        nargs="+",
        required=True,
        help="기존 60분 학습셋의 월 폴더 한 개 이상",
    )
    parser.add_argument("--output-dir", type=Path, default=storage_settings.TRAINING_SETS)
    parser.add_argument(
        "--max-minutes",
        type=int,
        choices=[m for m in SUPPORTED_HORIZONS if m > DEFAULT_HORIZON.max_minutes],
        default=UPGRADE_HORIZON.max_minutes,
    )
    args = parser.parse_args()
    for source in args.source_dir:
        try:
            result = upgrade_targets(
                args.drive_root,
                source,
                args.output_dir,
                horizon=PredictionHorizon(args.max_minutes),
            )
        except (OSError, ValueError, duckdb.Error) as exc:
            parser.exit(1, f"{source} 정답 확장 실패 · {exc}\n")
        print(f"{args.max_minutes}분 정답 생성 완료 · {result}", flush=True)


if __name__ == "__main__":
    main()
