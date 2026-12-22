"""기록 정답은 고정하고 준비된 추정 정답만 추가한다."""

import json
import os
import shutil
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from ai_backend.duckdb_config import monthly_config
from ai_backend.features import local_data, unified
from ai_backend.features.data_versions import checksum, file_versions
from ai_backend.features.monthly_inputs import validate_status_sources
from ai_backend.features.monthly_quality import target_quality
from ai_backend.features.regions import DAEJEON
from ai_backend.features.sharing_policy import check_dataset, srtm_local_only
from ai_backend.features.target_bundle import (
    ESTIMATED,
    RECORDED,
    check_bundle,
    policies,
    rule,
)
from ai_backend.local_job import local_job
from ai_backend.preprocessing.output_lock import output_lock
from ai_backend.scratch import scratch_root
from ai_backend.storage.filesystem import FileStore
from ai_backend.training.build_targets import write_targets
from ai_backend.training.daejeon_targets import policy_inputs, write_augmented


def estimate_inputs(drive, inputs):
    if inputs.region == DAEJEON:
        if not inputs.can_estimate_targets:
            return (), inputs.custom_errors.get(
                "daejeon_estimates", "내부 ID v1과 V4용 60분 정답·10분 실적 필요"
            )
        return (
            *policy_inputs(drive, inputs, "B"),
            *inputs.files.get("estimate_base", ()),
        ), ""
    if "rental_status" not in inputs.files:
        return (), inputs.custom_errors.get("rental_status", "추정 0건 판정표 누락")
    return (*inputs.files["rental_status"], *inputs.dependencies["rental_status"]), ""


def source_records(drive, paths):
    return [
        {"path": local_data.source_name(p, drive), "sha256": checksum(p)}
        for p in dict.fromkeys(paths)
    ]


def record(info, quality, path, keys, stats, sources):
    sha = checksum(path)
    info["target_files"][path.name] = {
        "ready": True,
        "sha256": sha,
        "target_rows": stats["target_rows"],
        "rules": {key: rule(info, key) for key in keys},
        "sources": sources,
    }
    quality["target_files"][path.name] = {"ready": True, "sha256": sha, **stats}
    info["available_policies"].extend(keys)
    quality["available_policies"] = list(info["available_policies"])


def initialize(info, quality, features, recorded, reason):
    info["feature_id"] = quality["feature_id"] = checksum(features)
    info["available_policies"] = []
    for report in (info, quality):
        report["target_files"] = {ESTIMATED: {"ready": False, "reason": reason}}
    stats = {
        k: quality[k]
        for k in (
            "target_rows",
            "matched_target_rows",
            "target_coverage",
            "missing_target_days",
            "complete_120m_rows",
        )
        if k in quality
    }
    record(info, quality, recorded, policies(info["region"])[:1], stats, [])


def build_estimated(scratch, features, info, quality, inputs, paths, sources, horizon):
    target = scratch / ESTIMATED
    with duckdb.connect(config=monthly_config(scratch)) as db:
        if inputs.region == DAEJEON:
            temp = scratch / "v4-targets.parquet"
            # 보충 기준본도 공유 제한 검사 대상이다. V4 계산용 목록만 분리한다.
            policy_paths = paths
            if base := inputs.files.get("estimate_base"):
                policy_paths = paths[: -len(base)]
                if checksum(base[0]) != json.loads(base[1].read_bytes())["sha256"]:
                    raise ValueError("대전 보충 정답의 기록 판본이 다릅니다.")
                inputs = replace(inputs, files={**inputs.files, "rentals": base})
            write_augmented(db, inputs, policy_paths, "B", temp, horizon=horizon)
            if base:
                # 사전 생성 A와 V4에서 기록으로 분류된 구간은 키와 값이 모두 같아야 한다.
                conditions = []
                for column in horizon.target_columns:
                    window = column.split("_", 2)[2]
                    conditions.append(
                        f"a.{column} IS DISTINCT FROM CASE WHEN b.estimated_slots_{window}=0 THEN b.{column} END"
                    )
                mismatch = db.execute(
                    "SELECT 1 FROM read_parquet(?) a FULL JOIN read_parquet(?) b "
                    "USING(station_no, prediction_at_kst) WHERE "
                    + " OR ".join(conditions)
                    + " LIMIT 1",
                    [str(features.with_name(RECORDED)), str(temp)],
                ).fetchone()
                if mismatch:
                    raise ValueError(
                        "120분 사전 생성 정답과 V4의 기록 구간이 다릅니다."
                    )
            # 기존 V3 생성기의 가중치는 정책에 종속적이므로 공유 파일에는 저장하지 않는다.
            weights = ", ".join(f"weight_{lo}_{hi}" for lo, hi in horizon.intervals)
            db.sql(
                f"SELECT * EXCLUDE ({weights}) FROM read_parquet(?)", params=[str(temp)]
            ).write_parquet(str(target), compression="zstd")
        else:
            status = inputs.files["rental_status"]
            validate_status_sources(status, {s["path"]: s["sha256"] for s in sources})
            write_targets(
                db,
                inputs.files["rentals"],
                inputs.start,
                inputs.end,
                target,
                status_files=status,
                horizon=horizon,
            )
        stats = target_quality(
            db,
            features,
            target,
            inputs.start,
            inputs.end,
            horizon,
            info["feature_rows"],
            estimate_marker="estimated_slots"
            if inputs.region == DAEJEON
            else "last_estimate",
        )
    record(info, quality, target, policies(info["region"])[1:], stats, sources)
    if srtm_local_only(paths):
        info["local_only"] = True


@local_job()
def recover_local_quality(folder, info):
    """명세 교체 전 강제 종료된 로컬 월만 기록본으로 되돌린다."""
    if info["target_files"][ESTIMATED]["ready"]:
        return
    store = FileStore(folder.parent)
    manifest = store.checked(folder / "manifest.json")
    quality = store.checked(folder / "quality.json")
    if not quality.is_file():
        return
    current = checksum(quality)
    if current == info["quality_sha256"]:
        return
    original = manifest.read_bytes()
    backup = unified.quality_backup(folder, original, current, local=True)
    if not backup.is_file():
        return
    if (
        json.loads(original) != info
        or checksum(backup) != info["quality_sha256"]
        or manifest.read_bytes() != original
        or checksum(quality) != current
    ):
        raise ValueError("추정 정답 복구 중 월별 명세 또는 품질표가 변경됐습니다.")
    backup.replace(quality)


def append_files(folder, staged, *, local=False):
    """같은 판본·월의 Drive 보완은 명세 확인부터 정리까지 한 게시자만 진행한다."""
    if local:
        # 로컬은 생성과 복구 모두 local_job 안에서 실행한다.
        return _append_files(folder, staged, local=True)
    lock = FileStore(folder.parent).checked(folder.parent / f".append-{folder.name}.lock")
    with output_lock(lock):
        _append_files(folder, staged, local=False)


def _append_files(folder, staged, *, local):
    store = FileStore(folder.parent)
    manifest = store.checked(folder / "manifest.json")
    old_bytes = manifest.read_bytes()
    old = json.loads(old_bytes)
    new = json.loads((staged / "manifest.json").read_bytes())
    quality = store.checked(folder / "quality.json")
    original = quality.read_bytes()
    for name in ("features.parquet", RECORDED, ESTIMATED):
        store.checked(folder / name)
    unified.validate_manifest(old, folder.parent.name)
    if not local and old == new and old["target_files"][ESTIMATED]["ready"]:
        # 잠금을 얻기 전에 같은 완료본이 게시된 경우에도 모든 파일을 검증한다.
        check_bundle(old, unified.read_coverage(folder, old), folder)
        return
    if (
        old["target_files"][ESTIMATED]["ready"]
        or not new["target_files"][ESTIMATED]["ready"]
        or any(
            old.get(k) != new.get(k)
            for k in (
                "month",
                "region",
                "schema_id",
                "revision",
                "feature_id",
                "dataset_id",
                "source_versions",
                "regional_catalog_sha256",
                "target_basis",
                "station_identity",
            )
        )
        or old["target_files"][RECORDED] != new["target_files"][RECORDED]
        or (old.get("local_only") and not new.get("local_only"))
    ):
        raise ValueError("공통 피처 또는 기록 정답의 판본이 달라 추가할 수 없습니다.")
    target = folder / ESTIMATED
    expected = new["target_files"][ESTIMATED]["sha256"]
    # 강제 종료 후 품질표만 먼저 교체된 경우 같은 게시본을 검증하고 명세만 완료한다.
    actual_hash = sha256(original).hexdigest()
    resume_quality = actual_hash == new["quality_sha256"]
    if not resume_quality and actual_hash != old["quality_sha256"]:
        raise ValueError("보완 중인 품질표 판본이 다릅니다.")
    current = new if resume_quality else old
    check_bundle(current, unified.read_coverage(folder, current), folder)
    reuse_target = target.exists()
    if reuse_target and checksum(target) != expected:
        raise FileExistsError("다른 판본의 추정 정답이 이미 있습니다.")
    with TemporaryDirectory(dir=folder.parent, prefix=".append-") as tmp:
        stage = Path(tmp)
        if not reuse_target:
            shutil.copyfile(staged / ESTIMATED, stage / ESTIMATED)
        for name in ("quality.json", "manifest.json"):
            shutil.copyfile(staged / name, stage / name)
        if (
            (not reuse_target and checksum(stage / ESTIMATED) != expected)
            or checksum(stage / "quality.json") != new["quality_sha256"]
            or json.loads((stage / "manifest.json").read_bytes()) != new
            or manifest.read_bytes() != old_bytes
            or quality.read_bytes() != original
        ):
            raise ValueError("추정 정답 게시 중 파일이 변경됐습니다.")
        # 완성된 파일만 배타적으로 공개한다. 이전 시도의 사본은 해시가 같을 때만 재사용한다.
        backup = unified.quality_backup(folder, old_bytes, new["quality_sha256"], local=local)
        created = replacing_quality = False
        try:
            if not reuse_target:
                if os.name == "nt":
                    (stage / ESTIMATED).rename(target)
                else:
                    target.hardlink_to(stage / ESTIMATED)
                created = True
            if checksum(target) != expected:
                raise ValueError("추정 정답 복사 오류")
            if manifest.read_bytes() != old_bytes or quality.read_bytes() != original:
                raise ValueError("추정 정답을 추가하는 동안 월별 기록이 변경됐습니다.")
            if not resume_quality:
                (stage / "backup").write_bytes(original)
                (stage / "backup").replace(backup)
                replacing_quality = True
                (stage / "quality.json").replace(quality)
            (stage / "manifest.json").replace(manifest)
        except BaseException:
            # 동기화된 다른 PC는 같은 OS 잠금을 공유하지 않을 수 있다.
            # Drive는 다른 게시자가 사용하는 파일을 되돌리지 않고 같은 완료본으로 재개한다.
            if local and manifest.read_bytes() == old_bytes:
                if replacing_quality and checksum(quality) == new["quality_sha256"]:
                    (stage / "previous").write_bytes(original)
                    (stage / "previous").replace(quality)
                if (
                    created
                    and quality.read_bytes() == original
                    and checksum(target) == expected
                ):
                    target.unlink()
            raise
        finally:
            if manifest.read_bytes() != old_bytes or checksum(quality) == old["quality_sha256"]:
                backup.unlink(missing_ok=True)


def add_estimates(
    folder, inputs, paths, sources, horizon, base_sources, catalog, check_inputs, *, shared=False
):
    info = json.loads((folder / "manifest.json").read_bytes())
    if shared:
        check_dataset(folder, info)
    else:
        recover_local_quality(folder, info)
    quality = unified.read_coverage(folder, info)
    if (
        info["source_versions"] != base_sources
        or info.get("regional_catalog_sha256") != catalog
    ):
        raise ValueError("입력 판본이 변경됐습니다. 새 판본을 생성하세요.")
    if info["target_files"][ESTIMATED]["ready"] or not paths:
        raise FileExistsError(f"이미 생성된 월입니다. {folder}")
    versions = file_versions(paths)
    features = folder / "features.parquet"
    unified.validate_fields(features, info["unified_schema"])
    check_bundle(info, quality, folder)
    with TemporaryDirectory(dir=scratch_root()) as temp:
        stage = Path(temp)
        build_estimated(stage, features, info, quality, inputs, paths, sources, horizon)
        quality_file = stage / "quality.json"
        quality_file.write_text(
            json.dumps(quality, ensure_ascii=False, indent=2), encoding="utf8"
        )
        info["quality_sha256"] = checksum(quality_file)
        (stage / "manifest.json").write_text(
            json.dumps(info, ensure_ascii=False, indent=2), encoding="utf8"
        )
        check_inputs()
        if versions != file_versions(paths):
            raise ValueError("추정 정답 생성 중 입력이 변경됐습니다.")
        if shared:
            check_dataset(folder, info)
        append_files(folder, stage, local=not shared)
    return info["feature_rows"], info["target_rows"]
