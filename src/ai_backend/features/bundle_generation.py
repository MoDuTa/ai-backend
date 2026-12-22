"""기록 정답은 고정하고 준비된 추정 정답만 추가한다."""

import json
import shutil
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from ai_backend.duckdb_config import monthly_config
from ai_backend.features import local_data, unified
from ai_backend.features.data_versions import checksum, file_versions
from ai_backend.features.monthly_inputs import validate_status_sources
from ai_backend.features.monthly_quality import target_quality
from ai_backend.features.regions import DAEJEON
from ai_backend.features.sharing_policy import srtm_local_only
from ai_backend.features.target_bundle import (
    ESTIMATED,
    RECORDED,
    check_bundle,
    policies,
    rule,
)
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
            if base := inputs.files.get("estimate_base"):
                paths = paths[: -len(base)]
                if checksum(base[0]) != json.loads(base[1].read_bytes())["sha256"]:
                    raise ValueError("대전 보충 정답의 기록 판본이 다릅니다.")
                inputs = replace(inputs, files={**inputs.files, "rentals": base})
            write_augmented(db, inputs, paths, "B", temp, horizon=horizon)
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


def append_files(folder, staged):
    """체크섬이 일치하는 기록본에만 추가한다. 게시 도중에는 품질 해시 검사가 읽기를 차단한다."""
    store = FileStore(folder.parent)
    manifest = store.checked(folder / "manifest.json")
    old_bytes = manifest.read_bytes()
    old = json.loads(old_bytes)
    new = json.loads((staged / "manifest.json").read_bytes())
    quality = store.checked(folder / "quality.json")
    original = quality.read_bytes()
    for name in ("features.parquet", RECORDED, ESTIMATED):
        store.checked(folder / name)
    check_bundle(old, unified.read_coverage(folder, old), folder)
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
    with TemporaryDirectory(dir=folder.parent, prefix=".append-") as tmp:
        stage = Path(tmp)
        for name in (ESTIMATED, "quality.json", "manifest.json"):
            shutil.copyfile(staged / name, stage / name)
        if (
            checksum(stage / ESTIMATED) != new["target_files"][ESTIMATED]["sha256"]
            or checksum(stage / "quality.json") != new["quality_sha256"]
            or json.loads((stage / "manifest.json").read_bytes()) != new
            or manifest.read_bytes() != old_bytes
            or quality.read_bytes() != original
        ):
            raise ValueError("추정 정답 게시 중 파일이 변경됐습니다.")
        target = folder / ESTIMATED
        with (stage / ESTIMATED).open("rb") as src:
            out = target.open("xb")
            try:
                with out:
                    shutil.copyfileobj(src, out)
            except Exception:
                target.unlink()
                raise
        installed_quality = False
        try:
            if checksum(target) != new["target_files"][ESTIMATED]["sha256"]:
                raise ValueError("추정 정답 복사 오류")
            if manifest.read_bytes() != old_bytes or quality.read_bytes() != original:
                raise ValueError("추정 정답을 추가하는 동안 월별 기록이 변경됐습니다.")
            (stage / "quality.json").replace(quality)
            installed_quality = True
            (stage / "manifest.json").replace(manifest)
        except Exception:
            if manifest.read_bytes() == old_bytes:
                if installed_quality and checksum(quality) == new["quality_sha256"]:
                    (stage / "previous").write_bytes(original)
                    (stage / "previous").replace(quality)
                target.unlink()
            raise


def add_estimates(
    folder, inputs, paths, sources, horizon, base_sources, catalog, check_inputs
):
    info = json.loads((folder / "manifest.json").read_bytes())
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
        append_files(folder, stage)
    return info["feature_rows"], info["target_rows"]
