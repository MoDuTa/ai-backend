"""공통 학습셋 v2의 정답 파일과 실행 정책. 경로는 명세에서 임의로 받지 않는다."""

import json
from pathlib import Path

from ai_backend.features.data_versions import checksum, dataset_id_from_hashes
from ai_backend.features.regions import DAEJEON
from ai_backend.training import daejeon_policy
from ai_backend.training.build_targets import (
    CONFIRMED_TARGET_BASIS,
    ESTIMATED_TARGET_BASIS,
    RECORDED_TARGET_BASIS,
)

PREFIX = "features-unified2-"
RECORDED = "targets_recorded.parquet"
ESTIMATED = "targets_estimated.parquet"
LEGACY = "targets.parquet"


def manifest_schema(info):
    """구버전의 빈 명세와 형식이 손상된 공통 스키마를 구분한다."""
    if isinstance(info, dict):
        schema = info.get("unified_schema")
        if schema is None or isinstance(schema, dict):
            return schema
    raise ValueError("학습셋 명세 또는 공통 스키마 형식을 확인하세요.")


def is_bundle(info):
    schema = manifest_schema(info)
    return schema is not None and schema.get("version") == 2


def policies(region):
    return ("A", "B", "C") if region == DAEJEON else ("T01", "T02")


def policy_for(info):
    """모델·Study의 정답 기준을 복원한다. 단일 파일 판본의 설정은 바꾸지 않는다."""
    if not (info.get("profile") or "").startswith(PREFIX):
        return None
    basis = info.get("target_basis")
    if info.get("region") == DAEJEON:
        expected = daejeon_policy.metadata(basis)
        if isinstance(info.get("estimated_weight"), bool) or any(
            info.get(k) != v for k, v in expected.items()
        ):
            raise ValueError("저장된 대전 정책과 가중치가 다릅니다.")
        return expected["target_policy"]
    if basis not in (
        RECORDED_TARGET_BASIS,
        CONFIRMED_TARGET_BASIS,
        ESTIMATED_TARGET_BASIS,
    ):
        raise ValueError("저장된 서울 정답 기준을 확인하세요.")
    key, version = ("T02", "v2") if basis == ESTIMATED_TARGET_BASIS else ("T01", "v1")
    if (
        info.get("selected_policy") != key
        or info.get("target_policy_version") != version
    ):
        raise ValueError("저장된 서울 정답 정책과 판본이 다릅니다.")
    return key


def rule(info, policy):
    region = info["region"]
    if policy not in policies(region):
        raise ValueError(f"{info['month']} 지역과 정답 정책이 다릅니다 · {policy}")
    if region == DAEJEON:
        basis = daejeon_policy.BASES[policy]
        return {"target_basis": basis, **daejeon_policy.metadata(basis)}
    basis = info["target_basis"]
    if basis not in (RECORDED_TARGET_BASIS, CONFIRMED_TARGET_BASIS):
        raise ValueError("서울 기록 정답의 기준을 확인하세요.")
    return {
        "target_basis": ESTIMATED_TARGET_BASIS if policy == "T02" else basis,
        "target_policy_version": "v2" if policy == "T02" else "v1",
    }


def _target_entry(info, filename):
    files = info.get("target_files")
    entry = files.get(filename) if isinstance(files, dict) else None
    if not isinstance(entry, dict) or type(entry.get("ready")) is not bool:
        raise ValueError(f"공통 학습셋 정답 준비 기록을 확인하세요. {filename}")
    if entry["ready"]:
        if (
            not isinstance(entry.get("rules"), dict)
            or not isinstance(entry.get("sha256"), str)
            or type(entry.get("target_rows")) is not int
            or entry["target_rows"] <= 0
        ):
            raise ValueError(f"공통 학습셋 정답 판본을 확인하세요. {filename}")
    elif filename == RECORDED or not entry.get("reason"):
        raise ValueError(f"공통 학습셋 정답 누락 사유를 확인하세요. {filename}")
    return entry


def choose(info, policy=None):
    """공통 원본을 변경하지 않고 선택 정답의 명세를 만든다."""
    if not is_bundle(info):
        if policy is not None:
            raise ValueError(
                "단일 정답 학습셋은 생성 당시의 정답 기준만 사용할 수 있습니다."
            )
        return info
    default = policies(info["region"])[0]
    key = default if policy is None else policy
    expected = rule(info, key)
    estimated = key != default
    filename = ESTIMATED if estimated else RECORDED
    item = _target_entry(info, filename)
    if not item["ready"]:
        raise ValueError(f"{info['month']} {key} 준비 불가 · {item['reason']}")
    saved = item["rules"].get(key)
    if (
        saved != expected
        or isinstance(saved.get("estimated_weight"), bool)
        or (
            estimated
            and info["region"] == DAEJEON
            and (
                not isinstance(info.get("station_identity"), dict)
                or info["station_identity"].get("version") != "station_rekey_v1"
            )
        )
    ):
        raise ValueError(f"{info['month']} {key} 정답 판본 또는 내부 ID가 다릅니다.")
    digest = dataset_id_from_hashes(info["feature_id"], item["sha256"])
    if not estimated and digest != info["dataset_id"]:
        raise ValueError(f"{info['month']} 기록 정답 체크섬이 다릅니다.")
    return {
        **info,
        **expected,
        "dataset_id": digest,
        "target_file": filename,
        "selected_policy": key,
        "target_sha256": item["sha256"],
        "target_rows": item["target_rows"],
        "include_estimated_zeros": estimated,
    }


def select_sources(sources, months, policy):
    if policy is None:
        return sources
    result = sources.copy()
    errors = []
    for month in months:
        feature = sources[month][0]
        try:
            info = choose(
                json.loads(feature.with_name("manifest.json").read_bytes()), policy
            )
            path = feature.with_name(info["target_file"])
            path.stat()
            result[month] = (feature, path)
        except (ValueError, KeyError, OSError) as exc:
            errors.append(f"{month} · {exc}")
    if errors:
        raise ValueError(" / ".join(errors))
    return result


def names(info):
    if not is_bundle(info):
        return (LEGACY,)
    result = []
    for filename in (RECORDED, ESTIMATED):
        entry = _target_entry(info, filename)
        if not entry["ready"]:
            continue
        sources = entry.get("sources")
        if not isinstance(sources, list) or any(
            not isinstance(source, dict)
            or not isinstance(source.get("path"), str)
            or not source["path"]
            or not isinstance(source.get("sha256"), str)
            for source in sources
        ):
            raise ValueError(f"공통 학습셋 정답 출처를 확인하세요. {filename}")
        result.append(filename)
    return tuple(result)


def check_bundle(info, quality, folder: Path | None = None):
    if not is_bundle(info):
        return
    if (
        folder is not None
        and checksum(folder / "features.parquet") != info["feature_id"]
    ):
        raise ValueError("공통 피처 체크섬이 다릅니다.")
    if folder is not None:
        import pyarrow.parquet as pq

        for filename in ("features.parquet", *names(info)):
            expected_rows = (
                info["feature_rows"]
                if filename == "features.parquet"
                else info["target_files"][filename]["target_rows"]
            )
            if pq.read_metadata(folder / filename).num_rows != expected_rows:
                raise ValueError(f"{info['month']} {filename} 기록된 행 수가 다릅니다.")
    if quality["feature_id"] != info["feature_id"]:
        raise ValueError("품질표의 피처 판본이 다릅니다.")
    allowed = policies(info["region"])
    expected = list(allowed if ESTIMATED in names(info) else allowed[:1])
    if (
        info["available_policies"] != expected
        or quality["available_policies"] != expected
        or not isinstance(quality.get("target_files"), dict)
        or set(info["target_files"]) != {RECORDED, ESTIMATED}
        or set(quality["target_files"]) != {RECORDED, ESTIMATED}
        or info["target_basis"] != rule(info, allowed[0])["target_basis"]
        or info.get("include_estimated_zeros") is not False
    ):
        raise ValueError("공통 학습셋의 정답 정책 또는 준비 상태를 확인하세요.")
    for filename, keys in ((RECORDED, allowed[:1]), (ESTIMATED, allowed[1:])):
        item = info["target_files"][filename]
        stats = quality["target_files"][filename]
        if (
            not item["ready"]
            and filename == ESTIMATED
            and item == stats
            and item["reason"]
        ):
            continue
        if (
            not item["ready"]
            or not isinstance(stats, dict)
            or stats["ready"] is not True
            or stats["sha256"] != item["sha256"]
            or item["target_rows"] != stats["target_rows"]
            or set(item["rules"]) != set(keys)
            or (folder is not None and checksum(folder / filename) != item["sha256"])
        ):
            raise ValueError(
                f"{info['month']} {filename} 정답 체크섬 또는 품질이 다릅니다."
            )
        counts = stats["target_coverage"]
        if (
            set(counts) != set(info["target_columns"])
            or not 0
            < stats["matched_target_rows"]
            <= min(info["feature_rows"], item["target_rows"])
            or any(
                type(row["count"]) is not int
                or not 0 <= row["count"] <= stats["matched_target_rows"]
                for row in counts.values()
            )
            or not any(row["count"] for row in counts.values())
        ):
            raise ValueError(f"{info['month']} 정답 품질과 유효 표본 수를 확인하세요.")
        for key in keys:
            choose(info, key)


def recorded_quality(report):
    """추정 정답을 보완할 때도 유지해야 하는 피처 및 기록 정답 집계."""
    return (
        {k: v for k, v in report.items() if k not in ("available_policies", "target_files")},
        report["target_files"][RECORDED],
    )


def same_recorded_version(old, new):
    """추정 정답의 유무나 판본과 무관하게 공통 피처·기록 정답의 판본을 대조한다."""
    return (
        is_bundle(old)
        and is_bundle(new)
        and all(
            old.get(key) == new.get(key)
            for key in (
                "month",
                "region",
                "schema_id",
                "revision",
                "feature_id",
                "dataset_id",
                "source_versions",
                "feature_rows",
                "target_rows",
                "target_columns",
                "missing_optional_groups",
                "regional_catalog_sha256",
                "target_basis",
                "station_identity",
            )
        )
        and _target_entry(old, RECORDED) == _target_entry(new, RECORDED)
    )


def is_estimate_append(old, new):
    """조회 중 명세 갱신은 기록본에 추정 정답만 새로 추가된 경우로 한정한다."""
    return (
        same_recorded_version(old, new)
        and ESTIMATED not in names(old)
        and ESTIMATED in names(new)
        and not (old.get("local_only") and not new.get("local_only"))
    )


def period_summary(folder, training, validation, policy):
    """작은 품질표만 합산한다. 실제 학습에서는 구간 종료·추정 근거 경계를 추가 검사한다."""
    from ai_backend.features.unified import read_coverage_snapshot

    labels, missing = [], []
    for label, months in (("학습", training), ("검증", validation)):
        counts, estimates = {}, 0
        for month in months:
            path = folder / month
            info = json.loads((path / "manifest.json").read_bytes())
            info, quality = read_coverage_snapshot(path, info)
            extra = info["target_files"][ESTIMATED]
            if not extra["ready"]:
                missing.append(f"{month} · {extra['reason']}")
            elif not (path / ESTIMATED).is_file():
                missing.append(f"{month} · 추정 정답 파일 누락")
            if policy not in policies(info["region"]):
                raise ValueError(f"{month} 정답 정책이 지역과 다릅니다.")
            if not extra["ready"] and policy in ("B", "C", "T02"):
                continue
            selected = choose(info, policy)
            stats = quality["target_files"][selected["target_file"]]
            estimates += sum(stats.get("estimated_target_windows", {}).values())
            for key, row in stats["target_coverage"].items():
                counts[key] = counts.get(key, 0) + row["count"]
        if counts:
            labels.append(
                f"{label} 타깃별 유효 {min(counts.values()):,}~{max(counts.values()):,}건 · 추정 구간 {estimates:,}건"
            )
    return f"{policy} · 기간 경계 제외 전 · " + " / ".join(labels), " / ".join(missing)
