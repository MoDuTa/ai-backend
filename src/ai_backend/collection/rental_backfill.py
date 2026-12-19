"""전날 서울 보정본은 원본을 보존하고 서로 다른 경로로 두 번까지 보완한다."""

import gzip
import json
import zlib
from datetime import datetime

from ai_backend.collection.sources import KST

COUNTS = ("invalid_rows", "duplicate_rows", "return_conflicts", "total_changes")
REASONS = {
    "bike_id",
    "rent_station",
    "rent_time",
    "return_time",
    "return_station",
    "return_pair",
    "use_minutes",
    "use_distance",
}

RETRIES = 2


def variants(key):
    yield key
    if "/backfill/" in key:
        for attempt in range(1, RETRIES + 1):
            yield key.replace("/backfill/", f"/backfill-{attempt}/")


def marker(key, state):
    return f"metadata/rental_history/{key.removeprefix('seoul/rental_history/').removesuffix('.json.gz')}.{state}.json"


def lookup_keys(key):
    for candidate in variants(key):
        yield candidate
        yield marker(candidate, "reported")
        if "/backfill" in candidate:
            yield marker(candidate, "partial")
        if "/backfill-" in candidate:
            yield marker(candidate, "failed")


def unreported(planned, existing):
    # Drive가 반환한 문자열을 그대로 다운로드 경로로 사용하지 않는다.
    for key, _ in planned:
        for candidate in variants(key):
            if candidate in existing and not any(
                marker(candidate, state) in existing
                for state in ("reported", "partial")
            ):
                yield candidate


def read_quality(path):
    """원본에서 허용한 건수만 복구한다. 구버전에서 빠진 품질은 0건으로 추정하지 않는다."""
    with gzip.open(path, "rt", encoding="utf8") as stream:
        data = json.load(stream)
    obj = data["pages"][0]["response"]
    hour = datetime.strptime(path.name, "%Y%m%d_%H.json.gz").replace(tzinfo=KST)
    if (
        data["schema_version"] != 1
        or datetime.fromisoformat(obj["rental_hour"]) != hour
    ):
        raise ValueError
    if "quality" not in obj:
        return None
    q = obj["quality"]
    counts = {name: q[name] for name in ("raw_rows", *COUNTS)}
    reasons = q["rejected_by_reason"]
    if not isinstance(reasons, dict) or not reasons.keys() <= REASONS:
        raise ValueError
    if any(
        type(n) is not int or n < 0
        for n in (*counts.values(), *reasons.values(), obj["total"])
    ):
        raise ValueError
    if (
        sum(reasons.values()) != counts["invalid_rows"]
        or counts["return_conflicts"] > counts["duplicate_rows"]
        or counts["raw_rows"]
        != obj["total"] + counts["invalid_rows"] + counts["duplicate_rows"]
    ):
        raise ValueError
    return {**counts, "rejected_by_reason": reasons}


def receipt_root(output, receipts):
    """원본 업로드 범위 밖에 출력 폴더별로 보완 상태를 보관한다."""
    raw = output.resolve()
    if receipts is None:
        receipts = raw.parent / f"{raw.name}.receipts"
    root = receipts.resolve()
    if root.is_relative_to(raw):
        raise ValueError("--receipts는 --output 폴더 밖에 지정하세요.")
    return root


def restore(planned, existing, output, receipts, prior):
    """새 수집과 별개로 게시 확인이 없는 기존 파일의 경고를 이번 보고서에 싣는다."""
    known = set(existing)
    for key, _ in planned:
        for name in lookup_keys(key):
            root = receipts if name.startswith("metadata/") else output
            if (root / name).is_file():
                known.add(name)
    restored, unavailable, legacy = {}, [], []
    for key in unreported(planned, known):
        path = output / key
        if not path.is_file():
            if prior is None:
                continue  # 경로 목록만 받은 호출자는 원격 원본을 열 수 없다.
            path = prior / key
        try:
            quality = read_quality(path)
        except (
            OSError,
            zlib.error,
            EOFError,
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            AttributeError,
        ):
            unavailable.append(key)
            continue
        if quality is None:
            unavailable.append(key)
            legacy.append(key)
            continue
        restored[key] = quality
        if "/backfill" in key and needs_retry(quality):
            known.add(marker(key, "partial"))
    return known, restored, unavailable, legacy


def needs_retry(quality):
    # 같은 반납을 가진 중복은 한 번만 저장하면 되므로 그 자체로 재조회하지 않는다.
    return any(
        quality.get(field, 0)
        for field in ("invalid_rows", "return_conflicts", "total_changes")
    )


def receipt_states(summary):
    """실행 보고서에 근거가 있는 상태만 생성한다. 부분 실패한 실행도 파일별로 판단한다."""
    qualities = summary["rental_quality"]
    failed = {item["key"] for item in summary.get("failed", [])}
    for key, quality in qualities.items():
        if (
            key in failed
            or not isinstance(quality, dict)
            or any(
                type(quality.get(field)) is not int or quality[field] < 0
                for field in COUNTS
            )
        ):
            continue
        if "/backfill" in key and needs_retry(quality):
            yield key, "partial"
        elif "/backfill" in key or any(quality[field] for field in COUNTS):
            # 정상 최근 파일은 같은 회차를 다시 실행할 때만 조회되므로 별도 파일을 만들지 않는다.
            yield key, "reported"
    # 품질 필드가 없는 구버전만 보고 완료로 인정하고 읽기 실패는 다시 복구한다.
    for key in summary.get("quality_legacy", []):
        if key in summary.get("quality_unavailable", []) and key not in failed:
            yield key, "reported"
    for key in failed:
        if "/backfill-" in key:
            yield key, "failed"


def confirmed_receipts(root, summary):
    """보고서와 실제 생성된 상태 파일을 대조해 Drive 업로드 대상을 제한한다."""
    if (
        not isinstance(summary, dict)
        or summary.get("kind") != "rental_history"
        or not isinstance(summary.get("rental_quality"), dict)
    ):
        return []
    allowed = {marker(key, state) for key, state in receipt_states(summary)}
    staged = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*.json")
        if path.is_file()
    }
    return sorted(staged & allowed)


def write_marker(root, key, state):
    path = root / marker(key, state)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"state": state}), encoding="utf8")


def retry_plan(planned, existing):
    """실패한 보완 요청도 한 회로 센다. 시간 부족으로 미시도한 요청은 남겨 둔다."""

    for key, read in planned:
        if "/backfill/" not in key or key not in existing:
            yield key, read
            continue
        latest = key
        for candidate in variants(key):
            if candidate in existing:
                latest = candidate
                if marker(candidate, "partial") not in existing:
                    break
            elif marker(candidate, "failed") not in existing:
                latest = candidate
                break
        yield latest, read
