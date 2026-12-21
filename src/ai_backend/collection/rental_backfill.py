"""전날 서울 보정본은 원본을 보존하고 서로 다른 경로로 두 번까지 보완한다."""

import gzip
import json
import zlib
from contextlib import nullcontext
from datetime import datetime
from hashlib import file_digest, sha256
from tempfile import NamedTemporaryFile, TemporaryDirectory

from ai_backend.collection.rows import rental_snapshot_rows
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


def read_quality(path, raw, *, verify_rows=False):
    """해시를 구한 파일과 같은 판본에서 허용한 건수만 복구한다."""
    raw.seek(0)
    with gzip.open(raw, "rt", encoding="utf8") as stream:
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
    # 이전 스냅샷은 전체 중복만 기록했으므로 페이지 간 중복으로 추정하지 않는다.
    if "cross_page_duplicates" in q:
        counts["cross_page_duplicates"] = q["cross_page_duplicates"]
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
        or counts.get("cross_page_duplicates", 0) > counts["duplicate_rows"]
        or counts["raw_rows"]
        != obj["total"] + counts["invalid_rows"] + counts["duplicate_rows"]
    ):
        raise ValueError
    if verify_rows:
        # 롤백 점검은 같은 판본을 끝까지 순회해 월별 변환의 최종 건수 검사도 수행한다.
        for _ in rental_snapshot_rows(data, hour, path):
            pass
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


class ReceiptWriteError(OSError):
    """원본 수집 전 상태 기록 경로를 준비하지 못했다."""


def check_receipt_writes(root, keys):
    """실제로 쓸 폴더를 검사하되, 실패한 실행에 빈 상태 폴더를 남기지 않는다."""
    folders = {(root / marker(key, "reported")).parent for key in keys}
    if not folders:
        return
    folders.add(root / ".local")
    checked = set()
    try:
        for folder in sorted(folders):
            # 아직 없는 경로는 가장 가까운 상위 폴더에서 생성 권한까지 확인한다.
            parent = folder
            while parent != parent.parent:
                try:
                    parent.stat()
                    break
                except FileNotFoundError:
                    parent = parent.parent
            probe = (parent, parent == folder)
            if probe in checked:
                continue
            location = nullcontext(folder) if parent == folder else TemporaryDirectory(dir=parent)
            with location as directory, NamedTemporaryFile(dir=directory) as stream:
                stream.write(b"1")
            checked.add(probe)
    except OSError as exc:
        raise ReceiptWriteError(
            f"대여이력 상태 폴더에 쓸 수 없습니다 ({root}). "
            "--receipts로 원본 폴더 밖의 쓰기 가능한 경로를 지정하세요."
        ) from exc


def local_marker(receipts, output, name, digest):
    """공유용 상태와 분리한다. 원본 루트와 압축 파일 판본까지 일치할 때만 재사용한다."""
    identity = f"{output.resolve()}\0{name}\0{digest}"
    return receipts / ".local" / sha256(identity.encode()).hexdigest()


def failed_versions(planned, versions, known, *, remote=()):
    """실패한 보완 번호는 그 조회를 결정한 부분 보정본들의 판본에만 적용한다."""
    attempts = {}
    for key, _ in planned:
        if "/backfill/" not in key:
            continue
        digest = None
        for candidate in variants(key):
            if candidate in known:
                if marker(candidate, "partial") not in known:
                    break
                current = versions.get(candidate)
                if key in remote and candidate in remote:
                    # Actions의 --immutable 원본은 경로가 판본이다. 미보고 때만
                    # --prior로 받는 사본의 유무에 따라 복원 키가 바뀌면 안 된다.
                    current = sha256(f"drive-immutable:{candidate}".encode()).hexdigest()
                if digest:
                    # Drive에만 있는 partial은 해시를 받지 않는다. 덮어쓰지 않는
                    # 원격 경로를 결합해 1차 파일 없이 실패한 경우와 구분한다.
                    identity = current or f"remote-partial:{candidate}"
                    digest = sha256(f"{digest}:{identity}".encode()).hexdigest()
                else:
                    digest = current
            elif digest:
                # 1차가 파일 없이 실패하면 2차도 동일한 최초 보정본을 기준으로 한다.
                attempts[candidate] = digest
    return attempts


def exhausted_retries(errors):
    """실패 보고서 복구와 Drive 게시에 같은 보완 횟수 차감 기준을 적용한다."""
    for error in errors:
        if not isinstance(error, dict) or error.get("retry_incomplete"):
            continue
        key = error.get("key")
        if isinstance(key, str) and "/backfill-" in key:
            yield key


def _failure_summaries(root, day):
    # 전용 보고서를 우선하고, 감사 단계만 게시에 성공한 경우에는 실행 요약을 사용한다.
    for source in ("failures", "runs"):
        folder = root / "metadata" / source / "rental_history" / day
        for path in folder.glob("*.json"):
            try:
                report = json.loads(path.read_bytes())
            except (OSError, ValueError):
                continue
            if not isinstance(report, dict) or report.get("kind") != "rental_history":
                continue
            if source == "runs":
                report = report.get("collection_summary")
                if not isinstance(report, dict) or report.get("kind") != "rental_history":
                    continue
                # 실행 보고서의 날짜는 작업 시작일이므로 실제 수집일도 확인한다.
                try:
                    started = datetime.fromisoformat(report.get("started_at"))
                    if started.tzinfo is None or started.astimezone(KST).date().isoformat() != day:
                        continue
                except (TypeError, ValueError, OverflowError):
                    continue
            yield report


def recover_failures(output, day, attempts, known):
    # 실패 보고서 저장과 상태 기록 사이에 종료된 경우에도 같은 보완 횟수를 다시 쓰지 않는다.
    missing = {
        key
        for key in attempts
        if key not in known and marker(key, "failed") not in known
    }
    if not missing:
        return
    for report in _failure_summaries(output, day):
        recorded = report.get("failed_versions")
        errors = report.get("failed")
        if not isinstance(recorded, dict) or not isinstance(errors, list):
            continue
        for key in exhausted_retries(errors):
            if key in missing and recorded.get(key) == attempts[key]:
                known.add(marker(key, "failed"))
                missing.remove(key)
        if not missing:
            return


def restore(planned, existing, output, receipts, prior, day, *, verify_quality=False):
    """정기 수집은 미보고 파일을 복원하고 롤백 점검은 모든 원본의 품질을 읽는다."""
    known = set(existing)
    remote = set(existing)
    versions = {}
    restored, unavailable, legacy = {}, [], []
    for key, _ in planned:
        local_predecessor = False
        for candidate in variants(key):
            # Drive의 경로 목록만으로는 로컬 판본에 대한 실패인지 알 수 없다.
            if local_predecessor:
                known.discard(marker(candidate, "failed"))
            if (output / candidate).is_file():
                local_predecessor = True
                remote.discard(candidate)
                known.add(candidate)
                # 원격 상태가 있어도 로컬 원본은 별도 판본일 수 있다.
                for state in ("reported", "partial"):
                    known.discard(marker(candidate, state))
    if verify_quality:
        # reported는 구버전의 품질 미확인 경고를 보고했을 때도 존재한다.
        candidates = (
            key for base, _ in planned for key in variants(base) if key in known
        )
    else:
        candidates = unreported(planned, known)
    for key in candidates:
        path = output / key
        if not path.is_file():
            if prior is None:
                # 경로로 확보 여부는 알 수 있지만 품질은 원본 없이는 확인할 수 없다.
                unavailable.append(key)
                continue
            path = prior / key
        try:
            with path.open("rb") as raw:
                digest = file_digest(raw, "sha256").hexdigest()
                versions[key] = digest
                names = (marker(key, "reported"), marker(key, "partial"))
                matched = [
                    name
                    for name in names
                    if local_marker(receipts, output, name, digest).is_file()
                ]
                if matched:
                    known.update(matched)
                    if not verify_quality:
                        continue
                quality = read_quality(path, raw, verify_rows=verify_quality)
        except (
            OSError,
            zlib.error,
            EOFError,
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            OverflowError,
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
    attempts = failed_versions(planned, versions, known, remote=remote)
    for key, digest in attempts.items():
        name = marker(key, "failed")
        if local_marker(receipts, output, name, digest).is_file():
            known.add(name)
    recover_failures(output, day, attempts, known)
    if prior is not None:
        # Drive에서 받은 보고서는 재게시하지 않도록 새 원본과 분리한다.
        recover_failures(prior, day, attempts, known)
    return known, restored, unavailable, legacy, versions, attempts


def needs_retry(quality):
    # 페이지 사이에서 순서가 바뀌면 총건수가 같아도 다른 거래가 빠질 수 있다.
    return any(
        quality.get(field, 0)
        for field in (
            "invalid_rows",
            "return_conflicts",
            "total_changes",
            "cross_page_duplicates",
        )
    )


def receipt_states(summary):
    """실행 보고서에 근거가 있는 상태만 생성한다. 부분 실패한 실행도 파일별로 판단한다."""
    qualities = summary["rental_quality"]
    failed = {item["key"] for item in summary.get("failed", [])}
    for key, quality in qualities.items():
        if (
            key in failed
            or not isinstance(quality, dict)
            or type(quality.get("cross_page_duplicates", 0)) is not int
            or any(
                type(quality.get(field)) is not int or quality[field] < 0
                for field in COUNTS
            )
            or not 0
            <= quality.get("cross_page_duplicates", 0)
            <= quality["duplicate_rows"]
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
    for key in exhausted_retries(summary.get("failed", [])):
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


def write_local_marker(root, key, state, output, digest):
    local = local_marker(root, output, marker(key, state), digest)
    local.parent.mkdir(parents=True, exist_ok=True)
    local.touch()


def write_marker(root, key, state, output=None, digest=None):
    path = root / marker(key, state)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"state": state}), encoding="utf8")
    if output is not None and digest:
        write_local_marker(root, key, state, output, digest)


def retry_plan(planned, existing):
    """회차 내 재시도까지 소진한 보완 실패만 차감한다."""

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
