"""회차별 원본과 페이지 수신 시각을 한 파일에 보관한다."""

import argparse
import csv
import gzip
import json
import os
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from functools import partial
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from ai_backend.collection import rental_backfill
from ai_backend.collection.rental_history import NoValidTrips, rental_tasks
from ai_backend.collection.rows import page_rows
from ai_backend.collection.sources import (
    KST,
    MissingApiKey,
    RetryDeadlineExceeded,
    SourceError,
    daejeon_stations,
    seoul_pages,
    tashu_pages,
    weather_pages,
)
from ai_backend.collection.time_limit import time_limit

KINDS = ("inventory", "weather", "forecast", "daily", "rental_history")


class RentalSnapshotWriteError(OSError):
    """조회와 행 검증이 끝난 뒤 대여이력 원본을 저장하지 못한 경우."""


class RentalSummaryExists(FileExistsError):
    def __init__(self, path):
        super().__init__(
            f"대여이력 요약이 이미 있습니다. --summary에 새 파일명을 지정하세요. ({path})"
        )


def _save_failure_report(output, kind, now, payload):
    report = (
        output
        / "metadata"
        / "failures"
        / kind
        / f"{now:%Y-%m-%d}/{uuid.uuid4().hex}.json"
    )
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(payload, encoding="utf-8")


def _save_rental_summary(path, payload):
    # 수집 중 다른 실행이 먼저 만든 요약은 보존하고 직접 생성한 부분 파일만 정리한다.
    try:
        stream = path.open("x", encoding="utf-8")
    except FileExistsError as exc:
        raise RentalSummaryExists(path) from exc
    try:
        with stream:
            stream.write(payload)
    except OSError:
        path.unlink(missing_ok=True)
        raise


def latest_base(product, now):
    # 발표 직후 아직 제공되지 않는 회차는 요청하지 않는다.
    delay = {"observation": 40, "ultra_short_forecast": 45, "short_forecast": 15}[
        product
    ]
    available = now - timedelta(minutes=delay)
    # 초단기예보 원본은 정각 baseTime으로 반환된다.
    base = available.replace(minute=0, second=0, microsecond=0)
    if product == "short_forecast":
        base -= timedelta(hours=(base.hour - 2) % 3)
    return base


def expired_observation(key, now):
    """Drive 원본 키의 실황 발표 시각으로 최근 24시간 조회 기한을 판단한다."""
    if not key.startswith("weather/observation/"):
        return False
    _, _, day, hour, _ = key.split("/")
    base = datetime.strptime(f"{day}/{hour}", "%Y-%m-%d/%H%M").replace(tzinfo=KST)
    return now - base >= timedelta(hours=24)


def grid_fingerprint(keys):
    """계획된 파일명에서 격자만 추려 발표 시각·상품·행 순서와 무관하게 비교한다."""
    cells = {key.rsplit("/", 1)[-1].removesuffix(".json.gz") for key in keys}
    return sha256("\n".join(sorted(cells)).encode("ascii")).hexdigest()


def tasks(kind, now, grid_file):
    """키는 Drive 루트 기준 상대 경로다. 과거 시각에 현재 재고를 덮어쓰지 않는다."""
    day = now.strftime("%Y-%m-%d")
    if kind == "inventory":
        # 10분 칸은 중복 방지용. 실측 비교는 내부 페이지별 collected_at으로 한다.
        slot = now.replace(minute=now.minute // 10 * 10).strftime("%H%M")
        for region, read in (("seoul", seoul_pages), ("daejeon", tashu_pages)):
            yield f"{region}/inventory/{day}/{slot}.json.gz", read
    elif kind == "rental_history":
        yield from rental_tasks(now)
    elif kind == "daily":
        yield f"seoul/station_info/{day}.json.gz", seoul_pages
        yield f"daejeon/station_info/{day}.json.gz", daejeon_stations
        # 이전 실행이 빠졌을 때 최근 7일 내에서 미수집 정각만 복구한다.
        hour = (now - timedelta(days=6)).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        while hour <= now - timedelta(hours=3):
            yield (
                hour.strftime("seoul/hourly_inventory/%Y-%m-%d/%H00.json.gz"),
                partial(seoul_pages, hour.strftime("%Y%m%d%H")),
            )
            hour += timedelta(hours=1)
    else:
        with grid_file.open(encoding="utf-8-sig", newline="") as stream:
            cells = sorted(
                {(int(r["nx"]), int(r["ny"])) for r in csv.DictReader(stream)}
            )
        if not cells:
            raise ValueError("수집할 기상 격자가 없습니다")
        products = (
            ("short_forecast",)
            if kind == "forecast"
            else ("observation", "ultra_short_forecast")
        )
        for product in products:
            base = latest_base(product, now)
            for nx, ny in cells:
                key = f"weather/{product}/{base:%Y-%m-%d/%H%M}/{nx}_{ny}.json.gz"
                yield key, partial(weather_pages, product, base, nx, ny)


def save_snapshot(path, read, started, source, *, versions=None):
    # 모든 페이지 검증 후에만 최종 경로를 만든다. 실패한 임시 파일은 업로드 대상에서 제외된다.
    pages = read()
    for page_no, page in enumerate(pages, start=1):
        try:
            # 변환기는 지연 평가하므로 마지막 행까지 확인한 뒤에만 원본을 저장한다.
            for _ in page_rows(source, page):
                pass
        except KeyError as error:
            raise SourceError(
                f"{source} {page_no}페이지: 필수 필드 {error.args[0]} 누락"
            ) from None
        except (TypeError, ValueError, OverflowError) as error:
            raise SourceError(
                f"{source} {page_no}페이지: 필드 자료형 또는 값 오류 ({type(error).__name__})"
            ) from None
    try:
        return _write_snapshot(path, pages, started, source, versions)
    except OSError as error:
        if source != "seoul/rental_history":
            raise
        # 조회 중의 OSError는 기존 재시도 대상으로 남기고 로컬 경로는 보고하지 않는다.
        raise RentalSnapshotWriteError(type(error).__name__) from error


def _write_snapshot(path, pages, started, source, versions):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "run_started_at": started.isoformat(),
        "pages": pages,
    }
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        with gzip.open(temp, "wt", encoding="utf-8") as out:
            json.dump(payload, out, ensure_ascii=False, separators=(",", ":"))
        if versions is not None:
            # 다른 실행이 같은 경로를 교체해도 현재 보고한 판본에만 완료 상태를 붙인다.
            with temp.open("rb") as raw:
                digest = file_digest(raw, "sha256").hexdigest()
        if source == "seoul/rental_history":
            # 조회 중 다른 실행이 완성한 파일을 덮어쓰지 않는다. POSIX rename은
            # 목적지를 교체하므로 같은 디렉터리에서 완성된 파일의 링크를 생성한다.
            try:
                if os.name == "nt":
                    temp.rename(path)
                else:
                    path.hardlink_to(temp)
            except FileExistsError:
                if not path.is_file():
                    raise
                return None
        else:
            temp.replace(path)
        if versions is not None:
            versions[path] = digest
        return pages
    finally:
        temp.unlink(missing_ok=True)


def inventory_read(read, started, clock):
    """같은 10분 구간에서만 지역 전체를 다시 읽는다. 부분 페이지를 섞지 않는다."""
    slot = started.replace(minute=started.minute // 10 * 10, second=0, microsecond=0)
    deadline = slot + timedelta(minutes=10)

    def attempt():
        if not slot <= clock() < deadline:
            raise SourceError("재고 수집 회차 종료")
        pages = read(deadline=deadline)
        if not pages or any(
            not slot <= datetime.fromisoformat(page["collected_at"]) < deadline
            for page in pages
        ):
            raise SourceError("재고 응답 시각이 수집 회차와 다릅니다")
        return pages

    return attempt, deadline


def collect(
    kind,
    now,
    output,
    existing,
    grid_file,
    summary_path=None,
    *,
    retry_inventory=False,
    receipts=None,
    prior=None,
):
    planned = list(tasks(kind, now, grid_file))
    return collect_plan(
        kind,
        now,
        output,
        existing,
        planned,
        summary_path,
        retry_inventory=retry_inventory,
        receipts=receipts,
        prior=prior,
        # 다음 회차 전에 전송 시간을 남긴다. 미시도 보정본은 다음 실행에서 이어진다.
        until=time.monotonic() + 420 if kind == "rental_history" else None,
    )


def collect_plan(
    kind,
    now,
    output,
    existing,
    planned,
    summary_path=None,
    *,
    retry_inventory=False,
    receipts=None,
    prior=None,
    clock=lambda: datetime.now(KST),
    sleep=time.sleep,
    until=None,
):
    retries = {}
    rental_counts = {}
    written_versions = {}
    rental_quality = {}
    request_plan = planned
    if kind == "rental_history":
        # 보고가 끝난 경고는 다시 집계하지 않으므로 기존 실행의 요약을 보존한다.
        if summary_path is not None and summary_path.exists():
            raise RentalSummaryExists(summary_path)
        receipts = rental_backfill.receipt_root(output, receipts)
        existing, rental_quality, unavailable, legacy, versions, attempts = (
            rental_backfill.restore(
                planned, existing, output, receipts, prior, now.date().isoformat()
            )
        )
        restored = sorted(rental_quality)
        request_plan = rental_backfill.retry_plan(planned, existing)
    pending = [
        (key, read)
        for key, read in request_plan
        if key not in existing and not (output / key).is_file()
    ]

    if kind == "rental_history":
        # 요약을 생략한 실행에서도 보완 실패는 별도 상태로 기록한다.
        keys = {key for key, _ in pending if summary_path is not None or "/backfill-" in key}
        if summary_path is not None:
            keys.update(restored)
            keys.update(legacy)
        rental_backfill.check_receipt_writes(receipts, keys)

    def process(item):
        key, read = item
        source = "/".join(key.split("/", 2)[:2])
        delays = ()
        deadline = None
        if kind == "rental_history":
            # 페이지가 누락되거나 요청에 실패하면 해당 시간대 전체를 다시 읽는다.
            delays = (3, 10)
        if kind == "inventory" and retry_inventory:
            read, deadline = inventory_read(read, now, clock)
            delays = (15, 45, 90)
        for attempt in range(len(delays) + 1):
            try:
                pages = save_snapshot(
                    output / key,
                    read,
                    now,
                    source,
                    versions=written_versions if kind == "rental_history" else None,
                )
                if kind == "rental_history":
                    if pages is None:
                        return {"key": key, "skipped": True}
                    rental_counts[key] = sum(len(p["response"]["rows"]) for p in pages)
                    if quality := pages[0]["response"].get("quality"):
                        rental_quality[key] = quality
                return None
            except (
                SourceError,
                OSError,
                KeyError,
                IndexError,
                TypeError,
                ValueError,
                AttributeError,
                OverflowError,
            ) as error:
                # 인증 정보가 포함될 수 있는 예외 문자열은 기록하지 않는다.
                if isinstance(error, RentalSnapshotWriteError) and "/backfill-" in key:
                    # 정상 응답을 다시 요청해도 저장 장애는 해결되지 않는다.
                    # 회차는 실패로 남기되 다음 실행에서 같은 보완 번호를 쓰도록 한다.
                    return {
                        "key": key,
                        "error": f"대여이력 원본 저장 실패 ({error})",
                        "retry_incomplete": True,
                    }
                if isinstance(error, (SourceError, RentalSnapshotWriteError)):
                    reason = str(error)
                elif isinstance(error, TimeoutError):
                    # 내부 마감 구분과 무관하게 기존 복구 보고서의 오류 이름을 유지한다.
                    reason = "TimeoutError"
                else:
                    reason = type(error).__name__
                # 키가 없으면 실제 요청을 시작하지 못하므로 같은 설정으로 재시도하지 않는다.
                missing_key = kind == "rental_history" and isinstance(error, MissingApiKey)
                if attempt < len(delays) and not missing_key:
                    delay = delays[attempt]
                    if (
                        deadline is None
                        or clock() + timedelta(seconds=delay) < deadline
                    ) and (until is None or time.monotonic() + delay < until):
                        sleep(delay)
                        if until is None or time.monotonic() < until:
                            retries[key] = attempt + 1
                            continue
                # 실패는 보고하되 회차 마감으로 재시도를 다 쓰지 못한 보완은 다음에 이어 간다.
                failure = {"key": key, "error": reason}
                if (
                    kind == "rental_history"
                    and "/backfill-" in key
                    and (
                        missing_key
                        or attempt < len(delays)
                        # 마지막 요청도 HTTP 내부 재시도나 응답 수신 중 마감될 수 있다.
                        or isinstance(error, RetryDeadlineExceeded)
                        or (until is not None and time.monotonic() >= until)
                    )
                ):
                    failure["retry_incomplete"] = True
                if isinstance(error, NoValidTrips):
                    rental_quality[key] = error.quality
                return failure

    def run_item(item):
        # 스레드 풀에 이미 들어간 대기 항목도 실제 시작 직전에 검사한다.
        if until is not None and time.monotonic() >= until:
            return {"key": item[0], "deferred": True}
        with time_limit(until):
            return process(item)

    with ThreadPoolExecutor(max_workers=3) as workers:
        results = [result for result in workers.map(run_item, pending) if result]
    failed = [result for result in results if "error" in result]
    deferred = [result["key"] for result in results if result.get("deferred")]
    skipped = sum(1 for result in results if result.get("skipped"))
    summary = {
        "kind": kind,
        "started_at": now.isoformat(),
        "planned": len(planned),
        "written": len(pending) - len(failed) - len(deferred) - skipped,
        "deferred": deferred,
        "skipped": len(planned) - len(pending) + skipped,
        "failed": failed,
        "retries": retries,
    }
    if kind == "rental_history":
        # 시간대별 집계에는 원본 행 없이 고정된 사유 코드와 건수만 넣는다.
        versions.update({k: written_versions[output / k] for k in rental_counts})
        summary["failed_versions"] = {
            key: attempts[key]
            for key in rental_backfill.exhausted_retries(failed)
            if key in attempts
        }
        summary["quality_restored"] = restored
        summary["quality_unavailable"] = unavailable
        summary["quality_legacy"] = legacy
        summary["rental_quality"] = rental_quality
        for field in rental_backfill.COUNTS:
            summary[field] = sum(q[field] for q in rental_quality.values())
        # 파일 수와 거래 행 수를 분리한다. 같은 거래가 다음 조회에도 나타날 수 있다.
        missing = {entry["key"] for entry in failed} | set(deferred)
        recent = [key for key, _ in planned if "/backfill" not in key]
        summary["recent_files"] = sum(k not in missing for k in recent)
        summary["recent_rows"] = sum(rental_counts.get(k, 0) for k in recent)
        # 보완 시도가 실패하거나 미뤄져도 기존 파일은 남는다. 원래 계획의 대여 시간대별로 한 번만 센다.
        summary["backfill_files"] = sum(
            any(
                path in existing or path in rental_counts or (output / path).is_file()
                for path in rental_backfill.variants(key)
            )
            for key, _ in planned
            if "/backfill/" in key
        )
        summary["backfill_rows"] = sum(
            v for k, v in rental_counts.items() if "/backfill" in k
        )
    if kind in ("weather", "forecast"):
        # --grids를 다시 읽지 않고 기존 파일로 건너뛴 대상까지 최초 계획에 포함한다.
        summary["grid_sha256"] = grid_fingerprint(key for key, _ in planned)
    payload = json.dumps(summary, ensure_ascii=False)
    # 대여이력 재시작은 실행마다 경로가 다른 요약 대신 같은 날의 실패 보고서를 읽는다.
    # 요약 저장 직후 종료돼도 소진한 보완 번호를 복원할 수 있도록 먼저 기록한다.
    if kind == "rental_history":
        marker_failures = []
        try:
            if failed or deferred:
                _save_failure_report(output, kind, now, payload)
        except OSError as report_error:
            # 복구용 보고서가 없으면 소진된 번호만 판본별로 남긴다.
            # 요약 저장 전이며 Drive 게시용 상태와 품질 확인 표시는 만들지 않는다.
            for key, digest in summary["failed_versions"].items():
                try:
                    rental_backfill.write_local_marker(
                        receipts, key, "failed", output, digest
                    )
                except OSError as marker_error:
                    note = f"{key} 보완 횟수도 저장하지 못했습니다. {marker_error}"
                    marker_failures.append(note)
                    report_error.add_note(note)
            raise
        finally:
            # 모든 행이 무효면 원본이 없다. 보고서 쓰기가 실패해도 집계는 남기고
            # 예외를 전파해 아래의 완료 상태가 잘못 기록되지 않도록 한다.
            print(payload, flush=True)
            if summary_path is not None:
                try:
                    _save_rental_summary(summary_path, payload)
                except OSError:
                    # 요약 충돌 시 CLI가 앞선 예외를 숨겨도 재조회 위험은 알린다.
                    for note in marker_failures:
                        print(note, file=sys.stderr)
                    raise
        # 요약 저장 전에는 경고를 다시 읽을 수 있어야 한다. 요약을 생략해도
        # 실패 보고서에 기록한 보완 시도는 재시도 한도에 반영한다.
        for key, state in rental_backfill.receipt_states(summary):
            if summary_path is not None or state == "failed":
                digest = (attempts if state == "failed" else versions).get(key)
                rental_backfill.write_marker(receipts, key, state, output, digest)
    else:
        if summary_path is not None:
            summary_path.write_text(payload, encoding="utf-8")
        print(payload, flush=True)
        if failed or deferred:
            _save_failure_report(output, kind, now, payload)
    return not failed and not deferred


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=KINDS)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--existing", type=Path, help="Drive에 올라간 파일의 상대 경로 목록"
    )
    parser.add_argument(
        "--grids", type=Path, default=Path(__file__).with_name("grids.csv")
    )
    parser.add_argument(
        "--list-keys", action="store_true", help="조회할 상대 경로만 출력"
    )
    parser.add_argument(
        "--started-at", type=datetime.fromisoformat, help="동일 실행의 계획 기준 시각"
    )
    parser.add_argument(
        "--receipts",
        type=Path,
        help="원본 밖의 쓰기 가능한 대여이력 상태 폴더 (기본: <output>.receipts)",
    )
    parser.add_argument(
        "--list-lookup",
        action="store_true",
        help="보완 시도와 상태를 포함한 Drive 조회 목록",
    )
    parser.add_argument(
        "--prior", type=Path, help="기존 대여이력 원본과 수집일별 실패·실행 보고서가 있는 복구 루트"
    )
    parser.add_argument(
        "--list-unreported",
        action="store_true",
        help="보고 확인이 없는 기존 대여이력 경로",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        help="수집 결과 JSON 경로 (대여이력은 실행마다 새 파일명 지정)",
    )
    args = parser.parse_args()
    now = args.started_at or datetime.now(KST)
    if now.tzinfo is None:
        parser.error("--started-at에 시간대를 지정하세요")
    now = now.astimezone(KST)
    if args.list_keys or args.list_lookup:
        for key, _ in tasks(args.kind, now, args.grids):
            if args.list_lookup and args.kind == "rental_history":
                for candidate in rental_backfill.lookup_keys(key):
                    print(candidate)
            else:
                print(key)
        return
    existing = (
        set(args.existing.read_text(encoding="utf-8").splitlines())
        if args.existing
        else set()
    )
    if args.list_unreported:
        if args.kind != "rental_history":
            parser.error("--list-unreported는 대여이력 전용입니다")
        for key in rental_backfill.unreported(rental_tasks(now), existing):
            print(key)
        return
    if not collect(
        args.kind,
        now,
        args.output,
        existing,
        args.grids,
        args.summary,
        retry_inventory=True,
        receipts=args.receipts,
        prior=args.prior,
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except (RentalSummaryExists, rental_backfill.ReceiptWriteError) as error:
        raise SystemExit(str(error)) from None
