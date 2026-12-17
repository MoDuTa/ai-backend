"""Drive에서 누락을 확인한 뒤 해당 시각으로 조회할 수 있는 원본만 복구한다."""

import argparse
import json
import os
import subprocess
import time
from datetime import date, datetime, timedelta
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from ai_backend.collection.audit import inventory_slots
from ai_backend.collection.publish_status import Drive, rclone
from ai_backend.collection.realtime import collect_plan, expired_observation, tasks
from ai_backend.collection.sources import KST, SourceError
from ai_backend.collection.time_limit import remaining_seconds, time_limit

GRIDS = Path(__file__).with_name("grids.csv")
WEATHER_WINDOW = timedelta(hours=24)
RESERVED_WINDOW = WEATHER_WINDOW + timedelta(minutes=55)
LABELS = {
    "seoul/inventory": "서울 10분 재고",
    "daejeon/inventory": "대전 10분 재고",
    "seoul/hourly_inventory": "서울 시간별 재고",
    "weather/observation": "기상 실황",
    "weather/ultra_short_forecast": "초단기예보",
    "weather/short_forecast": "단기예보",
    "seoul/station_info": "서울 대여소 정보",
    "daejeon/station_info": "대전 대여소 정보",
}


def check_dates(start, end, today):
    if not today - timedelta(days=6) <= start <= end <= today:
        raise ValueError(
            "오늘을 포함한 최근 7일 안에서 시작일과 종료일을 선택해 주세요."
        )


def _weather_tasks(day, now, grids, *, since=None, before=None):
    """정기 수집과 같은 발표분을 계산하되 업로드에 10분의 여유를 둔다."""
    for hour in range(24):
        base = datetime(day.year, day.month, day.day, hour, tzinfo=KST)
        if since is not None and base < since:
            continue
        if before is not None and base >= before:
            continue
        for kind, minute in (("weather", 52), ("forecast", 22)):
            if kind == "forecast" and hour % 3 != 2:
                continue
            scheduled = base.replace(minute=minute)
            if scheduled + timedelta(minutes=10) <= now:
                yield from tasks(kind, scheduled, grids)


def recent_weather_plan(now, grids=GRIDS):
    """실제 실행 시각에서 24시간을 거슬러 올라가 조회 기한이 짧은 실황부터 복구한다."""
    since = now - WEATHER_WINDOW
    observations = {}
    forecasts = {}
    for day in (since.date(), now.date()):
        for key, read in _weather_tasks(day, now, grids, since=since):
            # recover가 입력 순서대로 작업을 제출하므로 실황을 오래된 순으로 먼저 넣는다.
            if key.startswith("weather/observation/"):
                observations[key] = read
            else:
                forecasts[key] = read
    return observations | forecasts


def _station_snapshot(read, day):
    # Drive 대조·페이지 수신 중에도 자정이 지날 수 있다.
    if datetime.now(KST).date() != day:
        raise SourceError("대여소 정보 수집일 경과")
    pages = read()
    for page in pages:
        received = datetime.fromisoformat(page["collected_at"])
        if received.tzinfo is None or received.astimezone(KST).date() != day:
            raise SourceError("대여소 정보 수신일 불일치")
    return pages


def plan(start, end, now, grids=GRIDS, *, reserve_weather=False, planned_at=None):
    """값이 None인 원본은 확인만 한다. 과거 재고에 현재 응답을 넣지 않는다."""
    planned_at = planned_at or now
    check_dates(start, end, planned_at.date())
    # 이미 실행 중인 기상 작업은 최대 55분 전에 계획한 시각까지 쓸 수 있다.
    cutoff = planned_at - RESERVED_WINDOW if reserve_weather else None
    daily = dict(tasks("daily", now, grids))
    # 대조 범위는 계획 시각에 고정하고, 실행 중 조회 기한이 지난 원본은 확인만 한다.
    planned_daily = (
        daily if planned_at == now else dict(tasks("daily", planned_at, grids))
    )
    expected = {}
    for offset in range((end - start).days + 1):
        day = end - timedelta(days=offset)
        for slots in inventory_slots(day).values():
            for key, instant in slots.items():
                if instant + timedelta(minutes=10) <= now:
                    expected[key] = None
        for city in ("seoul", "daejeon"):
            key = f"{city}/station_info/{day}.json.gz"
            if day < now.date() or (now.hour, now.minute) >= (0, 30):
                read = daily.get(key)
                expected[key] = partial(_station_snapshot, read, day) if read else None
        for key in planned_daily:
            if key.startswith(f"seoul/hourly_inventory/{day}/"):
                expected[key] = daily.get(key)

        expected.update(_weather_tasks(day, planned_at, grids, before=cutoff))
    return expected


def requested_weather_plan(start, end, now, grids=GRIDS):
    """기간 복구에서 분리한 기상분을 같은 기준 시각으로 전부 검사한다."""
    check_dates(start, end, now.date())
    since = now - RESERVED_WINDOW
    weather = {}
    for offset in range((end - start).days + 1):
        day = start + timedelta(days=offset)
        weather.update(_weather_tasks(day, now, grids, since=since))

    # 기한이 임박한 실황을 가장 먼저 요청하고 이미 만료된 실황은 뒤로 보낸다.
    def priority(key):
        if not key.startswith("weather/observation/"):
            return 2
        return int(expired_observation(key, now))

    return {key: weather[key] for key in sorted(weather, key=priority)}


def present(root, keys):
    """동명 Drive 폴더까지 합산한다. 조회 실패를 빈 폴더로 처리하지 않는다."""
    drive = Drive(root)
    if not drive.folders("metadata", "runs"):
        raise ValueError("Drive 수집 루트를 확인할 수 없습니다.")
    found = set()
    # Drive는 같은 날짜 아래에도 동명 발표 폴더가 생긴다. 파일의 바로 위
    # 폴더까지 ID로 찾아야 경로 기반 재귀 조회에서 빠지는 격자가 없다.
    prefixes = {tuple(key.split("/")[:-1]) for key in keys}
    for parts in sorted(prefixes):
        for parent in drive.folders(*parts):
            names = rclone("lsf", parent, "--files-only")
            found.update("/".join((*parts, name)) for name in names.splitlines())
    return found.intersection(keys)


def upload(root, directory):
    subprocess.run(
        [
            "rclone",
            "copy",
            str(directory),
            "gdrive:",
            "--drive-root-folder-id",
            root,
            "--retries",
            "3",
            "--immutable",
            "--no-traverse",
            "--include",
            "*.json.gz",
        ],
        check=True,
        timeout=remaining_seconds(),
    )


def lookup_failure(stage, error):
    # rclone 예외에는 경로, 인증 설정 등이 들어갈 수 있어 원문은 공개하지 않는다.
    phase = {
        "initial": "최초 조회",
        "next": "후속 묶음 조회",
        "final": "업로드 후 재조회",
    }[stage]
    if isinstance(error, (TimeoutError, subprocess.TimeoutExpired)):
        reason = "조회 시간 초과"
    elif isinstance(error, subprocess.CalledProcessError):
        reason = f"rclone 종료 코드 {error.returncode}"
    elif isinstance(error, OSError):
        reason = "rclone 실행 오류"
    else:
        reason = "수집 폴더 또는 목록 형식 오류"
    return {
        "status": "lookup_failed",
        "stage": stage,
        "message": f"Drive {phase} 실패 ({reason}). 파일 상태를 확정할 수 없습니다.",
        "groups": {},
        "remaining": {},
    }


LOOKUP_ERRORS = (subprocess.SubprocessError, OSError, ValueError, KeyError, TypeError)


def _lookup_groups(expected, now):
    """최근 기상은 조회 가능한 가장 오래된 실황 한 회차부터 대조하고 즉시 수집한다."""
    hours = (
        key.rsplit("/", 1)[0] + "/"
        for key in expected
        if key.startswith("weather/observation/") and not expired_observation(key, now)
    )
    urgent = min(hours, default=None)
    if not urgent:
        return [expected]
    first = {key: read for key, read in expected.items() if key.startswith(urgent)}
    rest = {key: read for key, read in expected.items() if key not in first}
    return [first, rest] if rest else [first]


def _collect_batches(root, pending, now, until, attempted, uploads, failed):
    upload_until = until + 120
    # 일부 API가 느리더라도 완료한 묶음은 먼저 Drive에 보존한다.
    for index in range(0, len(pending), 100):
        if time.monotonic() >= until:
            break
        with TemporaryDirectory() as temp:
            base = Path(temp)
            batch = pending[index : index + 100]
            raw = base / "raw"
            summary = base / "summary.json"
            collect_plan("recovery", now, raw, set(), batch, summary, until=until)
            result = json.loads(summary.read_text(encoding="utf-8"))
            failed.update({entry["key"]: entry["error"] for entry in result["failed"]})
            sent = {key for key, _ in batch} - set(result["deferred"])
            attempted.update(sent)
            if result["written"]:
                uploads.update(sent - failed.keys())
                try:
                    with time_limit(upload_until):
                        upload(root, raw)
                except (OSError, subprocess.SubprocessError) as error:
                    # 일부만 전송됐을 수 있으므로 아래에서 실제 Drive 상태로 판정한다.
                    timed_out = isinstance(
                        error, (TimeoutError, subprocess.TimeoutExpired)
                    )
                    for key in sent:
                        failed.setdefault(
                            key,
                            "Drive 전송 시간 초과" if timed_out else "Drive 전송 실패",
                        )


def recover(root, expected, now, *, budget_seconds=2400, lookup_seconds=None):
    # 정기·기간 작업은 기존 40분 통합 예산을 유지한다. 수동 최근 기상만 대조 시간을
    # 별도 누적하고, 회차를 나눠도 수집·전송·재검사 마감을 초기화하지 않는다.
    until = time.monotonic() + budget_seconds
    groups_to_check = (
        [expected] if lookup_seconds is None else _lookup_groups(expected, now)
    )
    missing = set()
    pending = []
    attempted = set()
    failed = {}
    uploads = set()
    failure = None
    for index, group in enumerate(groups_to_check):
        started = time.monotonic()
        lookup_until = until if lookup_seconds is None else started + lookup_seconds
        try:
            with time_limit(lookup_until):
                before = present(root, group)
                if lookup_seconds is not None:
                    remaining_seconds()
        except LOOKUP_ERRORS as error:
            if index == 0:
                return lookup_failure("initial", error)
            # 이전 묶음의 전송은 검증하되, 대조하지 못한 키는 누락으로 간주하지 않는다.
            failure = lookup_failure("next", error)
            failure["unchecked"] = sorted(group)
            break
        finally:
            if lookup_seconds is not None:
                elapsed = min(lookup_seconds, time.monotonic() - started)
                lookup_seconds -= elapsed
                until += elapsed
        missing.update(group.keys() - before)
        batch = [(key, read) for key, read in group.items() if key in missing and read]
        pending.extend(batch)
        _collect_batches(root, batch, now, until, attempted, uploads, failed)
    verify_until = until + 120 + 360
    # 전송 명령의 성공만으로 복구 완료로 집계하지 않는다.
    try:
        with time_limit(verify_until):
            remaining_seconds()
            verified = present(root, missing) if missing else set()
    except LOOKUP_ERRORS as error:
        verification = lookup_failure("final", error)
        if failure is None:
            failure = verification
        else:
            failure["message"] += " " + verification["message"]
        verified = set()
    if failure is not None:
        failure.update(
            attempted=sorted(attempted),
            attempt_errors=failed,
            deferred=sorted(key for key, _ in pending if key not in attempted),
            upload_attempts=sorted(uploads),
            verified_uploads=sorted(uploads & verified),
            unconfirmed_uploads=sorted(uploads - verified),
        )
        failure["message"] += (
            f" 수집 시도 {len(attempted)}건 · 전송 시도 {len(uploads)}건 · "
            f"복구 확인 {len(uploads & verified)}건 · 전송 미확인 {len(uploads - verified)}건"
        )
        return failure
    # 계획 시각은 고정하되, 전송·재조회 중 지난 24시간 경계도 반영한다.
    checked_at = datetime.now(KST)
    # 코드 10 자체는 파라미터 오류일 수도 있어, 기한이 지난 실황에만 적용한다.
    expired = {
        key
        for key in missing - verified
        if failed.get(key) == "기상청 응답 오류 10"
        and expired_observation(key, checked_at)
    }
    groups = {}
    for prefix, label in LABELS.items():
        keys = {key for key in missing if key.startswith(prefix + "/")}
        if not keys and not any(key.startswith(prefix + "/") for key in expected):
            continue
        left = keys - verified
        groups[label] = {
            "missing": len(keys),
            "verified": len(keys & verified),
            "unavailable": sum(expected[k] is None or k in expired for k in left),
            "failed": len((left & attempted) - expired),
            "deferred": sum(
                expected[k] is not None and k not in attempted for k in left
            ),
        }
    return {
        "groups": groups,
        "remaining": {
            key: (
                "실황 조회 기한 경과 (기상청 응답 오류 10)"
                if key in expired
                else "과거 조회 불가"
                if expected[key] is None
                else "시간 제한으로 미시도"
                if key not in attempted
                else failed.get(key, "Drive 업로드 미확인")
            )
            for key in sorted(missing - verified)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat)
    parser.add_argument("--end", type=date.fromisoformat)
    parser.add_argument(
        "--weather-only", action="store_true", help="최근 24시간 기상 자료만 복구"
    )
    parser.add_argument(
        "--reserve-weather",
        action="store_true",
        help="정기 복구가 처리하는 최근 기상 구간 제외",
    )
    parser.add_argument(
        "--recent-weather",
        action="store_true",
        help="기간 복구에서 분리한 최근 기상분 검사",
    )
    parser.add_argument("--planned-at", type=datetime.fromisoformat)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    now = datetime.now(KST)
    if args.reserve_weather or args.recent_weather:
        if (
            args.reserve_weather == args.recent_weather
            or args.weather_only
            or not args.planned_at
            or args.planned_at.tzinfo is None
        ):
            parser.error(
                "분리 복구에는 하나의 작업 범위와 시간대가 있는 공통 기준 시각이 필요합니다."
            )
        planned_at = args.planned_at.astimezone(KST)
    elif args.planned_at:
        parser.error("분리 복구에서만 --planned-at을 지정하세요.")
    if args.weather_only:
        if args.start or args.end or args.reserve_weather:
            parser.error(
                "--weather-only와 날짜 범위 또는 --reserve-weather는 함께 지정할 수 없습니다."
            )
        since = now - WEATHER_WINDOW
        start, end = since.date(), now.date()
        expected = recent_weather_plan(now)
        period = f"최근 24시간 기상 · {since:%Y-%m-%d %H:%M} ~ {now:%Y-%m-%d %H:%M}"
    else:
        if not args.start or not args.end:
            parser.error("기간 복구에는 --start와 --end가 모두 필요합니다.")
        start, end = args.start, args.end
        if args.recent_weather:
            expected = requested_weather_plan(start, end, planned_at)
        elif args.reserve_weather:
            expected = plan(
                start, end, now, reserve_weather=True, planned_at=planned_at
            )
        else:
            expected = plan(start, end, now)
        period = f"{start} ~ {end}"
    # 수동 기상 조회가 정기 복구를 오래 지연시키지 않게 수집 예산을 제한한다.
    options = (
        {"budget_seconds": 300, "lookup_seconds": 360} if args.recent_weather else {}
    )
    result = recover(os.environ["DRIVE_FOLDER_ID"], expected, now, **options)
    if args.reserve_weather or args.recent_weather:
        result["planned_at_kst"] = planned_at.isoformat()
        result["part"] = "recent" if args.recent_weather else "period"
        period += " · 최근 기상" if args.recent_weather else " · 최근 기상 별도 검사"
    if args.weather_only:
        result.update(
            window_start_kst=since.isoformat(), window_end_kst=now.isoformat()
        )
    result.update(
        start=str(start),
        end=str(end),
        checked_at=datetime.now(KST).isoformat(),
    )
    args.report.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    if result.get("status") == "lookup_failed":
        message = result["message"]
        print(message)
        if os.getenv("GITHUB_STEP_SUMMARY"):
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as out:
                print(message, file=out)
        raise SystemExit(1)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as out:
            print(f"### {period} (KST) Drive 대조 결과", file=out)
            print(
                "| 항목 | 누락 | 복구 확인 | 과거 조회 불가 | 실패 | 미시도 |", file=out
            )
            print("|---|---:|---:|---:|---:|---:|", file=out)
            for name, counts in result["groups"].items():
                print(
                    f"| {name} | " + " | ".join(map(str, counts.values())) + " |",
                    file=out,
                )
    if any(row["failed"] or row["deferred"] for row in result["groups"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
