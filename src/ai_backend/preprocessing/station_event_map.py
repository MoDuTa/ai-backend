"""서울 문화행사 일정을 정제하고 따릉이 대여소와 행사장 간의 거리를 매핑합니다.

연도별 폴더에 event_schedule.parquet과 station_event_venues.parquet을 저장합니다.
학습셋을 만들 때 대여소 위치 기준일을 선택하고 venue_id로 일정을 연결합니다.
종류별 당일 행사는 event_date와 event_id로 중복을 제거해 셉니다. period_only는
행사 전체 기간만 아는 경우라 행사일 또는 시작·종료 건수로 바로 계산할 수 없습니다.
행사 원본의 신청일은 참고용으로 보존합니다. 과거 예측에 쓰려면 당시 일정의
공개 여부를 따로 확인해야 합니다.
"""

import argparse
import csv
import hashlib
import io
import math
import re
import unicodedata
from datetime import date, datetime, time, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlsplit

import pandas as pd

from ai_backend.preprocessing.station_transit_map import (
    bike_snapshots,
    latest_snapshot,
    nearby_point_indices,
)

REQUIRED_COLUMNS = {
    "공연/행사명",
    "분류",
    "장소",
    "시작일",
    "종료일",
    "행사시간",
    "신청일",
    "경도(Y좌표)",
    "위도(X좌표)",
    "문화포털상세URL",
}
WEEKDAY = {day: index for index, day in enumerate("월화수목금토일")}
TIME = r"\d{1,2}:\d{2}"
DAY = r"[월화수목금토일](?:요일)?"
TIME_BLOCK = re.compile(
    rf"(?:(?P<days>{DAY}(?:\s*[·/]\s*{DAY})*)\s+)?"
    rf"(?P<start>{TIME})(?:\s*[~–-]\s*(?P<end>{TIME}))?"
)


def tidy(value: str | None) -> str:
    return " ".join(unicodedata.normalize("NFKC", value or "").split())


def input_events(path: Path) -> list[dict]:
    return parse_events(path.read_bytes())


def parse_events(raw: bytes) -> list[dict]:
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        # 보관된 CSV에는 CP949로도 읽을 수 없는 문자가 일부 있습니다.
        # 행은 유지하고, 문자가 깨진 위치·시간 값은 아래에서 매핑에 쓰지 않습니다.
        text = raw.decode("cp949", errors="replace")
    reader = csv.DictReader(io.StringIO(text, newline=""))
    missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
    if missing:
        raise ValueError(f"문화행사 CSV 필수 열 누락: {', '.join(sorted(missing))}")
    return list(reader)


def iso_day(value: str | None) -> date | None:
    try:
        return date.fromisoformat(tidy(value)[:10])
    except ValueError:
        return None


def event_key(row: dict, name: str, place: str, first: date, last: date) -> str:
    url = tidy(row["문화포털상세URL"])
    try:
        code = parse_qs(urlsplit(url).query).get("cultcode", [""])[0]
    except ValueError:
        code = ""
    if code:
        return code
    identity = f"{name}|{place}|{first}|{last}".encode()
    return "event-" + hashlib.sha256(identity).hexdigest()[:20]


def locate_venue(row: dict, place: str) -> tuple[str, dict | None]:
    # 여러 장소가 쉼표 등으로 나열된 행은 좌표가 가리키는 장소를 확정하기 어렵습니다.
    if re.search(r"[,;|]|\s/\s|\s외\s|\s등\s|\s등$", place):
        return "ambiguous_venue", None
    if not place or "\ufffd" in place:
        return "missing_venue_name", None
    try:
        lat = float(row["위도(X좌표)"] or "")
        lon = float(row["경도(Y좌표)"] or "")
    except ValueError:
        return "invalid_coordinates", None
    if not (33 <= lat <= 39 and 124 <= lon <= 132):
        return "invalid_coordinates", None
    # 행사명과 독립된 행사장 ID를 만들어 같은 위치의 여러 행사가 거리를 재사용합니다.
    identity = f"{place.casefold()}|{lat:.5f}|{lon:.5f}".encode()
    venue_id = "venue-" + hashlib.sha256(identity).hexdigest()[:20]
    return "mapped", {
        "venue_id": venue_id,
        "venue_name": place,
        "latitude": round(lat, 5),
        "longitude": round(lon, 5),
    }


def clock_minutes(value: str, *, allow_midnight: bool = False) -> int:
    hour, minute = map(int, value.split(":"))
    if allow_midnight and hour == 24 and minute == 0:
        return 1440
    if hour >= 24 or minute >= 60:
        raise ValueError(f"잘못된 시각: {value}")
    return hour * 60 + minute


def parse_times(text: str, single_day: bool) -> list[tuple[set[int], int, int | None]]:
    """단일 행사일, 매일, 요일이 명시된 경우의 분 단위 시각을 해석합니다."""
    daily = bool(re.match(r"^매일\s+", text))
    if daily:
        text = text.removeprefix("매일").strip()
    times = []
    for part in re.split(r"\s*(?:[,;|]|/(?=\s*\d{1,2}:))\s*", text):
        block = TIME_BLOCK.fullmatch(part)
        if not block:
            return []
        days = block["days"]
        # 여러 날에 걸친 행사의 시각을 매일 반복한다고 가정하지 않습니다.
        if not (single_day or daily or days):
            return []
        weekdays = (
            set(range(7))
            if not days
            else {WEEKDAY[token[0]] for token in re.findall(DAY, days)}
        )
        try:
            start = clock_minutes(block["start"])
            end = (
                clock_minutes(block["end"], allow_midnight=True)
                if block["end"]
                else None
            )
        except ValueError:
            return []
        if end is not None and end < start:
            end += 1440
        times.append((weekdays, start, end))
    return times


def event_times(first: date, last: date, schedule: str, year: int) -> list[dict]:
    first_day, last_day = date(year, 1, 1), date(year, 12, 31)
    yesterday = first_day - timedelta(days=1)
    patterns = parse_times(schedule, single_day=first == last)
    if not patterns:
        if last < first_day or first > last_day:
            return []
        # 날짜 또는 행사 기간은 남기고, 모호한 세부 시각은 결측으로 둡니다.
        return [
            {
                "schedule_status": "day_only" if first == last else "period_only",
                "event_date": first if first == last else None,
                "starts_at_kst": None,
                "ends_at_kst": None,
            }
        ]

    records = []
    day = max(first, yesterday)
    while day <= min(last, last_day):
        midnight = datetime.combine(day, time.min)
        for weekdays, start, end in patterns:
            if day.weekday() not in weekdays:
                continue
            start_time = midnight + timedelta(minutes=start)
            end_time = midnight + timedelta(minutes=end) if end is not None else None
            # 전날 시작해서 올해 자정을 넘긴 종료도 연결할 수 있게 보존합니다.
            if day == yesterday and (end_time is None or end_time.date() < first_day):
                continue
            records.append(
                {
                    "schedule_status": "timed",
                    "event_date": day,
                    "starts_at_kst": start_time,
                    "ends_at_kst": end_time,
                }
            )
        day += timedelta(days=1)
    return records


def normalize_events(path: Path, year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    events, venues = [], {}
    reviewed, invalid_dates = set(), 0
    for row in input_events(path):
        first, last = iso_day(row["시작일"]), iso_day(row["종료일"])
        if first is None or last is None or last < first:
            invalid_dates += 1
            continue
        if first.year > year or last < date(year - 1, 12, 31):
            continue
        name, place, schedule = (
            tidy(row["공연/행사명"]),
            tidy(row["장소"]),
            tidy(row["행사시간"]),
        )
        dates = event_times(first, last, schedule, year)
        if not dates:
            continue
        event_id = event_key(row, name, place, first, last)
        signature = (
            event_id,
            name,
            place,
            first,
            last,
            schedule,
            row["분류"],
            row["위도(X좌표)"],
            row["경도(Y좌표)"],
        )
        if signature in reviewed:
            continue
        reviewed.add(signature)
        venue_status, venue = locate_venue(row, place)
        venue_id = venue["venue_id"] if venue is not None else None
        if venue is not None:
            venues[venue_id] = venue
        for timing in dates:
            events.append(
                {
                    "event_id": event_id,
                    "event_name": name,
                    "event_category": tidy(row["분류"]),
                    "venue_id": venue_id,
                    "venue_name_raw": place,
                    "venue_status": venue_status,
                    "event_start_date": first,
                    "event_end_date": last,
                    "application_date": iso_day(row["신청일"]),
                    "schedule_raw": schedule,
                    **timing,
                }
            )

    if invalid_dates:
        print(f"원본에서 유효한 시작·종료일이 없는 {invalid_dates:,}행 제외")
    if not events:
        raise ValueError(f"{year}년에 해당하는 유효한 문화행사 일정이 없습니다.")
    schedule_frame = pd.DataFrame(events).drop_duplicates()
    for c in (
        "event_start_date",
        "event_end_date",
        "application_date",
        "event_date",
        "starts_at_kst",
        "ends_at_kst",
    ):
        schedule_frame[c] = pd.to_datetime(schedule_frame[c])
    for c in (
        "event_id",
        "event_name",
        "event_category",
        "venue_id",
        "venue_name_raw",
        "venue_status",
        "schedule_raw",
        "schedule_status",
    ):
        schedule_frame[c] = schedule_frame[c].astype("string")
    venue_frame = pd.DataFrame(
        venues.values(), columns=["venue_id", "venue_name", "latitude", "longitude"]
    )
    return schedule_frame, venue_frame


def map_stations(
    path: Path, venues: pd.DataFrame, year: int, radius_m: float
) -> pd.DataFrame:
    first_day, last_day = date(year, 1, 1), date(year, 12, 31)
    snapshots = bike_snapshots(path, last_day)
    days = {first_day} | {
        item.available_from
        for item in snapshots
        if first_day <= item.available_from <= last_day
    }
    frames = []
    for day in sorted(days):
        snapshot = latest_snapshot(snapshots, day)
        if snapshot is None:
            continue
        bike_rows, venue_rows, distances_m = nearby_point_indices(
            snapshot.points, venues, radius_m
        )
        matches = venues.iloc[venue_rows].reset_index(drop=True)
        matches["station_no"] = snapshot.points["station_no"].to_numpy()[bike_rows]
        matches["distance_m"] = distances_m
        if matches.empty:
            # Keep the effective date even when the snapshot has no links.
            matches = matches.reindex([0])
        matches["snapshot_date"] = pd.Timestamp(day)
        matches["bike_snapshot_month"] = snapshot.basis_date.strftime("%Y-%m")
        frames.append(matches)
    if not frames:
        raise ValueError(f"{year}년에 사용할 수 있는 대여소 좌표 기준판이 없습니다.")
    keys = ["snapshot_date", "station_no", "venue_id"]
    result = pd.concat(frames, ignore_index=True)
    for column in ("station_no", "venue_id", "venue_name", "bike_snapshot_month"):
        result[column] = result[column].astype("string")
    return result.sort_values(keys, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", required=True, type=int)
    parser.add_argument("--events", required=True, type=Path, help="OA-23041 행사 CSV")
    parser.add_argument(
        "--stations", required=True, type=Path, help="대여소 기준판 CSV"
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--radius-m", type=float, default=800, help="후보 최대 반경(m)")
    args = parser.parse_args()
    if not 1900 <= args.year <= 2200:
        parser.error("--year는 1900~2200 범위로 지정하세요.")
    if not math.isfinite(args.radius_m) or args.radius_m <= 0:
        parser.error("--radius-m은 유한한 양수여야 합니다.")
    output = args.output_dir / str(args.year)
    filenames = ("event_schedule.parquet", "station_event_venues.parquet")
    if output.exists():
        if all((output / name).is_file() for name in filenames):
            print(f"이미 저장됨: {output}")
            return
        parser.exit(
            1, f"오류: {output}에 일부 파일만 있습니다. 다른 출력 경로를 지정하세요.\n"
        )
    try:
        schedule, venues = normalize_events(args.events, args.year)
        mapping = map_stations(args.stations, venues, args.year, args.radius_m)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        # 두 Parquet이 모두 완성된 다음 같은 Drive 폴더 안에서 연도 폴더로 이름을 바꿉니다.
        with TemporaryDirectory(dir=args.output_dir, prefix=".event-map-") as temp:
            pending = Path(temp) / "complete"
            pending.mkdir()
            for name, frame in zip(filenames, (schedule, mapping), strict=True):
                frame.to_parquet(pending / name, index=False, compression="zstd")
            pending.rename(output)
        print(
            f"저장: {output} (행사 일정 {len(schedule):,}행, 거리 매핑 {len(mapping):,}행)"
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"오류: {exc}\n")


if __name__ == "__main__":
    main()
