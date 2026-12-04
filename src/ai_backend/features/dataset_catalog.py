"""List project datasets and read one preview record from a selected file."""

import calendar
import csv
import gzip
import io
import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from zipfile import ZipFile

import pyarrow.parquet as pq
from openpyxl import load_workbook

from ai_backend.preprocessing.inventory_hourly import (
    SOURCE_COLUMNS as INVENTORY_COLUMNS,
)
from ai_backend.preprocessing.station_event_map import input_events, iso_day

STATION_SNAPSHOTS = "processed/bike/seoul/station/station_weather_grid_snapshots.csv"
WEATHER_FILES = (
    "processed/weather/observation_hourly/weather_observations_{year}.csv.gz"
)
PRECIPITATION_FILES = (
    "processed/weather/precipitation_type_hourly/precipitation_type_{year}.csv.gz"
)
HOLIDAY_FILES = "raw/calendar/holiday/{year}.json"
RENTAL_COUNTS = "processed/bike/seoul/rental_10min"
NEARBY_TRANSIT = "processed/bike/seoul/features/station_transit_hourly"
STATION_EVENTS = "processed/bike/seoul/features/station_events"
MONTH_PATTERN = re.compile(r"20\d\d-(0[1-9]|1[0-2])")
FEATURE_LABELS = {
    "holidays": "공휴일",
    "weather": "격자 날씨 실황",
    "precipitation": "강수형태",
    "bus": "주변 버스 승하차",
    "subway": "주변 지하철 승하차",
    "events": "주변 문화행사",
}
DEFAULT_FEATURES = ("holidays", "weather", "precipitation")


@dataclass(frozen=True)
class Source:
    name: str
    kind: str
    pattern: str
    description: str
    coverage: str = ""


@dataclass(frozen=True)
class CatalogEntry:
    name: str
    kind: str
    description: str
    period: str
    files: tuple[Path, ...]


SOURCES = (
    Source(
        "대여·반납 이력",
        "원본",
        "raw/bike/seoul/rental_history/*/*",
        "자전거 대여 한 건과 실제 반납 시각·대여소를 담는 서울시 원본입니다.",
    ),
    Source(
        "시간별 재고 원본",
        "원본",
        "raw/bike/seoul/inventory_hourly/*/*.zip",
        "서울시가 분기별로 공개한 대여소별 정각 재고입니다.",
    ),
    Source(
        "대여소 기본정보",
        "원본",
        "raw/bike/seoul/station/*",
        "기준월별 대여소 위치, 설치 시기와 거치대 정보입니다.",
    ),
    Source(
        "공휴일",
        "원본",
        HOLIDAY_FILES.format(year="*"),
        "일자별 공휴일 이름과 대체공휴일 정보를 담습니다.",
    ),
    Source(
        "서울시 문화행사 원본",
        "원본",
        "raw/event/seoul/history/*.csv",
        "행사명, 종류, 개최 기간, 장소, 위치와 시간 안내를 담습니다. 목록의 기간은 행사 시작일 기준입니다.",
        "event-start",
    ),
    Source(
        "버스 시간 승하차 원본",
        "원본",
        "raw/transit/seoul/bus/ridership/tdata_archive/*/*.zip",
        "날짜별·시간대별 버스 정류장 승차·하차 원본입니다.",
    ),
    Source(
        "지하철 시간 승하차 원본",
        "원본",
        "raw/transit/seoul/subway/ridership/hourly/*/*.csv",
        "날짜별·시간대별 지하철역 승차·하차 원본입니다.",
        "annual",
    ),
    Source(
        "격자 날씨 실황 원본",
        "원본",
        "raw/weather/observation/*/*.zip",
        "기상청에서 내려받은 격자별 기상 요소의 원본입니다.",
        "weather-folders",
    ),
    Source(
        "격자 강수형태 원본",
        "원본",
        "raw/weather/precipitation_type/*/*.zip",
        "행정동 대표 격자의 시간별 강수형태 원본입니다.",
        "weather-folders",
    ),
    Source(
        "10분 대여·반납 집계",
        "정제",
        f"{RENTAL_COUNTS}/*.parquet",
        "따릉이 대여소와 10분 시작 시각별로 기록된 대여·반납 건수를 집계한 자료입니다.",
    ),
    Source(
        "정각 실측 재고",
        "정제",
        "processed/bike/seoul/inventory/*.parquet",
        "대여소별 정각 실측 재고입니다. 관측이 없는 시간은 행이 비어 있을 수 있습니다.",
    ),
    Source(
        "대여소·기상 격자 기준판",
        "정제",
        STATION_SNAPSHOTS,
        "공개 기준일별 대여소를 기상청 격자 좌표에 연결합니다.",
        "publication",
    ),
    Source(
        "격자별 시간 날씨 실황",
        "정제",
        WEATHER_FILES.format(year="*"),
        "격자·시간별 기온, 1시간 강수량, 상대습도, 풍속입니다.",
    ),
    Source(
        "격자별 강수형태",
        "정제",
        PRECIPITATION_FILES.format(year="*"),
        "격자·시간별로 비·눈 등 강수형태의 기상청 코드를 담습니다.",
    ),
    Source(
        "문화행사 일정",
        "정제",
        f"{STATION_EVENTS}/*/event_schedule.parquet",
        "행사 종류와 개최 기간을 담습니다. 확인 가능한 시작·종료 시각이 포함됩니다.",
    ),
    Source(
        "대여소·행사장 매핑",
        "정제",
        f"{STATION_EVENTS}/*/station_event_venues.parquet",
        "행사장과 주변 따릉이 대여소의 거리, 매핑 기준일을 담습니다.",
    ),
    Source(
        "시설별 시간 승하차",
        "정제",
        "processed/bike/seoul/features/transit_hourly/*.parquet",
        "버스 정류장과 지하철역의 시간별 승차·하차 건수입니다.",
    ),
    Source(
        "대여소·교통시설 매핑",
        "정제",
        "processed/bike/seoul/features/station_transit_map/*.parquet",
        "대여소를 주변 버스 정류장과 지하철역에 거리 기준으로 연결합니다.",
    ),
    Source(
        "대여소 주변 시간 승하차",
        "정제",
        f"{NEARBY_TRANSIT}/*.parquet",
        "따릉이 대여소 주변 버스·지하철 시설의 승차·하차 합계입니다.",
    ),
)


def file_period(path: Path) -> tuple[date, date] | None:
    name = path.name
    quarter = re.search(r"(20\d\d)년도[_\s]+([1-4])분기", name)
    if quarter:
        year, month = int(quarter[1]), int(quarter[2]) * 3
        return date(year, month - 2, 1), date(
            year, month, calendar.monthrange(year, month)[1]
        )
    month_match = re.search(r"(?<!\d)(20\d\d)[-_](0[1-9]|1[0-2])(?=\D|$)", name)
    if month_match:
        year, month = map(int, month_match.groups())
        return date(year, month, 1), date(
            year, month, calendar.monthrange(year, month)[1]
        )
    snapshot = re.search(r"(?<!\d)\(?(\d{2})\.(\d{1,2})월", name)
    if snapshot:
        year, month = 2000 + int(snapshot[1]), int(snapshot[2])
        last = date(year, month, calendar.monthrange(year, month)[1])
        return last, last
    if weekly := re.search(r"(20\d\d)\.(\d{2})\.(\d{2})-(\d{2})\.(\d{2})", name):
        year, start_month, start_day, end_month, end_day = map(int, weekly.groups())
        return (
            date(year, start_month, start_day),
            date(year + (end_month < start_month), end_month, end_day),
        )
    if compact := re.search(r"(?<!\d)(20\d\d)(0[1-9]|1[0-2])(?:\d{2})?(?=\D|$)", name):
        year, month = map(int, compact.groups())
        return date(year, month, 1), date(
            year, month, calendar.monthrange(year, month)[1]
        )
    if re.fullmatch(r"20\d\d", path.parent.name):
        year = int(path.parent.name)
        if local_month := re.search(rf"_{year % 100:02d}(0[1-9]|1[0-2])\.csv$", name):
            month = int(local_month[1])
            return date(year, month, 1), date(
                year, month, calendar.monthrange(year, month)[1]
            )
    year_match = re.search(r"(?<!\d)(20\d\d)(?!\d)", name)
    if year_match or re.fullmatch(r"20\d\d", path.parent.name):
        year = int(year_match[1] if year_match else path.parent.name)
        return date(year, 1, 1), date(year, 12, 31)
    return None


def _source_entry(root: Path, source: Source) -> CatalogEntry:
    files = tuple(
        sorted(
            path
            for path in root.glob(source.pattern)
            if path.is_file()
            and path.suffix.lower()
            in {".zip", ".csv", ".parquet", ".xlsx", ".json", ".gz"}
        )
    )
    period_label = "기간 확인 불가" if files else "파일 없음"
    try:
        if source.coverage == "publication" and files:
            with files[0].open(encoding="utf-8-sig", newline="") as stream:
                days = {
                    date.fromisoformat(row["portal_modified_date"])
                    for row in csv.DictReader(stream)
                }
                periods = [(day, day) for day in days]
        elif source.coverage == "event-start":
            periods = [
                (day, day)
                for path in files
                for row in input_events(path)
                if (day := iso_day(row["시작일"]))
            ]
        elif source.coverage in {"annual", "weather-folders"}:
            years = {
                int(path.parent.name)
                for path in files
                if re.fullmatch(r"20\d\d", path.parent.name)
            }
            if years and source.coverage == "weather-folders":
                period_label = f"{min(years)}년 ~ {max(years)}년 (폴더 기준)"
                periods = []
            else:
                periods = [(date(year, 1, 1), date(year, 12, 31)) for year in years]
        else:
            periods = [
                period for path in files if (period := file_period(path)) is not None
            ]
    except (OSError, ValueError, KeyError, csv.Error):
        periods = []
    if periods:
        period_label = (
            f"{min(start for start, _ in periods)} ~ {max(end for _, end in periods)}"
        )
    return CatalogEntry(
        source.name, source.kind, source.description, period_label, files
    )


def output_months(output_dir: Path) -> dict[str, tuple[Path, Path]]:
    months = {}
    for folder in sorted(output_dir.glob("20??-??")):
        features = folder / "features.parquet"
        targets = folder / "targets.parquet"
        if (
            MONTH_PATTERN.fullmatch(folder.name)
            and features.is_file()
            and targets.is_file()
        ):
            months[folder.name] = (features, targets)
    return months


def feature_profile(features: tuple[str, ...]) -> str:
    return "features-" + (
        "-".join(key for key in FEATURE_LABELS if key in features) or "base"
    )


def profile_label(profile: str) -> str:
    if profile == "legacy":
        return "기존 기본 학습셋"
    keys = profile.removeprefix("features-").split("-")
    return (
        " + ".join(FEATURE_LABELS[key] for key in keys if key in FEATURE_LABELS)
        or "기본 피처"
    )


def output_profiles(output_dir: Path) -> dict[str, dict[str, tuple[Path, Path]]]:
    profiles = {}
    if months := output_months(output_dir):
        profiles["legacy"] = months
    for folder in sorted(output_dir.glob("features-*")):
        if months := output_months(folder):
            profiles[folder.name] = months
    return profiles


def list_datasets(drive_root: Path | None, output_dir: Path) -> list[CatalogEntry]:
    entries = []
    if drive_root is not None:
        if not drive_root.is_dir():
            raise FileNotFoundError(f"Drive 폴더를 찾을 수 없습니다. {drive_root}")
        entries.extend(_source_entry(drive_root, source) for source in SOURCES)
    for profile, months in output_profiles(output_dir).items():
        title = profile_label(profile)
        for month, (features, targets) in months.items():
            first, last = file_period(Path(f"{month}.parquet"))
            suffix = f" · {title}" if profile != "legacy" else ""
            entries.extend(
                (
                    CatalogEntry(
                        f"{month} 학습 피처{suffix}",
                        "학습",
                        f"대여소 × 10분 예측 시각 단위입니다. 피처 조합 · {title}",
                        f"{first} ~ {last}",
                        (features,),
                    ),
                    CatalogEntry(
                        f"{month} 학습 정답{suffix}",
                        "학습",
                        "두 30분 구간의 기록 기반 대여·반납량입니다. 피처 키로 붙입니다.",
                        f"{first} ~ {last}",
                        (targets,),
                    ),
                )
            )
    return entries


def holiday_items(path: Path) -> list[dict]:
    content = json.loads(path.read_text(encoding="utf-8-sig"))
    response = content.get("response", {})
    if response.get("header", {}).get("resultCode", "00") != "00":
        raise ValueError(f"공휴일 원본에 조회 오류가 기록돼 있습니다. {path.name}")
    items = response.get("body", {}).get("items") or {}
    rows = items.get("item", [])
    return [rows] if isinstance(rows, dict) else rows


def _csv_preview(read_bytes, *, inventory: bool = False) -> dict:
    # 텍스트의 앞부분만 읽고 서울시 파일에서 사용되는 두 인코딩을 처리합니다.
    raw = read_bytes(128 * 1024)
    for encoding in ("utf-8-sig", "cp949"):
        try:
            # 마지막 문자가 읽기 한계에서 잘렸을 수 있어 마지막 줄은 제외합니다.
            sample = (
                raw[: raw.rfind(b"\n") + 1]
                if raw.endswith(b"\n") or len(raw) == 128 * 1024
                else raw
            )
            text = sample.decode(
                encoding, errors="replace" if encoding == "cp949" else "strict"
            )
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("CSV 문자 인코딩을 읽을 수 없습니다.")
    records = csv.reader(io.StringIO(text, newline=""))
    headers = next(records, [])
    if (
        inventory
        and len(headers) == len(INVENTORY_COLUMNS)
        and re.fullmatch(r"\d{4}-\d{2}-\d{2}", headers[0])
    ):
        return dict(zip(INVENTORY_COLUMNS, headers))
    values = next((record for record in records if record), [])
    if (
        len(headers) == 5
        and headers[0].lstrip().startswith("format: day(UTC)")
        and values
    ):
        location = re.search(r"location:(\d+_\d+)", headers[-1])
        fields = ["day(UTC)", "hour(UTC)", "value", "day(KST)", "hour(KST)"]
        row = dict(zip(fields, (value.strip() for value in values)))
        if location:
            row["격자(nx_ny)"] = location[1]
        return row
    return dict(zip(headers, values))


def preview_row(path: Path) -> tuple[str, dict]:
    """읽어 온 데이터 파일 안의 한 행과 실제 출처를 반환합니다."""
    source = path.name
    match path.suffix.lower():
        case ".parquet":
            batch = next(pq.ParquetFile(path).iter_batches(batch_size=1), None)
            row = {} if batch is None else batch.to_pylist()[0]
        case ".csv" | ".gz":
            opener = gzip.open if path.suffix.lower() == ".gz" else Path.open
            with opener(path, "rb") as stream:
                row = _csv_preview(stream.read)
        case ".zip":
            with ZipFile(path, metadata_encoding="cp949") as archive:
                csv_member = next(
                    (
                        entry
                        for entry in archive.namelist()
                        if entry.lower().endswith(".csv")
                        and not entry.startswith("__MACOSX/")
                    ),
                    None,
                )
                if csv_member is None:
                    raise ValueError("ZIP에 미리 볼 CSV가 없습니다.")
                with archive.open(csv_member) as stream:
                    row = _csv_preview(
                        stream.read, inventory="inventory_hourly" in path.parts
                    )
                source = f"{source} / {csv_member}"
        case ".json":
            row = next(iter(holiday_items(path)), {})
        case ".xlsx":
            workbook = load_workbook(path, read_only=True, data_only=True)
            try:
                rows = workbook.active.values
                headers = next(
                    (
                        cells
                        for cells in rows
                        if any("대여소" in str(cell) for cell in cells)
                    ),
                    (),
                )
                values = next(
                    (cells for cells in rows if cells[0] not in (None, "")), ()
                )
                row = {
                    str(header).replace("\n", " "): value
                    for header, value in zip(headers, values)
                    if header is not None
                }
            finally:
                workbook.close()
        case _:
            raise ValueError(f"미리보기 형식이 지원되지 않습니다. {path.suffix}")
    return source, row
