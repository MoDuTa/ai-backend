"""Build month-specific station foot traffic profiles from Seoul S-DoT data."""

import argparse
import json
import math
import re
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException

from ai_backend.features.data_versions import checksum, file_versions
from ai_backend.features.registry import (
    SDOT_FEATURE_FILE,
    SDOT_HISTORY_DAYS,
    SOURCES,
    STATION_SNAPSHOTS,
)
from ai_backend.preprocessing.output_lock import output_lock
from ai_backend.preprocessing.station_transit_map import (
    bike_snapshots,
    latest_snapshot,
    nearby_point_indices,
)
from ai_backend.storage.inputs import (
    comparable_key,
    comparable_sources,
    input_key,
    input_path,
)

RELEASE_LAG_DAYS = 8
DEFAULT_RADIUS_M = 500
SDOT_PENDING = ".sdot.pending"
OBSERVATION_COLUMNS = ["시리얼", "측정시간", "방문자수", "등록일"]
WEEK = re.compile(
    r"S-DoT_WALK_(20\d{2})\.(\d{2})\.(\d{2})-(\d{2})\.(\d{2})\.csv", re.IGNORECASE
)


def snapshot_date(path: Path) -> date | None:
    stamp = re.search(r"_(\d{2})(\d{2})(\d{2})$", path.stem)
    return date(2000 + int(stamp[1]), int(stamp[2]), int(stamp[3])) if stamp else None


def choose_locations(
    drive: Path, first: date, path: Path | None, published: date | None
) -> tuple[Path, date]:
    if path is not None:
        stamp = published or snapshot_date(path)
        if stamp is None or stamp >= first:
            raise ValueError(
                "대상 월 시작 전에 공개된 센서 위치 기준판과 공개일이 필요합니다."
            )
        return path, stamp
    choices = [
        (stamp, item)
        for item in drive.glob(input_key(drive, SOURCES["sdot_locations"].pattern).as_posix())
        if (stamp := snapshot_date(item)) is not None and stamp < first
    ]
    if not choices:
        raise ValueError("대상 월 시작 전에 공개된 S-DoT 위치 기준판이 없습니다.")
    stamp, path = max(choices)
    return path, stamp


def sensor_id(values: pd.Series) -> pd.Series:
    return (
        values.astype("string")
        .str.strip()
        .str.replace(r"(?<=\d)\.0+$", "", regex=True)
        .str.lstrip("0")
    )


def read_locations(path: Path) -> pd.DataFrame:
    required = {"방문자 센서코드": "sensor_id", "위도": "latitude", "경도": "longitude"}
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        table = None
        for sheet in workbook:
            rows = sheet.values
            for headers in rows:
                if required.keys() <= set(headers):
                    table = pd.DataFrame(rows, columns=list(headers))[
                        list(required)
                    ].rename(columns=required)
                    break
            if table is not None:
                break
    finally:
        workbook.close()
    if table is None:
        raise ValueError(f"{path.name}: S-DoT 센서코드와 경위도를 찾지 못했습니다.")
    table["sensor_id"] = sensor_id(table["sensor_id"])
    for column in ("latitude", "longitude"):
        table[column] = pd.to_numeric(table[column], errors="coerce")
    table = table.loc[
        table["sensor_id"].str.fullmatch(r"[1-9][0-9]*", na=False)
        & table["latitude"].between(37, 38)
        & table["longitude"].between(126, 128)
    ].drop_duplicates()
    if table.empty or table["sensor_id"].duplicated().any():
        raise ValueError(
            f"{path.name}: 유효한 센서 좌표가 없거나 센서코드의 좌표가 충돌합니다."
        )
    return table


def available_weeks(
    drive: Path, earliest: date, cutoff: date, release_lag: int
) -> list[Path]:
    paths = []
    for path in sorted(drive.glob(input_key(drive, SOURCES["sdot_measurements"].pattern).as_posix())):
        match = WEEK.fullmatch(path.name)
        if match is None:
            continue
        year, first_month, first_day, last_month, last_day = map(int, match.groups())
        start = date(year, first_month, first_day)
        end = date(year + (last_month < first_month), last_month, last_day)
        if end < start:
            raise ValueError(f"{path.name}: 주간 파일의 기간이 잘못됐습니다.")
        if end >= earliest and end + timedelta(days=release_lag) < cutoff:
            paths.append(path)
    return paths


def read_counts(path: Path, earliest: date, cutoff: date) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "cp949"):
        try:
            frame = pd.read_csv(
                path, encoding=encoding, usecols=OBSERVATION_COLUMNS, dtype="string"
            )
            break
        except UnicodeDecodeError:
            if encoding == "cp949":
                raise
        except ValueError as exc:
            raise ValueError(
                f"{path.name}: S-DoT 관측 CSV 열을 확인할 수 없습니다."
            ) from exc
    ids = sensor_id(frame["시리얼"])
    times = pd.to_datetime(
        frame["측정시간"].str.replace("_", " ", regex=False),
        format="%Y-%m-%d %H:%M:%S",
        errors="coerce",
    )
    registered = pd.to_datetime(
        frame["등록일"], format="%Y-%m-%d %H:%M:%S", errors="coerce"
    )
    visitors = pd.to_numeric(frame["방문자수"], errors="coerce")
    valid = (
        ids.str.fullmatch(r"[1-9][0-9]*", na=False)
        & times.ge(pd.Timestamp(earliest))
        & times.lt(pd.Timestamp(cutoff))
        & registered.ge(times)
        & registered.lt(pd.Timestamp(cutoff))
        & visitors.ge(0)
        & visitors.mod(1).eq(0)
    )
    return pd.DataFrame(
        {
            "sensor_id": ids[valid],
            "observed": times[valid],
            "registered": registered[valid],
            "visitors": visitors[valid].astype("int64"),
        }
    )


def sensor_profiles(paths: list[Path], earliest: date, cutoff: date) -> pd.DataFrame:
    if not paths:
        raise ValueError(
            "월 시작 전에 공개된 것으로 볼 수 있는 S-DoT 주간 CSV가 없습니다."
        )
    records = pd.concat(
        [read_counts(path, earliest, cutoff) for path in paths], ignore_index=True
    )
    records["bucket"] = records["observed"].dt.floor("10min")
    ranking = ["sensor_id", "bucket", "observed", "registered"]
    # 동일 시각의 상충하는 집계는 제외하고 구간당 마지막 유효 관측만 남깁니다.
    records = records.drop_duplicates().drop_duplicates(ranking, keep=False)
    records = records.sort_values(ranking).drop_duplicates(ranking[:2], keep="last")
    if records.empty:
        raise ValueError("검증 기간에 사용 가능한 S-DoT 관측이 없습니다.")
    records["weekday"] = records["bucket"].dt.day_of_week + 1
    records["slot_10min"] = (
        records["bucket"].dt.hour * 6 + records["bucket"].dt.minute // 10
    )
    return (
        records.groupby(["sensor_id", "weekday", "slot_10min"])["visitors"]
        .agg(sdot_avg_visitors="mean", sdot_observation_count="size")
        .reset_index()
    )


def station_profiles(
    station_file: Path,
    sensors: pd.DataFrame,
    profiles: pd.DataFrame,
    first: date,
    end: date,
    radius: float,
) -> pd.DataFrame:
    snapshots = bike_snapshots(station_file, end - timedelta(days=1))
    carry = latest_snapshot(snapshots, first)
    parts = []
    for snapshot in snapshots:
        if snapshot is not carry and snapshot.available_from <= first:
            continue
        bikes, nearby, distance = nearby_point_indices(snapshot.points, sensors, radius)
        if not len(bikes):
            continue
        mapping = (
            pd.DataFrame(
                {
                    "station_no": snapshot.points["station_no"].to_numpy()[bikes],
                    "sensor_id": sensors["sensor_id"].to_numpy()[nearby],
                    "distance_m": distance,
                }
            )
            .sort_values(["distance_m", "sensor_id"])
            .drop_duplicates("station_no")
        )
        mapping["snapshot_month"] = snapshot.basis_date.strftime("%Y-%m")
        mapping["available_on"] = pd.Timestamp(snapshot.available_from)
        parts.append(mapping.merge(profiles, on="sensor_id"))
    if not parts or all(part.empty for part in parts):
        raise ValueError("검증된 S-DoT 관측이 연결된 따릉이 대여소가 없습니다.")
    return pd.concat(parts, ignore_index=True)


def observation_sources(
    drive: Path, first: date, stamp: date, release_lag: int
) -> tuple[date, tuple[Path, ...]]:
    earliest = max(first - timedelta(days=SDOT_HISTORY_DAYS), stamp + timedelta(days=1))
    return earliest, (
        input_path(drive, STATION_SNAPSHOTS),
        *available_weeks(drive, earliest, first, release_lag),
    )


def source_checksums(drive: Path, paths: tuple[Path, ...]) -> dict[str, str]:
    return {
        path.relative_to(drive).as_posix(): checksum(path)
        for path in paths
        if path.is_relative_to(drive)
    }


def refresh_foot_traffic(
    drive: Path, month: str, output_dir: Path, *, prepare_missing: bool
) -> bool:
    """재사용 가능한 산출물과 원본을 확인하고, 필요하면 월 결과를 복구합니다."""
    destination = output_dir / month
    features = destination / "features.parquet"
    try:
        metadata = json.loads(
            (destination / "manifest.json").read_text(encoding="utf-8")
        )
    except (FileNotFoundError, ValueError):
        metadata = {}
    if not isinstance(metadata, dict):
        metadata = {}
    release_lag = metadata.get("weekly_release_lag_days", RELEASE_LAG_DAYS)
    if type(release_lag) is not int or release_lag < 0:
        release_lag = RELEASE_LAG_DAYS
    radius = metadata.get("radius_m", DEFAULT_RADIUS_M)
    if not isinstance(radius, (int, float)) or not math.isfinite(radius) or radius <= 0:
        radius = DEFAULT_RADIUS_M
    first = date.fromisoformat(f"{month}-01")
    location_file = published = None
    try:
        publication_date = date.fromisoformat(metadata.get("location_publication_date"))
    except (TypeError, ValueError):
        publication_date = None
    external = metadata.get("external_location_file")
    external_recovery = (
        f"{month} S-DoT에 사용한 외부 센서 위치 파일과 공개일을 "
        "--locations-file, --locations-published로 지정해 --refresh로 다시 정제하세요."
    )
    if external:
        if publication_date is None or publication_date >= first:
            raise ValueError(external_recovery)
        stamp = publication_date
    else:
        name = metadata.get("locations_override")
        if (
            isinstance(name, str)
            and name.strip()
            and publication_date is not None
            and publication_date < first
        ):
            # 명시한 기준판도 주별 관측 파일과 같은 이전 규칙과 경로 검증을 거친다.
            location_file = input_path(drive, name)
            published = publication_date
        selected, stamp = choose_locations(drive, first, location_file, published)
    earliest, paths = observation_sources(drive, first, stamp, release_lag)
    sources = paths if external else (selected, *paths)
    if (
        metadata.get("month") == month
        and metadata.get("history_start") == earliest.isoformat()
        and metadata.get("history_end_exclusive") == first.isoformat()
        and metadata.get("location_publication_date") == stamp.isoformat()
        and ("locations_override" not in metadata or location_file is not None)
        and stamp < first
        and features.is_file()
        and not (destination / SDOT_PENDING).exists()
        and metadata.get("source_checksums")
        and metadata.get("features_sha256") == checksum(features)
    ):
        versions = file_versions(sources)
        current = source_checksums(drive, sources)
        if (
            file_versions(sources) == versions
            and isinstance(metadata["source_checksums"], dict)
            and comparable_sources(current) == comparable_sources(metadata["source_checksums"])
        ):
            return False
    if external:
        raise ValueError(external_recovery)
    if not prepare_missing:
        raise ValueError(f"{month} S-DoT 산출물이 불완전하거나 원본이 바뀌었습니다.")
    build_foot_traffic(
        drive,
        month,
        output_dir,
        locations=location_file,
        published=published,
        radius=radius,
        release_lag=release_lag,
        refresh=True,
    )
    return True


def build_foot_traffic(
    drive: Path,
    month: str,
    output_dir: Path,
    *,
    locations: Path | None = None,
    published: date | None = None,
    radius: float = DEFAULT_RADIUS_M,
    release_lag: int = RELEASE_LAG_DAYS,
    refresh: bool = False,
) -> Path:
    first = date.fromisoformat(f"{month}-01")
    end = (first + timedelta(days=32)).replace(day=1)
    if not math.isfinite(radius) or radius <= 0 or release_lag < 0:
        raise ValueError("센서 검색 반경은 양수, 공개 시차는 0일 이상이어야 합니다.")
    location_file, stamp = choose_locations(drive, first, locations, published)
    earliest, (station_file, *paths) = observation_sources(
        drive, first, stamp, release_lag
    )
    destination = output_dir / month
    if destination.exists() and not refresh:
        raise FileExistsError(f"이미 생성된 S-DoT 월입니다. {destination}")
    sources = (location_file, station_file, *paths)
    versions = file_versions(sources)
    # 원본을 기존 위치로 복구하면 구버전도 같은 키로 기준판과 체크섬을 읽어야 한다.
    actual = source_checksums(drive, sources)
    checksums = comparable_sources(actual)
    moved = {comparable_key(name): name for name in actual if comparable_key(name) != name}
    features = station_profiles(
        station_file,
        read_locations(location_file),
        sensor_profiles(paths, earliest, first),
        first,
        end,
        radius,
    )
    metadata = {
        "month": month,
        "history_start": earliest.isoformat(),
        "history_end_exclusive": first.isoformat(),
        "weekly_release_lag_days": release_lag,
        "location_publication_date": stamp.isoformat(),
        "radius_m": radius,
        "station_count": int(features["station_no"].nunique()),
        "sensor_count": int(features["sensor_id"].nunique()),
        "rows": len(features),
        "sources": list(checksums),
        "source_checksums": checksums,
        **({"source_locations": moved} if moved else {}),
    }
    if not location_file.is_relative_to(drive):
        metadata["external_location_file"] = location_file.name
    elif locations is not None:
        metadata["locations_override"] = comparable_key(location_file.relative_to(drive).as_posix())
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir, prefix=".sdot-") as temp:
        pending = Path(temp)
        features.to_parquet(
            pending / "features.parquet", index=False, compression="zstd"
        )
        metadata["features_sha256"] = checksum(pending / "features.parquet")
        (pending / "manifest.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        with output_lock(output_dir / f".sdot-{month}.lock"):
            if file_versions(sources) != versions:
                raise ValueError("S-DoT 정제 중 원본이 변경됐습니다. 다시 실행하세요.")
            if destination.is_symlink():
                raise ValueError(
                    f"S-DoT 정제 결과가 심볼릭 링크를 가리킵니다. {destination}"
                )
            if not destination.exists():
                pending.rename(destination)
            elif refresh:
                marker = destination / SDOT_PENDING
                marker.touch()
                for name in ("features.parquet", "manifest.json"):
                    (pending / name).replace(destination / name)
                marker.unlink()
            else:
                raise FileExistsError(f"이미 생성된 S-DoT 월입니다. {destination}")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", required=True, type=Path)
    parser.add_argument("--month", required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--locations-file", type=Path)
    parser.add_argument("--locations-published", type=date.fromisoformat)
    parser.add_argument("--radius-m", type=float, default=DEFAULT_RADIUS_M)
    parser.add_argument("--release-lag-days", type=int, default=RELEASE_LAG_DAYS)
    parser.add_argument(
        "--refresh", action="store_true", help="기존 월 정제 결과 복구·갱신"
    )
    args = parser.parse_args()
    if args.locations_published and not args.locations_file:
        parser.error("--locations-published는 --locations-file과 함께 지정하세요.")
    output = args.output_dir or (input_path(args.drive_root, SDOT_FEATURE_FILE)).parent.parent
    try:
        result = build_foot_traffic(
            args.drive_root,
            args.month,
            output,
            locations=args.locations_file,
            published=args.locations_published,
            radius=args.radius_m,
            release_lag=args.release_lag_days,
            refresh=args.refresh,
        )
    except (OSError, ValueError, InvalidFileException) as exc:
        parser.exit(1, f"오류: {exc}\n")
    print(result)


if __name__ == "__main__":
    main()
