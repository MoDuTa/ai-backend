"""따릉이 대여소와 주변 버스 정류장·지하철역을 연도별로 매핑합니다.

실행 예시
    python -m ai_backend.preprocessing.station_transit_map --year 2025
        --stations STATION_CSV --transit-root TRANSIT_DIR --output-dir OUTPUT_DIR

연도별 Parquet에는 해당 연도 1월 1일과 좌표 기준판이 바뀐 날짜의 매핑을 담습니다.
조회할 때는 대상 날짜 이하의 최신 snapshot_date를 먼저 고른 뒤 대여소를 연결합니다.
"""

import argparse
import math
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from ai_backend.preprocessing.output_lock import output_lock

EARTH_RADIUS_M = 6_371_008.8
BUS_PREFIX = "bus/stops/location/"
SUBWAY_PREFIXES = ("subway/stations/versions/", "subway/stations/metro/")
BUS_CSV_COLUMNS = {
    "STDR_DE": "basis_date",
    "NODE_ID": "transit_id",
    "STTN_NM": "transit_name",
    "CRDNT_X": "longitude",
    "CRDNT_Y": "latitude",
}
BUS_EXCEL_COLUMNS = {
    "NODE_ID": "transit_id",
    "정류소명": "transit_name",
    "X좌표": "longitude",
    "Y좌표": "latitude",
}
SUBWAY_COLUMNS = {
    "고유역번호(외부역코드)": "transit_id",
    "역명": "transit_name",
    "호선": "transit_line",
    "경도": "longitude",
    "위도": "latitude",
}
MAP_KEY = ["snapshot_date", "station_no", "transit_type", "transit_id"]


@dataclass
class Snapshot:
    basis_date: date
    available_from: date
    published_on: date | None
    points: pd.DataFrame


def read_csv(path: Path) -> pd.DataFrame:
    """문자열로 읽어 정류장·역 코드의 선행 0을 보존합니다."""
    try:
        return pd.read_csv(path, dtype="string", encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(path, dtype="string", encoding="cp949")


def select_columns(
    frame: pd.DataFrame, columns: dict[str, str], path: Path
) -> pd.DataFrame:
    frame = frame.rename(columns=lambda value: value.strip().lstrip("\ufeff"))
    missing = columns.keys() - set(frame.columns)
    if missing:
        raise ValueError(f"{path}: 필수 열 누락 {', '.join(sorted(missing))}")
    return frame[list(columns)].rename(columns=columns)


def parse_date(value: str | None) -> date | None:
    if pd.isna(value) or not str(value).strip():
        return None
    return date.fromisoformat(str(value).strip().rstrip(".").replace(".", "-"))


def clean_points(frame: pd.DataFrame, key: str, source: str) -> pd.DataFrame:
    """경위도를 검증하고 같은 ID·좌표의 중복 레코드를 한 건으로 줄입니다."""
    frame = frame.copy()
    frame[key] = frame[key].str.strip().str.replace(r"(?<=\d)\.0+$", "", regex=True)
    if key == "station_no":
        frame[key] = frame[key].str.lstrip("0")
    frame["latitude"] = pd.to_numeric(frame["latitude"], errors="coerce")
    frame["longitude"] = pd.to_numeric(frame["longitude"], errors="coerce")
    valid = (
        frame[key].fillna("").ne("")
        & frame["latitude"].between(33, 39).fillna(False)
        & frame["longitude"].between(124, 132).fillna(False)
    )
    skipped = int((~valid).sum())
    if skipped:
        print(f"유효한 ID·경위도가 없어 {skipped}행 제외 [{source}]", flush=True)
    return frame.loc[valid].drop_duplicates([key, "latitude", "longitude"])


def bike_snapshots(path: Path, last_day: date) -> list[Snapshot]:
    frame = read_csv(path)
    snapshots = []
    for month, rows in frame.groupby("snapshot_month"):
        basis = date.fromisoformat(f"{month}-01")
        # 대여소 기준판은 게시일 다음 날부터 쓸 수 있다고 봅니다.
        published = parse_date(rows["portal_modified_date"].max())
        if published is None:
            raise ValueError(f"{path}: {month} 대여소 기준판 게시일이 없습니다.")
        available = max(basis, published + timedelta(days=1))
        if available <= last_day:
            points = clean_points(rows, "station_no", str(month))
            if points["station_no"].duplicated().any():
                raise ValueError(f"{path}: {month} 기준판에 서로 다른 동일 대여소 좌표")
            snapshots.append(Snapshot(basis, available, published, points))
    return snapshots


def transit_snapshots(
    root: Path, last_day: date, historical_backfill: bool
) -> dict[str, list[Snapshot]]:
    manifest = read_csv(root / "metadata" / "수집_목록.csv")
    snapshots: dict[str, list[Snapshot]] = {"bus": [], "subway": []}
    for _, entry in manifest.iterrows():
        relative = entry["저장경로"]
        if pd.isna(relative):
            continue
        is_bus = relative.startswith(BUS_PREFIX)
        if not is_bus and not relative.startswith(SUBWAY_PREFIXES):
            continue
        if "/schema/" in relative or "/versions/2021/" in relative:
            # 2021 표제본의 실제 첨부는 2023년 수정판이므로 2022년에 소급하지 않습니다.
            continue
        published = parse_date(entry["게시일"])
        if not historical_backfill and (published is None or published >= last_day):
            continue
        kind = "bus" if is_bus else "subway"
        path = root / relative
        historical_bus = is_bus and path.suffix.lower() == ".csv"
        if historical_bus:
            # 연간 CSV에는 여러 과거 월초 기준판이 들어 있습니다.
            if int(path.parent.name) > last_day.year:
                continue
            frame = select_columns(read_csv(path), BUS_CSV_COLUMNS, path)
            dated_frames = frame.groupby("basis_date")
        else:
            basis = parse_date(entry["수록기간"])
            if basis is None or basis > last_day:
                continue
            if is_bus and basis == date(2024, 8, 12):
                # 이 배포본은 100행만 있어 서울 전체 정류장 기준판으로 쓸 수 없습니다.
                continue
            frame = (
                select_columns(
                    pd.read_excel(path, dtype="string"), BUS_EXCEL_COLUMNS, path
                )
                if is_bus
                else select_columns(read_csv(path), SUBWAY_COLUMNS, path)
            )
            dated_frames = [(basis.isoformat(), frame)]

        for basis_text, rows in dated_frames:
            basis = date.fromisoformat(str(basis_text))
            available = basis
            # 기본 모드는 당시 게시가 확인된 버전만 씁니다.
            # 소급 모드에서는 연간 버스 CSV의 월초 기준일을 사용합니다.
            if published and (not historical_backfill or not historical_bus):
                available = max(basis, published + timedelta(days=1))
            if available > last_day:
                continue
            points = clean_points(rows, "transit_id", str(path))
            if points.empty:
                raise ValueError(f"{path}: {basis} 버전에 유효한 교통 좌표가 없습니다.")
            snapshots[kind].append(Snapshot(basis, available, published, points))
    return snapshots


def latest_snapshot(snapshots: list[Snapshot], day: date) -> Snapshot | None:
    """날짜에 사용 가능한 기준판 전체를 고릅니다. 같은 기준일에는 게시가 확인된 판을 우선합니다."""
    eligible = (snapshot for snapshot in snapshots if snapshot.available_from <= day)
    return max(
        eligible,
        key=lambda item: (item.basis_date, item.published_on or date.min),
        default=None,
    )


def nearby_point_indices(
    origins: pd.DataFrame, targets: pd.DataFrame, radius_m: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """반경 내 출발점·대상점 행 번호와 두 점의 직선거리(m)를 반환합니다."""
    if origins.empty or targets.empty:
        return np.empty(0, dtype=int), np.empty(0, dtype=int), np.empty(0, dtype=float)
    coordinates = ["latitude", "longitude"]
    origin_coords = np.radians(origins[coordinates].to_numpy(float))
    target_coords = np.radians(targets[coordinates].to_numpy(float))
    tree = BallTree(target_coords, metric="haversine")
    indices, distances = tree.query_radius(
        origin_coords, radius_m / EARTH_RADIUS_M, return_distance=True
    )
    counts = np.fromiter((len(matches) for matches in indices), dtype=int)
    return (
        np.repeat(np.arange(len(origins)), counts),
        np.concatenate(indices),
        np.concatenate(distances) * EARTH_RADIUS_M,
    )


def match_points(
    bikes: Snapshot, transit: Snapshot, day: date, kind: str, radius_m: float
) -> pd.DataFrame:
    """BallTree로 반경 내 후보만 찾고, 같은 ID에 좌표가 여러 개면 최단 거리만 남깁니다."""
    bike_indices, transit_indices, distances_m = nearby_point_indices(
        bikes.points, transit.points, radius_m
    )
    columns = ["transit_id", "transit_name"]
    if kind == "subway":
        columns.append("transit_line")
    result = transit.points.iloc[transit_indices][columns].reset_index(drop=True)
    result["station_no"] = bikes.points["station_no"].to_numpy()[bike_indices]
    result["distance_m"] = distances_m
    result["snapshot_date"] = day
    result["transit_type"] = kind
    result["bike_snapshot_month"] = bikes.basis_date.strftime("%Y-%m")
    result["transit_snapshot_date"] = transit.basis_date
    result["transit_published_on"] = transit.published_on
    return result.sort_values("distance_m", kind="stable").drop_duplicates(MAP_KEY)


def build_map(
    year: int,
    bike_path: Path,
    transit_root: Path,
    radius_m: float,
    historical_backfill: bool,
) -> pd.DataFrame:
    first_day, last_day = date(year, 1, 1), date(year, 12, 31)
    bikes = bike_snapshots(bike_path, last_day)
    transit = transit_snapshots(transit_root, last_day, historical_backfill)
    # 1월 1일에는 전년도 최신판을 이어받고, 이후 좌표 기준판이 바뀔 때만 다시 계산합니다.
    all_snapshots = bikes + transit["bus"] + transit["subway"]
    days = {first_day} | {
        item.available_from
        for item in all_snapshots
        if first_day <= item.available_from <= last_day
    }
    parts, missing = [], {"bus": [], "subway": []}
    for day in sorted(days):
        bike_snapshot = latest_snapshot(bikes, day)
        for kind, snapshots in transit.items():
            transit_snapshot = latest_snapshot(snapshots, day)
            if bike_snapshot is None or transit_snapshot is None:
                missing[kind].append(str(day))
                continue
            matches = match_points(bike_snapshot, transit_snapshot, day, kind, radius_m)
            if matches.empty:
                # The new snapshot still replaces the old links for this mode.
                matches = matches.reindex([0])
                matches["snapshot_date"] = day
                matches["transit_type"] = kind
            parts.append(matches)
    for kind, dates in missing.items():
        if dates:
            print(f"{kind} 기준판 미확보: {', '.join(dates)}", flush=True)
    if not parts:
        raise ValueError(f"{year}년에 사용할 수 있는 대여소·교통 기준판이 없습니다.")
    result = pd.concat(parts, ignore_index=True)
    result = result.reindex(
        columns=[
            *MAP_KEY,
            "distance_m",
            "transit_name",
            "transit_line",
            "bike_snapshot_month",
            "transit_snapshot_date",
            "transit_published_on",
        ]
    )
    for column in ("snapshot_date", "transit_snapshot_date", "transit_published_on"):
        result[column] = pd.to_datetime(result[column])
    for column in (
        "station_no",
        "transit_type",
        "transit_id",
        "transit_name",
        "transit_line",
        "bike_snapshot_month",
    ):
        result[column] = result[column].astype("string")
    if result.duplicated(MAP_KEY).any():
        raise ValueError("동일 기준일·대여소·교통수단·대상 ID가 중복됐습니다.")
    result["candidate_radius_m"] = radius_m
    return result.sort_values(MAP_KEY, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument(
        "--stations", type=Path, required=True, help="대여소 기준판 CSV"
    )
    parser.add_argument(
        "--transit-root", type=Path, required=True, help="raw/transit/seoul 폴더"
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="연도별 Parquet 저장 폴더"
    )
    parser.add_argument(
        "--radius-m", type=float, default=800, help="후보 최대 반경(m), 기본 800"
    )
    parser.add_argument("--overwrite", action="store_true", help="해당 연도 파일 교체")
    parser.add_argument(
        "--historical-backfill",
        action="store_true",
        help="나중에 게시된 월초 버스 좌표와 게시일 미확인 지하철 기준판의 소급 사용 허용",
    )
    args = parser.parse_args()
    if not 1 <= args.year <= 9999:
        parser.error("--year는 1~9999로 입력하세요.")
    if not math.isfinite(args.radius_m) or args.radius_m <= 0:
        parser.error("--radius-m은 유한한 양수여야 합니다.")

    output = args.output_dir / f"{args.year:04d}.parquet"
    lock = output.with_suffix(".lock")
    try:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        # 같은 출력 폴더에서는 연도 하나를 동시에 게시하지 못하게 합니다.
        with output_lock(lock):
            if output.exists() and not args.overwrite:
                print(f"이미 저장됨: {output} (--overwrite를 주면 교체)", flush=True)
                return
            result = build_map(
                args.year,
                args.stations,
                args.transit_root,
                args.radius_m,
                args.historical_backfill,
            )
            with NamedTemporaryFile(
                dir=args.output_dir, suffix=".tmp", delete=False
            ) as file:
                pending = Path(file.name)
            try:
                result.to_parquet(pending, index=False, compression="zstd")
                pending.replace(output)
            finally:
                pending.unlink(missing_ok=True)
            print(f"저장: {output} ({len(result):,}행)", flush=True)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"오류: {exc}\n")


if __name__ == "__main__":
    main()
