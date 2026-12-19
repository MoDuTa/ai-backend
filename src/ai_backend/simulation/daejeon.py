"""대전 타슈의 전월 대여소와 건별 운행 원본을 지도·엔진 공통 입력으로 읽는다."""

import json
from datetime import date, timedelta
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pandas as pd
import pyarrow.parquet as pq

from ai_backend.core.paths import DAEJEON, RegionPaths
from ai_backend.duckdb_config import duckdb_memory_limit
from ai_backend.features.data_versions import checksum
from ai_backend.preprocessing import tashu_10min
from ai_backend.preprocessing.daejeon_srtm import STATIONS
from ai_backend.preprocessing.daejeon_stations import check_ids, validate_coordinates
from ai_backend.preprocessing.publication import PENDING
from ai_backend.preprocessing.station_transit_map import Snapshot
from ai_backend.storage.filesystem import FileStore

from . import DAY, EPOCH

IDENTITY = Path("processed/bike/station_identity_v1/station_identity.parquet")


def _manifest(folder: Path) -> dict:
    if (folder / PENDING).exists():
        raise ValueError("타슈 정제본을 게시 중입니다. 완료 후 다시 확인하세요.")
    info = json.loads((folder / "manifest.json").read_text("utf-8"))
    if info.get("region") != DAEJEON:
        raise ValueError("타슈 자료의 지역이 다릅니다.")
    return info


def _table(path: Path, digest: str) -> pd.DataFrame:
    content = path.read_bytes()
    if sha256(content).hexdigest() != digest:
        raise ValueError(f"타슈 입력 체크섬 불일치 · {path.name}")
    return pd.read_parquet(BytesIO(content))


def monthly_counts(drive: Path, day: date) -> pd.DataFrame:
    area = FileStore(RegionPaths(drive, DAEJEON).area)
    folder = area.child("processed/bike/rental_10min")
    month = day.strftime("%Y-%m")
    info = _manifest(folder)
    return _table(
        area.checked(folder / f"{month}.parquet"), info["outputs"][month]["sha256"]
    )


def stations(drive: Path, day: date) -> tuple[Snapshot, pd.DataFrame]:
    """위치는 전월 자료만 사용한다. 당월 내부 ID는 번호 재사용을 거르는 검수에만 쓴다."""
    area = FileStore(RegionPaths(drive, DAEJEON).area)
    locations = area.child(STATIONS)
    links = area.child(IDENTITY)
    info = _manifest(locations.parent.parent)
    version = _manifest(links.parent)
    digest = info["outputs"]["monthly/monthly.parquet"]["sha256"]
    if version["source_sha256"] != digest:
        raise ValueError("타슈 대여소와 내부 ID의 기준판이 다릅니다.")
    frame = _table(locations, digest)
    ids = _table(links, version["outputs"][links.name]["sha256"])
    month = pd.Period(day, freq="M")
    prior = str(month - 1)
    points = frame.loc[
        frame.snapshot_month.eq(prior)
        & frame.has_location
        & ~frame.excluded_from_trips
        & ~frame.station_no.isin(tashu_10min.INTERNAL)
    ].copy()
    if points.empty:
        raise ValueError(f"{day}에 사용할 타슈 전월 기준판({prior})이 없습니다.")
    check_ids(points, ["station_no"])
    validate_coordinates(points)
    if not points.month_end_exclusive_kst.eq(month.start_time).all():
        raise ValueError("타슈 전월 기준판의 적용일을 확인하세요.")

    def identity(key):
        rows = ids.loc[ids.snapshot_month.eq(key)]
        check_ids(rows, ["station_no"])
        if (
            rows.model_station_id.isna().any()
            or rows.model_station_id.duplicated().any()
        ):
            raise ValueError("타슈 내부 ID가 누락되었거나 중복되었습니다.")
        return rows.set_index("station_no").model_station_id

    before, now = identity(prior), identity(str(month))
    if not points.station_no.isin(before.index).all():
        raise ValueError("타슈 전월 대여소의 내부 ID가 없습니다.")
    common = before.index.intersection(now.index)
    changed = common[before.loc[common].ne(now.loc[common])]
    points = points.loc[~points.station_no.isin(changed)].copy()
    if points.empty:
        raise ValueError("번호 변경 검수 후 재생할 타슈 대여소가 없습니다.")
    points["station_name"] = points.station_name.fillna(points.station_no)
    snapshot = Snapshot(
        (month - 1).start_time.date(), month.start_time.date(), None, points
    )
    return snapshot, points.set_index("station_no")


def _cache_month(archive, record, month, digest, cache, verified):
    # 원본 판본·수정 시각이 달라지면 다시 읽는다. 월별 CSV 하나씩만 메모리에 올린다.
    stat = archive.stat()
    signature = (
        digest,
        record["member"],
        stat.st_size,
        stat.st_mtime_ns,
        sorted(tashu_10min.INTERNAL),
    )
    key = sha256(repr(signature).encode()).hexdigest()[:24]
    output = FileStore(cache).child(f"tashu-v1-{month}-{key}.parquet")
    if output.is_file():
        return output
    if archive not in verified:
        if checksum(archive) != digest:
            raise ValueError(f"{month} 타슈 운행 원본 체크섬 불일치")
        verified.add(archive)
    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache) as tmp:
        staged = Path(tmp) / "trips.parquet"
        with duckdb.connect(
            config={
                "threads": 1,
                "memory_limit": duckdb_memory_limit(),
                "temp_directory": tmp,
            }
        ) as db:
            rows, internal, *_ = tashu_10min.load_trips(
                db, archive, record["member"], month
            )
            if (rows, internal) != (record["rows"], record["internal_trips"]):
                raise ValueError(f"{month} 타슈 원본과 10분 실적의 건수 불일치")
            # 출발 월과 원본 행 순서로 중복 운행도 고유하게 유지한다. 자정 이후 반납은 자르지 않는다.
            db.sql(
                """
                WITH numbered AS (SELECT row_number() OVER () AS n, * FROM trips)
                SELECT ? + n AS id, epoch_ms(t1) // 1000 AS "start",
                       epoch_ms(t2) // 1000 AS "end", origin, dest AS destination
                FROM numbered WHERE NOT internal AND isfinite(t2) AND t2 >= t1
                    AND regexp_full_match(origin, 'ST[0-9]+')
                    AND regexp_full_match(dest, 'ST[0-9]+')
            """,
                params=[int(month.replace("-", "")) << 32],
            ).write_parquet(str(staged))
        if archive.stat().st_mtime_ns != stat.st_mtime_ns:
            raise ValueError("읽는 동안 타슈 운행 원본이 변경되었습니다.")
        staged.replace(output)
    return output


def daily_trips(drive: Path, day: date, cache: Path, *, months=None) -> pd.DataFrame:
    """해당 일자 대여와 자정 현재 운행 중인 건을 대여 월 기준으로 한 번씩만 읽는다."""
    area = FileStore(RegionPaths(drive, DAEJEON).area)
    report = _manifest(area.child("processed/bike/rental_10min"))
    if report["excluded_if_either_station"] != tashu_10min.INTERNAL:
        raise ValueError("타슈 내부 대여소 제외 기준 불일치")
    current = day.strftime("%Y-%m")
    records = report["sources"]
    if current not in records:
        raise ValueError(f"{current} 타슈 대여 이력이 없습니다.")
    first, last = report["range"]
    if set(records) != set(pd.period_range(first, last, freq="M").astype(str)):
        raise ValueError("타슈 대여 이력 명세에 누락된 월이 있습니다.")
    sources, _ = tashu_10min.select_sources(area.child("raw/bike/rental_history"))
    start = (day - EPOCH).days * DAY
    frames = []
    verified = set()
    # 반납 월별 건수가 있는 명세를 이용해 여러 달에 걸친 운행도 빠뜨리지 않는다.
    for month, record in sorted(records.items()):
        if month > current or (
            month < current and max(record["by_event_month"], default="") < current
        ):
            continue
        if month not in sources:
            raise ValueError(f"{month} 타슈 ZIP이 없습니다.")
        _, archive, member = sources[month]
        area.checked(archive)
        if (archive.name, member) != (record["archive"], record["member"]):
            raise ValueError(f"{month} 타슈 ZIP과 10분 집계의 판본이 다릅니다.")
        path = _cache_month(
            archive,
            record,
            month,
            report["archive_sha256"][archive.name],
            cache,
            verified,
        )
        if months is not None and months.setdefault(month, path) != path:
            raise ValueError("타슈 비교에 사용한 운행 원본이 변경되었습니다.")
        frames.append(
            pq.read_table(
                path, filters=[("start", "<", start + DAY), ("end", ">=", start)]
            ).to_pandas()
        )
    trips = pd.concat(frames, ignore_index=True)
    if trips.id.duplicated().any():
        raise ValueError("타슈 운행 ID가 중복되었습니다.")
    if not trips.start.ge(start).any():
        raise ValueError(
            f"{day} 타슈 당일 대여 기록이 없습니다. 수집 공백을 확인하세요."
        )
    gaps = report.get("citywide_no_rentals_12h_kst_half_open", [])
    if any(
        pd.Timestamp(a) < pd.Timestamp(day + timedelta(days=1))
        and pd.Timestamp(b) > pd.Timestamp(day)
        for a, b in gaps
    ):
        trips.attrs["warning"] = "일부 시간대에 도시 전체 대여 기록이 없습니다."
    return trips
