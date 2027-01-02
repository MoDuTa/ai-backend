"""대전 타슈의 전월 대여소와 건별 운행 원본을 지도·엔진 공통 입력으로 읽는다."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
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
from ai_backend.preprocessing import tashu_10min
from ai_backend.preprocessing.daejeon_srtm import STATIONS
from ai_backend.preprocessing.daejeon_stations import check_ids, validate_coordinates
from ai_backend.preprocessing.publication import PENDING
from ai_backend.preprocessing.station_transit_map import Snapshot
from ai_backend.simulation.archive_batch import replace_cache, verified_archive
from ai_backend.storage.filesystem import FileStore

from . import DAY, EPOCH, MissingTripMonth

IDENTITY = Path("processed/bike/station_identity_v1/station_identity.parquet")
# 사건의 유효성·변환 규칙이나 Parquet 열이 바뀌면 올린다.
EVENT_CACHE_VERSION = 3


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


@contextmanager
def rental_publication(drive: Path) -> Iterator[dict]:
    """건별 운행과 10분 실적을 같은 명세로 읽고, 읽는 도중 재게시되면 결과를 버린다."""
    area = FileStore(RegionPaths(drive, DAEJEON).area)
    folder = area.child("processed/bike/rental_10min")
    publication = _manifest(folder)
    yield publication
    # 건수가 같은 정정이나 게시 도중에는 개별 파일의 체크섬만으로 판별할 수 없다.
    if _manifest(folder) != publication:
        raise ValueError("타슈 대여 이력 게시 판본이 변경되었습니다. 다시 실행하세요.")


def monthly_counts(
    drive: Path, day: date, *, publication: dict | None = None
) -> pd.DataFrame:
    area = FileStore(RegionPaths(drive, DAEJEON).area)
    folder = area.child("processed/bike/rental_10min")
    month = day.strftime("%Y-%m")
    info = publication if publication is not None else _manifest(folder)
    return _table(
        area.checked(folder / f"{month}.parquet"), info["outputs"][month]["sha256"]
    )


@dataclass
class TashuSnapshot(Snapshot):
    # 선택한 위치와 내부 ID가 같은 (월, 대여소 번호) 쌍만 보관한다.
    station_months: pd.MultiIndex
    model_ids: dict[str, str]

    def linked_trips(self, trips: pd.DataFrame) -> pd.Series:
        """타슈 원본의 KST 초를 기준으로 출발과 반납 지점을 독립적으로 대조한다."""

        def matches(stamp, station):
            month = pd.to_datetime(trips[stamp], unit="s").dt.strftime("%Y-%m")
            keys = pd.MultiIndex.from_arrays([month, trips[station]])
            return keys.isin(self.station_months)

        return pd.Series(
            matches("start", "origin") & matches("end", "destination"),
            index=trips.index,
        )


def stations(
    drive: Path, day: date, *, snapshot_day: date | None = None
) -> tuple[TashuSnapshot, pd.DataFrame]:
    """선택한 기준일의 전월 위치를 사용하고, 번호 재사용은 실제 운행 월에 대조한다."""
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
    trip_month = pd.Period(day, freq="M")
    month = pd.Period(snapshot_day or day, freq="M")
    if month > trip_month:
        raise ValueError("타슈 운행 월 이후의 기준판은 사용할 수 없습니다.")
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

    check_ids(ids, ["snapshot_month", "station_no"])
    if (
        ids.model_station_id.isna().any()
        or ids.duplicated(["snapshot_month", "model_station_id"]).any()
    ):
        raise ValueError("타슈 내부 ID가 누락되었거나 중복되었습니다.")

    def identity(key):
        rows = ids.loc[ids.snapshot_month.eq(key)]
        if rows.empty:
            raise ValueError(f"{key} 타슈 대여소의 내부 ID가 없습니다.")
        return rows.set_index("station_no").model_station_id

    before, now = identity(prior), identity(str(trip_month))
    if not points.station_no.isin(before.index).all():
        raise ValueError("타슈 전월 대여소의 내부 ID가 없습니다.")
    common = before.index.intersection(now.index)
    same = common[before.loc[common].eq(now.loc[common])]
    # 과거 기준판을 명시하면 운행 월과 동일한 지점임을 확인한 번호만 허용한다.
    eligible = (
        same if month != trip_month else same.union(before.index.difference(common))
    )
    points = points.loc[points.station_no.isin(eligible)].copy()
    if points.empty:
        raise ValueError("번호 변경 검수 후 재생할 타슈 대여소가 없습니다.")
    points["station_name"] = points.station_name.fillna(points.station_no)
    # 번호가 같아도 월별 내부 ID가 다르거나 확인할 수 없으면 운행에 연결하지 않는다.
    selected = before.loc[points.station_no]
    matched = ids.model_station_id.eq(ids.station_no.map(selected))
    snapshot = TashuSnapshot(
        (month - 1).start_time.date(),
        month.start_time.date(),
        None,
        points,
        pd.MultiIndex.from_frame(ids.loc[matched, ["snapshot_month", "station_no"]]),
        selected.to_dict(),
    )
    return snapshot, points.set_index("station_no")


def _cached_events(output: Path, metadata: Path, source: dict) -> bytes | None:
    """검증한 바이트를 그대로 읽어 검사와 재생 사이의 파일 교체를 피한다."""
    try:
        saved = json.loads(metadata.read_text("utf-8"))
        if not isinstance(saved, dict):
            return None
        expected = saved.pop("sha256", None)
        if saved != source or not expected:
            return None
        content = output.read_bytes()
    except (FileNotFoundError, ValueError):
        return None
    if expected != sha256(content).hexdigest():
        return None
    return content


def _cache_month(archive, record, month, digest, cache, verified):
    # 여러 달이 같은 ZIP에 있으면 하루를 읽는 동안 한 번만 검증한다.
    stat = archive.stat()
    identity = (archive, digest, stat.st_size, stat.st_mtime_ns)
    if identity not in verified:
        local = verified_archive(archive, digest, month)
        verified[identity] = local, tashu_10min.archive_members(local)
    local, members = verified[identity]
    member = members.get(month)
    if not member or member != record.get("member"):
        raise ValueError(f"{month} 타슈 ZIP과 10분 집계의 판본이 다릅니다.")

    source = {
        "version": EVENT_CACHE_VERSION,
        "month": month,
        "archive": archive.name,
        "archive_sha256": digest,
        "member": record["member"],
        "rows": record["rows"],
        "internal_trips": record["internal_trips"],
        "excluded_stations": sorted(tashu_10min.INTERNAL),
    }
    key = sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()[:24]
    store = FileStore(cache)
    output = store.child(f"tashu-v{EVENT_CACHE_VERSION}-{month}-{key}.parquet")
    metadata = store.checked(output.with_suffix(".json"))
    content = _cached_events(output, metadata, source)
    if content is not None:
        if archive.stat().st_mtime_ns != stat.st_mtime_ns:
            raise ValueError("읽는 동안 타슈 운행 원본이 변경되었습니다.")
        return output, content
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
                db, local, record["member"], month
            )
            if (rows, internal) != (record["rows"], record["internal_trips"]):
                raise ValueError(f"{month} 타슈 원본과 10분 실적의 건수 불일치")
            # 출발 월과 원본 행 순서로 중복 운행도 고유하게 유지한다. 자정 이후 반납은 자르지 않는다.
            db.sql(
                """
                WITH numbered AS (SELECT row_number() OVER () AS n, * FROM trips)
                SELECT ? + n AS id, epoch_ms(t1) // 1000 AS "start",
                       CASE WHEN valid_return THEN epoch_ms(t2) // 1000 END AS "end",
                       CASE WHEN valid_rental THEN origin END AS origin,
                       CASE WHEN valid_return THEN dest END AS destination
                FROM numbered WHERE valid_rental OR valid_return
            """,
                params=[int(month.replace("-", "")) << 32],
            ).write_parquet(str(staged))
        if archive.stat().st_mtime_ns != stat.st_mtime_ns:
            raise ValueError("읽는 동안 타슈 운행 원본이 변경되었습니다.")
        content = staged.read_bytes()
        staged_meta = staged.with_suffix(".json")
        staged_meta.write_text(
            json.dumps(
                {**source, "sha256": sha256(content).hexdigest()}, ensure_ascii=False
            ),
            encoding="utf-8",
        )
        # 명세는 마지막에 게시한다. 중단돼 두 파일이 맞지 않으면 다음 조회에서 복구한다.
        replace_cache(staged, output)
        replace_cache(staged_meta, metadata)
    return output, content


def daily_events(
    drive: Path, day: date, cache: Path, *, months=None, publication: dict | None = None
) -> pd.DataFrame:
    """10분 집계 대조용으로 한쪽 사건만 유효한 운행도 보존한다."""
    area = FileStore(RegionPaths(drive, DAEJEON).area)
    report = (
        publication
        if publication is not None
        else _manifest(area.child("processed/bike/rental_10min"))
    )
    if report["excluded_if_either_station"] != tashu_10min.INTERNAL:
        raise ValueError("타슈 내부 대여소 제외 기준 불일치")
    current = day.strftime("%Y-%m")
    records = report["sources"]
    first, last = report["range"]
    if set(records) != set(pd.period_range(first, last, freq="M").astype(str)):
        raise ValueError("타슈 대여 이력 명세에 누락된 월이 있습니다.")
    if current not in records:
        raise MissingTripMonth(f"{current} 타슈 대여 이력이 없습니다.")
    # 최신 공개본 선택은 정제할 때만 한다. 아직 게시되지 않은 정정 ZIP은 열지 않는다.
    raw = area.child("raw/bike/rental_history")
    archives = {path.name: path for path in raw.glob("*타슈*.zip")}
    start = (day - EPOCH).days * DAY
    frames = []
    verified = {}
    # 반납 월별 건수가 있는 명세를 이용해 여러 달에 걸친 운행도 빠뜨리지 않는다.
    for month, record in sorted(records.items()):
        if month > current or (
            month < current and max(record["by_event_month"], default="") < current
        ):
            continue
        archive = archives.get(record.get("archive"))
        if archive is None or not area.checked(archive).is_file():
            raise ValueError(f"{month} 게시 명세에 지정된 타슈 ZIP이 없습니다.")
        digest = report.get("archive_sha256", {}).get(archive.name)
        if not digest:
            raise ValueError(f"{month} 타슈 운행 원본 체크섬이 없습니다.")
        path, content = _cache_month(
            archive,
            record,
            month,
            digest,
            cache,
            verified,
        )
        if months is not None and months.setdefault(month, path) != path:
            raise ValueError("타슈 비교에 사용한 운행 원본이 변경되었습니다.")
        frames.append(
            pq.read_table(
                BytesIO(content),
                filters=[
                    [("start", ">=", start), ("start", "<", start + DAY)],
                    [("start", "<", start), ("end", ">=", start)],
                ],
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


def complete_trips(events: pd.DataFrame) -> pd.DataFrame:
    """지도와 엔진에는 출발·도착 양쪽이 유효한 운행만 전달한다."""
    return events.dropna(subset=["origin", "destination"]).astype({"end": "int64"})


def daily_trips(
    drive: Path, day: date, cache: Path, *, months=None, publication: dict | None = None
) -> pd.DataFrame:
    trips = complete_trips(
        daily_events(drive, day, cache, months=months, publication=publication)
    )
    if not trips.start.ge((day - EPOCH).days * DAY).any():
        raise ValueError(
            f"{day} 타슈 당일 완전한 운행 기록이 없습니다. 수집 공백을 확인하세요."
        )
    return trips
