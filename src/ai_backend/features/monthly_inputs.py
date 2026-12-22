"""Find source files that contain usable input for a selected prediction month."""

import json
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from functools import partial
from pathlib import Path

import duckdb
import pyarrow.parquet as pq

from ai_backend.duckdb_config import monthly_input_connection
from ai_backend.features.custom_features import (
    CustomFeature,
    check_schema,
    has_values,
    load_custom_features,
)
from ai_backend.features.data_versions import checksum
from ai_backend.features.dataset_catalog import (
    MONTH_PATTERN,
    holiday_items,
)
from ai_backend.features.profile_versions import PRESSURE_FALLBACK
from ai_backend.features.regions import DAEJEON, SEOUL
from ai_backend.features.registry import (
    DAEJEON_LABELS,
    DAEJEON_REQUIRED,
    FEATURE_LABELS,
    HOLIDAY_FILES,
    NEARBY_TRANSIT,
    NEIGHBOR_GROUPS,
    PRECIPITATION_FILES,
    PRESSURE_FILES,
    RECENT_GROUPS,
    RECENT_USAGE,
    RENTAL_COUNTS,
    RENTAL_PROFILE,
    RENTAL_PROFILE_GROUPS,
    REQUIRED_LABELS,
    SDOT_FEATURE_FILE,
    SOURCES,
    STATION_CAPACITY,
    STATION_EVENTS,
    STATION_SNAPSHOTS,
    TARGET_EVIDENCE_FILES,
    WEATHER_FILES,
)
from ai_backend.preprocessing.publication import PENDING
from ai_backend.preprocessing.recent_usage import recent_metadata
from ai_backend.preprocessing.rental_profile import (
    history_files,
    profile_inputs,
    profile_metadata,
)
from ai_backend.preprocessing.rental_profile_pf import HISTORY_DAYS as PF_HISTORY_DAYS
from ai_backend.preprocessing.sdot import SDOT_PENDING
from ai_backend.preprocessing.seoul_srtm import RAW as SRTM_RAW
from ai_backend.preprocessing.transit_ridership_hourly import pending_publication
from ai_backend.storage.inputs import comparable_sources, input_path
from ai_backend.training.prediction_horizons import DEFAULT_HORIZON, PredictionHorizon

TRANSIT_HISTORY_DAYS = 56
WEATHER_LAG_MINUTES = 60
# 첫 예측의 관측값이 빠졌다면 전월 22시까지 필요하다. 공개 시차 자체는 그대로다.
WEATHER_LOOKBACK_MINUTES = WEATHER_LAG_MINUTES + 60

# 실시간 수신 기록이 없는 과거 ASOS에도 격자 실황과 같은 지연을 가정한다.
# 월초 00:00~00:50에는 전월 23시가 필요하고, 말일 23시는 다음 달부터 쓴다.
PRESSURE_RELEASE = {
    "station_id": 108,
    "policy": "hourly_lag",
    "fallback": PRESSURE_FALLBACK,
    "lag_minutes": WEATHER_LAG_MINUTES,
}
DAEJEON_PRESSURE_RELEASE = {
    "station_id": 133, "policy": "hourly_lag", "lag_minutes": WEATHER_LAG_MINUTES
}
DAEJEON_WEATHER_VERSION = "observation_hourly_filled_v1"


def pressure_sql(station_id: int) -> str:
    # 서울만 직전 시간의 관측으로 누락을 보완한다.
    lookback = WEATHER_LOOKBACK_MINUTES if station_id == PRESSURE_RELEASE["station_id"] else WEATHER_LAG_MINUTES
    return f"""
SELECT observed_at_kst, sea_level_pressure_hpa
FROM read_parquet(?)
WHERE station_id = {station_id}
  AND observed_at_kst >= ?::DATE - INTERVAL '{lookback} minutes'
  AND observed_at_kst < ?::DATE - INTERVAL '{WEATHER_LAG_MINUTES} minutes'
  AND date_trunc('hour', observed_at_kst) = observed_at_kst
  AND pressure_status IN ('normal', 'unflagged')
  AND sea_level_pressure_hpa BETWEEN 900 AND 1100
"""


PRESSURE_SQL = pressure_sql(PRESSURE_RELEASE["station_id"])


# 교통·행사 매핑과 같이 기준월과 게시 다음 날 중 늦은 날부터 적용합니다.
def station_query(*, coordinates: bool = False) -> str:
    extra = ", latitude, longitude" if coordinates else ""
    return f"""
WITH stations AS (
    SELECT snapshot_month, try_cast(portal_modified_date AS DATE) AS published_on,
           ltrim(trim(station_no), '0') AS station_no, nx, ny{extra}
    FROM read_csv(?, header=true, all_varchar=true)
), snapshot_dates AS (
    SELECT snapshot_month,
           greatest(try_strptime(snapshot_month, '%Y-%m')::DATE,
                    max(published_on) + 1) AS available_on
    FROM stations GROUP BY snapshot_month
    HAVING max(published_on) IS NOT NULL AND try_strptime(snapshot_month, '%Y-%m') IS NOT NULL
), snapshots AS (
    -- 늦게 공개된 과거 기준판이 현재 기준판의 적용일을 바꾸지 않도록 합니다.
    SELECT available_on, snapshot_month FROM snapshot_dates
    QUALIFY snapshot_month = max(snapshot_month) OVER (
        ORDER BY available_on RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    )
)
"""


STATION_SNAPSHOTS_SQL = station_query()
ACTIVE_SNAPSHOTS = """
, active AS (
    SELECT DISTINCT snapshot_month, available_on
    FROM range(?::DATE, ?::DATE, INTERVAL '1 day') AS dates(day)
    ASOF JOIN snapshots ON dates.day >= snapshots.available_on
)
"""
def active_stations_query(*, coordinates: bool = False) -> str:
    return (
        station_query(coordinates=coordinates)
        + ACTIVE_SNAPSHOTS
        + "SELECT 1 FROM active t JOIN stations s USING (snapshot_month) "
    )


ACTIVE_STATIONS = active_stations_query()
# 선택 가능 여부와 실제 생성에서 동일한 기준판과 게시일을 대조합니다.
CAPACITY_JOIN = """
LEFT JOIN read_csv(?, header=true, all_varchar=true) AS capacity
  ON capacity.snapshot_month=s.snapshot_month AND capacity.station_no=s.station_no
 AND capacity.portal_modified_date::DATE=s.published_on
"""
# 대여소가 이전해도 이전·다음 기준판의 고도를 가져오지 않는다.
# 누락된 대여소는 그대로 남기고 고도만 NULL로 둔다.
SRTM_JOIN = """
LEFT JOIN read_parquet(?) AS srtm
  ON srtm.snapshot_month=s.snapshot_month AND srtm.station_no=s.station_no
 AND srtm.available_from=t.available_on AND srtm.elevation_status='ok'
 AND abs(srtm.latitude - try_cast(s.latitude AS DOUBLE)) < 1e-8
 AND abs(srtm.longitude - try_cast(s.longitude AS DOUBLE)) < 1e-8
"""

RENTAL_AVAILABILITY_SQL = """
SELECT 1 WHERE EXISTS (
    SELECT station_no, rental_count, return_count FROM read_parquet(?)
    WHERE bucket_start_kst >= ? AND bucket_start_kst < ?
) OR ?
"""


@dataclass(frozen=True)
class MonthInputs:
    start: date
    end: date
    files: dict[str, tuple[Path, ...]]
    custom: dict[str, CustomFeature] = field(default_factory=dict)
    custom_errors: dict[str, str] = field(default_factory=dict)
    dependencies: dict[str, tuple[Path, ...]] = field(default_factory=dict)
    region: str = SEOUL
    extended_targets: bool = False
    unified_schema: dict | None = None

    @property
    def can_estimate_targets(self) -> bool:
        return (self.extended_targets or "estimate_base" in self.files) and "daejeon_estimates" not in self.custom_errors

    @property
    def required_labels(self) -> dict[str, str]:
        return DAEJEON_REQUIRED if self.region == DAEJEON else REQUIRED_LABELS

    @property
    def feature_labels(self) -> dict[str, str]:
        if self.region == DAEJEON:
            return DAEJEON_LABELS
        return FEATURE_LABELS | {key: recipe.label for key, recipe in self.custom.items()}

    @property
    def missing_required(self) -> tuple[str, ...]:
        return tuple(key for key in self.required_labels if key not in self.files)

    def select_features(
        self, requested: tuple[str, ...], *, legacy: bool = False, unified: bool = False
    ) -> tuple[str, ...]:
        """화면과 워크플로우가 같은 지역의 필수 입력과 피처 순서를 사용한다."""
        labels = self.feature_labels
        if unknown := set(requested) - labels.keys():
            raise ValueError(f"지원하지 않는 피처입니다. {', '.join(sorted(unknown))}")
        if self.missing_required:
            missing = ", ".join(
                self._missing_label(key, self.required_labels) for key in self.missing_required
            )
            raise ValueError(f"선택한 월의 필수 입력을 사용할 수 없습니다. {missing}")
        missing_features = [
            key for key in requested if key not in self.files
            and not (legacy and key == "precipitation")
        ]
        if missing_features and not unified:
            missing = ", ".join(self._missing_label(key, labels) for key in missing_features)
            raise ValueError(f"선택한 월에서 사용할 수 없는 피처입니다. {missing}")
        return tuple(key for key in labels if key in requested and key in self.files)

    def _missing_label(self, key: str, labels: dict[str, str]) -> str:
        reason = self.custom_errors.get(key)
        return f"{labels[key]} ({reason})" if reason else labels[key]

    def dataset_source_paths(
        self, features: tuple[str, ...], *, include_estimated_zeros: bool = False
    ) -> tuple[Path, ...]:
        keys = (*self.required_labels, "target_evidence", "station_identity", "prebuilt_release", *features)
        if include_estimated_zeros:
            if "rental_status" not in self.files:
                raise ValueError(self.custom_errors.get("rental_status", "10분 집계와 판정표를 확인하세요."))
            keys = (*keys, "rental_status")
        return tuple(
            dict.fromkeys(
                path
                for key in keys
                for path in (*self.files.get(key, ()), *self.dependencies.get(key, ()))
            )
        )


def matching_rows(
    db: duckdb.DuckDBPyConnection,
    files: tuple[Path, ...],
    query: str,
    *params: object, strict: bool = False,
) -> bool:
    if not files:
        return False
    try:
        return (
            db.execute(query, [[str(path) for path in files], *params]).fetchone()
            is not None
        )
    except duckdb.Error:
        if strict:
            raise
        return False


def read_sdot_manifest(path: Path, start: date) -> dict | None:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        if (
            record["month"] == start.isoformat()[:7]
            and record["history_end_exclusive"] == start.isoformat()
            and date.fromisoformat(record["location_publication_date"]) < start
        ):
            return record
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None


def neighbor_maps(
    db: duckdb.DuckDBPyConnection, root: Path, stations: Path, start: date, end: date, key: str, *, strict=False
) -> tuple[Path, ...]:
    """SD는 월중 교체되는 기준판도 포함한다. OD·DC는 적용 월을 고정한다."""
    pattern = SOURCES[f"station_neighbors_{key}"].pattern
    if key == "sd":
        snapshots = db.execute(
            STATION_SNAPSHOTS_SQL + ACTIVE_SNAPSHOTS
            + "SELECT DISTINCT snapshot_month FROM active ORDER BY snapshot_month",
            [str(stations), start, end],
        ).fetchall()
        paths = tuple(input_path(root, pattern.format(month=m)) for (m,) in snapshots)
    else:
        path = input_path(root, pattern.format(month=start.strftime("%Y-%m")))
        paths = (path, path.with_name("manifest.json")) if key == "dc" else (path,)
    if strict and key == "dc" and path.is_file() and not paths[-1].is_file():
        raise ValueError("서울 DC 매핑의 발행 기록이 없습니다.")
    if strict and key == "sd":
        return tuple(p for p in paths if p.is_file())
    return paths if all(p.is_file() for p in paths) else ()


def _check_sources(root, digests, info, paths):
    for path in paths:
        if path not in digests:
            digests[path] = checksum(path)
    actual = {p.relative_to(root).as_posix(): digests[p] for p in paths}
    if comparable_sources(info["sources"]) != comparable_sources(actual):
        raise ValueError("입력 버전 불일치")


def _existing(root: Path, *paths: str, strict=False) -> tuple[Path, ...]:
    if strict:
        for name in paths:
            path = input_path(root, name)
            if path.is_file() and (path.parent / PENDING).exists():
                raise ValueError(f"입력 게시 중 · {name}")
    return tuple(
        path
        for name in paths
        if (path := input_path(root, name)).is_file() and not (path.parent / PENDING).exists()
    )


def validate_status_sources(
    status_files: tuple[Path, ...], source_hashes: dict[str, str]
) -> None:
    source_hashes = comparable_sources(source_hashes)
    for path in status_files:
        info = json.loads(pq.read_metadata(path).metadata[b"rental_status"])
        if any(
            source_hashes.get(k) != v
            for k, v in comparable_sources(info["sources"]).items()
        ):
            raise ValueError(
                f"{path.stem} 0건 판정표와 입력 버전이 다릅니다. 다시 정제하세요."
            )


def find_seoul_targets(
    db: duckdb.DuckDBPyConnection,
    root: Path,
    start: date,
    end: date,
    *,
    horizon: PredictionHorizon,
    check_status: bool,
    allow_evidence: bool = True, strict: bool = False,
    digests: dict | None = None,
) -> MonthInputs:
    """정답을 다시 만들 때는 대여소 기준판·날씨 등 피처 입력을 조회하지 않는다."""
    month = start.strftime("%Y-%m")
    existing = partial(_existing, root, strict=strict)
    files, dependencies, custom_errors = {}, {}, {}
    if digests is None:
        digests = {}
    matches = partial(matching_rows, strict=strict)
    rentals = existing(f"{RENTAL_COUNTS}/{month}.parquet")
    evidence = existing(*TARGET_EVIDENCE_FILES) if allow_evidence else ()
    use_evidence = len(evidence) == len(TARGET_EVIDENCE_FILES)
    if strict and evidence and not use_evidence:
        raise ValueError("서울 운영·수집 근거 두 파일 중 일부가 누락됐습니다.")
    if use_evidence:
        files["target_evidence"] = evidence
    if matches(
        db,
        rentals,
        RENTAL_AVAILABILITY_SQL,
        start,
        end,
        use_evidence,
    ):
        # 근거가 있으면 다음 달에 필요한 시간대에 거래 행이 없어도 읽습니다.
        following = existing(f"{RENTAL_COUNTS}/{end.isoformat()[:7]}.parquet")
        if matches(
            db,
            following,
            RENTAL_AVAILABILITY_SQL,
            end,
            datetime.combine(end, time.min)
            + timedelta(minutes=horizon.next_month_minutes),
            use_evidence,
        ):
            rentals = (*rentals, *following)
        files["rentals"] = rentals
        if check_status:
            # 월말 정답에 필요한 다음 달 구간도 같은 판정 기준을 사용합니다.
            # 판정표가 없어도 기본 정답은 생성할 수 있습니다.
            status = tuple(
                input_path(root, SOURCES["rental_status"].pattern.format(month=p.stem))
                for p in rentals
            )
            from ai_backend.preprocessing.rental_status import status_inputs

            status_deps = []
            try:
                for path in status:
                    meta = pq.read_metadata(path)
                    info = json.loads((meta.metadata or {})[b"rental_status"])
                    if (
                        not meta.num_rows
                        or info["month"] != path.stem
                        or info["basis"] != "seoul_rental_status_v1"
                        or info["has_evidence"] is not use_evidence
                        or not isinstance(info["sources"], dict)
                    ):
                        raise ValueError
                    snap, _, _, trips, stocks, evidence_paths = status_inputs(
                        root, path.stem
                    )
                    deps = (snap, *trips, *stocks, *evidence_paths)
                    _check_sources(root, digests, info, deps)
                    status_deps.extend(deps)
            except (OSError, KeyError, ValueError, TypeError) as exc:
                if strict and not isinstance(exc, FileNotFoundError):
                    raise ValueError(f"{path.stem} 추정 0건 판정표 읽기 또는 판본 오류 · {exc}") from exc
                custom_errors["rental_status"] = (
                    f"{path.stem} 추정 0건 판정표가 없거나 기준 또는 입력 버전이 다릅니다. "
                    "rental_status 정제를 확인하세요."
                )
            else:
                files["rental_status"] = status
                dependencies["rental_status"] = tuple(dict.fromkeys(status_deps))
    return MonthInputs(
        start, end, files, custom_errors=custom_errors, dependencies=dependencies
    )


def find_month_inputs(
    root: Path, month: str, *, custom_keys: tuple[str, ...] | None = None, region: str = SEOUL,
    check_status: bool = True,
    horizon: PredictionHorizon = DEFAULT_HORIZON,
    target_mode: str | None = None, strict: bool = False,
) -> MonthInputs:
    if not MONTH_PATTERN.fullmatch(month):
        raise ValueError("월은 YYYY-MM 형식이어야 합니다.")
    start = date.fromisoformat(f"{month}-01")
    end = (start + timedelta(days=32)).replace(day=1)
    if region == DAEJEON:
        from ai_backend.features.daejeon_monthly import discover

        files, errors, extended = discover(
            root, start, custom_keys, horizon=horizon, target_mode=target_mode, strict=strict
        )
        inputs = MonthInputs(
            start, end, files, custom_errors=errors, region=region, extended_targets=extended
        )
        # 이미 고정한 120분 A가 사전 생성본이어도 나중에 60분·V4 근거만 보충할 수 있다.
        if strict and "prebuilt_release" in files and "station_identity" in files:
            base_files, _, available = discover(root, start, (), horizon=DEFAULT_HORIZON, strict=True)
            if available and "rentals" in base_files and base_files.get("station_identity") == files["station_identity"]:
                files["estimate_base"] = base_files["rentals"]
        if extended or "estimate_base" in files:
            # B·C는 A의 월 경계 실적에 더해 과거 V4 이력이 필요하다.
            from ai_backend.training.daejeon_targets import policy_inputs

            try:
                history = policy_inputs(root, inputs, "B")[1:]
                missing = [path.stem for path in history if not path.is_file()]
                if missing:
                    errors["daejeon_estimates"] = f"대전 B·C 10분 실적 누락 월: {', '.join(missing)}"
            except (OSError, ValueError, TypeError, KeyError) as exc:
                errors["daejeon_estimates"] = f"대전 B·C 10분 실적 확인 실패 · {exc}"
        return inputs
    if region != SEOUL:
        raise ValueError("이 지역은 월별 학습셋 생성을 지원하지 않습니다.")
    matches = partial(matching_rows, strict=strict)
    previous_day = start - timedelta(days=1)
    history_start = start - timedelta(days=TRANSIT_HISTORY_DAYS)
    files = {}
    custom = load_custom_features(root, custom_keys, strict_io=strict)
    custom_errors = {}
    dependencies = {}
    digests = {}

    def srtm_manifests(table: Path) -> tuple[Path, ...]:
        # 사용자 피처로 일부 열만 읽어도 같은 원본·정제본의 공유 제한을 적용한다.
        reports = (table.with_name("manifest.json"), input_path(root, SRTM_RAW) / "manifest.json")
        return tuple(path for path in reports if path.is_file())

    existing = partial(_existing, root, strict=strict)
    stations = existing(STATION_SNAPSHOTS)
    capacity = existing(STATION_CAPACITY)
    holidays = existing(HOLIDAY_FILES.format(year=start.year))
    if strict and any(
        pending_publication(input_path(root, NEARBY_TRANSIT).parent, year).exists()
        for year in {history_start.year, previous_day.year}
    ):
        raise ValueError("대여소 주변 승하차 자료 게시 중입니다.")
    transit = existing(
        *(
            f"{NEARBY_TRANSIT}/{year}.parquet"
            for year in sorted({history_start.year, previous_day.year})
            if not pending_publication(input_path(root, NEARBY_TRANSIT).parent, year).exists()
        )
    )
    event_dir = f"{STATION_EVENTS}/{start.year}"
    schedule = existing(f"{event_dir}/event_schedule.parquet")
    venues = existing(f"{event_dir}/station_event_venues.parquet")
    sdot = existing(SDOT_FEATURE_FILE.format(month=month))
    with monthly_input_connection() as db:
        if matches(
            db,
            stations,
            STATION_SNAPSHOTS_SQL
            + """
            SELECT station_no FROM stations JOIN snapshot_dates USING (snapshot_month)
            WHERE available_on < ? AND nullif(station_no, '') IS NOT NULL
            LIMIT 1
        """,
            end,
        ):
            files["stations"] = stations
            # 달력 피처는 월별로 생성하는 KST 시각에서 계산하므로 별도 원본이 없습니다.
            files.update(month=(), season=(), weekend=())
            if capacity and matches(
                db,
                stations,
                ACTIVE_STATIONS
                + CAPACITY_JOIN
                + " WHERE capacity.rack_count::INTEGER >= 0 LIMIT 1",
                start,
                end,
                str(capacity[0]),
            ):
                files["capacity"] = capacity
            if custom_keys is None or "srtm_elevation" in custom_keys:
                srtm = existing(SOURCES["station_srtm"].pattern)
                if srtm and matches(
                    db,
                    stations,
                    active_stations_query(coordinates=True) + SRTM_JOIN + " WHERE srtm.elevation_m IS NOT NULL LIMIT 1",
                    start,
                    end,
                    str(srtm[0]),
                ):
                    files["srtm_elevation"] = srtm
                    dependencies["srtm_elevation"] = srtm_manifests(srtm[0])
        target_inputs = find_seoul_targets(
            db,
            root,
            start,
            end,
            horizon=horizon,
            check_status=check_status,
            digests=digests, strict=strict,
        )
        files.update(target_inputs.files)
        dependencies.update(target_inputs.dependencies)
        custom_errors.update(target_inputs.custom_errors)
        use_evidence = "target_evidence" in files
        recent = profile = ()
        if "rentals" in files:
            previous = existing(f"{RENTAL_COUNTS}/{previous_day:%Y-%m}.parquet")
            # T4는 전월·당월의 실제 거래만 쓴다. 다음 달 거래는 정답 전용이다.
            files["recent_t4"] = (*previous, files["rentals"][0])
            if custom_keys is None or "usual_pf" in custom_keys:
                try:
                    history = history_files(root, start, PF_HISTORY_DAYS)
                except FileNotFoundError as exc:
                    custom_errors["usual_pf"] = str(exc)
                else:
                    if matches(
                        db,
                        tuple(history),
                        """SELECT station_no FROM read_parquet(?)
                           WHERE bucket_start_kst >= ? AND bucket_start_kst < ?
                             AND (rental_count > 0 OR return_count > 0) LIMIT 1""",
                        start - timedelta(days=PF_HISTORY_DAYS),
                        start,
                    ):
                        files["usual_pf"] = tuple(history)
                    else:
                        custom_errors["usual_pf"] = "이전 16주에 읽을 수 있는 거래 기록이 없습니다."
            recent = existing(RECENT_USAGE.format(month=month))
            if recent and recent_metadata(recent[0], start, use_evidence):
                files.update(dict.fromkeys(RECENT_GROUPS, (*recent, *previous)))
            # 매핑 파일은 공유하지만 N-D는 T4와 같은 10분 실적에서 직접 계산한다.
            for key in NEIGHBOR_GROUPS:
                requested = {
                    name: files[source]
                    for name, source in ((key, RECENT_GROUPS[0]), (f"nd_{key}", "recent_t4"))
                    if source in files and (custom_keys is None or name in custom_keys)
                }
                if not requested or "stations" not in files:
                    continue
                maps = neighbor_maps(db, root, stations[0], start, end, key, strict=strict)
                for name, sources in requested.items():
                    if maps:
                        files[name] = (*sources, *maps)
                    else:
                        custom_errors[name] = "해당 월에 적용할 매핑 파일이 없습니다."
            wants_profile = custom_keys is None or set(custom_keys).intersection(RENTAL_PROFILE_GROUPS)
            profile = existing(RENTAL_PROFILE.format(month=month)) if wants_profile else ()
            # 운영 근거가 추가되면 같은 기준으로 프로필도 다시 정제해야 합니다.
            if (
                profile
                and (info := profile_metadata(profile[0], start))
                and info["basis"] == ("confirmed" if use_evidence else "recorded")
            ):
                try:
                    first, _, trips, evidence_paths = profile_inputs(root, month)
                    if info["start"] != first.isoformat():
                        raise ValueError
                    deps = (*trips, *evidence_paths)
                    _check_sources(root, digests, info, deps)
                except (OSError, ValueError, KeyError):
                    custom_errors.update(dict.fromkeys(
                        RENTAL_PROFILE_GROUPS, "입력 버전이 다릅니다. 평소 이용량을 --overwrite로 다시 정제하세요."
                    ))
                else:
                    files.update(dict.fromkeys(RENTAL_PROFILE_GROUPS, profile))
                    dependencies.update(dict.fromkeys(RENTAL_PROFILE_GROUPS, deps))
        if holidays:
            try:
                items = holiday_items(holidays[0])
                if strict and (not items or not all(
                    item.get("dateName") and item.get("isHoliday") in ("Y","N")
                    and date.fromisoformat(str(item["locdate"])).year == start.year
                    for item in items)):
                    raise ValueError("서울 공휴일의 연도·이름·휴일 여부를 확인하세요.")
                if items:
                    files["holidays"] = holidays
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                if strict:
                    raise ValueError(f"서울 공휴일 입력 확인 실패 · {exc}") from exc
        for key, pattern, columns in (
            (
                "weather",
                WEATHER_FILES,
                "temperature_c, precipitation_1h_mm, relative_humidity_pct, wind_speed_ms",
            ),
            ("precipitation", PRECIPITATION_FILES, "precipitation_type"),
        ):
            candidates = existing(
                *(
                    pattern.format(year=year)
                    for year in sorted({previous_day.year, start.year})
                )
            )
            usable = tuple(
                path
                for path in candidates
                if matches(
                    db,
                    (path,),
                    f"""
                SELECT nx, ny, {columns} FROM read_csv(?, header=true, all_varchar=true)
                WHERE try_cast(left(observed_at_kst,19) AS TIMESTAMP) >= ?::DATE - INTERVAL '{WEATHER_LOOKBACK_MINUTES} minutes'
                  AND try_cast(left(observed_at_kst,19) AS TIMESTAMP) < ?::DATE - INTERVAL '{WEATHER_LAG_MINUTES} minutes'
                LIMIT 1
            """,
                    start,
                    end,
                )
            )
            if usable:
                files[key] = usable
        if custom_keys is None or "pressure" in custom_keys:
            candidates = existing(
                *(PRESSURE_FILES.format(year=y) for y in sorted({previous_day.year, start.year}))
            )
            pressure = tuple(
                path for path in candidates if matches(db, (path,), PRESSURE_SQL, start, end)
            )
            if pressure:
                files["pressure"] = pressure
        if strict and matches(
            db, transit,
            """
            SELECT ltrim(trim(station_no::VARCHAR), '0'), transit_type, hour_start_kst
            FROM read_parquet(?)
            WHERE transit_type IN ('bus','subway') AND hour_start_kst >= ? AND hour_start_kst < ?
            GROUP BY ALL HAVING count(*) > 1 LIMIT 1
            """, history_start, start,
        ):
            raise ValueError("대여소 주변 시간 승하차의 대여소·교통수단·시각 키가 중복됩니다.")
        for mode in ("bus", "subway"):
            usable = tuple(
                path
                for path in transit
                if matches(
                    db,
                    (path,),
                    """
                SELECT station_no FROM read_parquet(?)
                WHERE transit_type = ? AND hour_start_kst >= ? AND hour_start_kst < ?
                  AND (boardings IS NOT NULL OR alightings IS NOT NULL) LIMIT 1
            """,
                    mode,
                    history_start,
                    start,
                )
            )
            if usable:
                files[mode] = usable
        if matches(
            db,
            schedule,
            """
            SELECT event_id FROM read_parquet(?)
            WHERE event_date >= ? AND event_date < ? AND venue_id IS NOT NULL LIMIT 1
        """,
            start,
            end,
        ) and matches(
            db,
            venues,
            """
            SELECT station_no, venue_id FROM read_parquet(?) WHERE snapshot_date < ? LIMIT 1
        """,
            end,
        ):
            files["events"] = (*schedule, *venues)
        if sdot and not (sdot[0].parent / SDOT_PENDING).exists():
            metadata = sdot[0].parent / "manifest.json"
            if read_sdot_manifest(metadata, start) is not None and matches(
                db,
                sdot,
                """
                SELECT station_no, snapshot_month, available_on, weekday, slot_10min,
                       sdot_avg_visitors, sdot_observation_count
                FROM read_parquet(?) WHERE available_on < ?
                  AND sdot_avg_visitors IS NOT NULL AND sdot_observation_count > 0 LIMIT 1
                """,
                end,
            ):
                files["population_sdot"] = (*sdot, metadata)
        srtm_table = input_path(root, SOURCES["station_srtm"].pattern)
        resolved_srtm = srtm_table.resolve() if custom and srtm_table.is_file() else None
        for key, recipe in custom.items():
            try:
                paths = recipe.source_paths(root, allow_missing=strict)
                if strict:
                    if not paths:
                        continue
                    check_schema(recipe, paths)
                if has_values(db, recipe, paths, (start, end)):
                    files[key] = (*paths, recipe.definition(root))
                    if srtm_table in paths or (
                        resolved_srtm and any(p.resolve() == resolved_srtm for p in paths)
                    ):
                        dependencies[key] = srtm_manifests(srtm_table)
                else:
                    custom_errors[key] = "이 월에 적용할 시각·키·수치 값이 없습니다."
            except (OSError, ValueError, duckdb.Error) as exc:
                if strict:
                    raise
                custom_errors[key] = str(exc)
    if strict:
        if recent and RECENT_GROUPS[0] not in files:
            raise ValueError("직전 이용량 파일 또는 판본을 확인하세요.")
        if profile and RENTAL_PROFILE_GROUPS[0] not in files:
            raise ValueError("평소 이용량 파일 또는 판본을 확인하세요.")
        if sdot and (sdot[0].parent / SDOT_PENDING).exists():
            raise ValueError("S-DoT 게시 중입니다.")
        if sdot and read_sdot_manifest(sdot[0].parent / "manifest.json", start) is None:
            raise ValueError("S-DoT 검증 기록을 확인하세요.")
    return MonthInputs(start, end, files, custom, custom_errors, dependencies)
