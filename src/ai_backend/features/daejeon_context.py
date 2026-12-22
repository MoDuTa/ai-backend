"""타슈의 달력·보완 기상·평소 이용량을 예측 시각에 맞춘다."""

from datetime import date, timedelta

import duckdb
import pyarrow.parquet as pq

from ai_backend.features.data_versions import checksum
from ai_backend.features.dataset_catalog import holiday_items
from ai_backend.features.monthly_context import calendar_columns, load_holidays
from ai_backend.features.monthly_inputs import (
    DAEJEON_PRESSURE_RELEASE,
    WEATHER_LAG_MINUTES,
    pressure_sql,
)
from ai_backend.features.monthly_quality import read_report
from ai_backend.features.registry import (
    CATALOG_SOURCES,
    DAEJEON_PROFILE,
    DAEJEON_PROFILE_BASIS,
    DAEJEON_PROFILE_WINDOWS,
    GROUP_OUTPUT_COLUMNS,
    HOLIDAY_FILES,
)
from ai_backend.preprocessing.publication import PENDING
from ai_backend.storage.inputs import input_path

PROFILE = DAEJEON_PROFILE
WEATHER = ("weather", "precipitation")


def profile_info(paths, start, stations, identity):
    """평균은 당월 이전의 자료만 허용하고 기준판과 거래 해시를 대조한다."""
    path, receipt = paths
    if (receipt.parent / PENDING).exists():
        raise ValueError("타슈 평소 이용량 게시를 마친 뒤 다시 확인하세요.")
    meta = read_report(receipt, preserve_io=True)
    windows = meta.get("complete_windows_minutes_half_open")
    if windows != list(map(list, DAEJEON_PROFILE_WINDOWS)):
        raise ValueError("60~120분 구간을 포함하는 타슈 평소 이용량 B v2가 필요합니다.")
    info = meta["outputs"][start.strftime("%Y-%m")]
    trips = stations["trip_checksums"]
    lower = max(start - timedelta(days=56), date.fromisoformat(min(trips) + "-01"))
    months = {
        (lower + timedelta(days=i)).strftime("%Y-%m")
        for i in range((start - lower).days)
    }
    expected = {f"{m}.parquet": trips[m] for m in sorted(months)}
    # 평균은 최대 56일, V4의 활동일 판정은 각 이력 월 시작 전 84일까지 사용한다.
    first = max(
        date.fromisoformat(min(trips) + "-01"),
        lower.replace(day=1) - timedelta(days=84),
    )
    v4_sources = {
        m: digest
        for m, digest in trips.items()
        if first.strftime("%Y-%m") <= m < start.strftime("%Y-%m")
    }
    if (
        meta.get("region") != "daejeon"
        or meta.get("history_days") != 56
        or meta.get("gap_policy") != "known_at_month_start"
        or info.get("region") != "daejeon"
        or meta.get("basis") != DAEJEON_PROFILE_BASIS
        or info.get("basis") != DAEJEON_PROFILE_BASIS
        or meta.get("zero_rule") != "daejeon_v4_month_end_v1"
        or meta.get("ratio_basis") != "estimated_slots_over_valid_slots"
        or not identity
        or meta.get("identity_sha256") != checksum(identity[0])
        or info.get("v4_sources") != v4_sources
        or info.get("start") != lower.isoformat()
        or info.get("end_exclusive") != start.isoformat()
        or not expected
        or info.get("sources") != expected
        or info.get("sha256") != checksum(path)
    ):
        raise ValueError("타슈 평소 이용량 B v2의 선행 56일 범위와 거래 판본을 확인하세요.")
    required = {"station_no", "weekday", "slot_10min"}
    for group in PROFILE:
        required.update(GROUP_OUTPUT_COLUMNS[group])
    missing = required.difference(pq.read_schema(path).names)
    if missing:
        raise ValueError("타슈 평소 이용량 B v2 누락 열 · " + ", ".join(sorted(missing)))
    return {
        **info,
        "complete_windows_minutes_half_open": windows,
        "zero_rule": meta["zero_rule"],
        "ratio_basis": meta["ratio_basis"],
        "identity_sha256": meta["identity_sha256"],
    }


def stage_observations(db, paths, start, end, *, pressure):
    params = [[str(p) for p in paths], start, end]
    if pressure:
        db.execute(
            "CREATE TEMP TABLE pressure AS "
            + pressure_sql(DAEJEON_PRESSURE_RELEASE["station_id"]),
            params,
        )
        check_context_keys(db, "pressure", "observed_at_kst", "해면기압")
    else:
        # nx,ny는 대여소 격자다. 동일한 관측원을 공유하는 대체 격자도 각각 한 번만 결합한다.
        db.execute(
            f"""CREATE TEMP TABLE weather AS SELECT * FROM read_parquet(?)
                WHERE observed_at_kst >= ?::DATE - INTERVAL '{WEATHER_LAG_MINUTES} minutes'
                  AND observed_at_kst < ?::DATE - INTERVAL '{WEATHER_LAG_MINUTES} minutes'
                  AND observed_at_kst=date_trunc('hour', observed_at_kst)""",
            params,
        )
        check_context_keys(db, "weather", "nx, ny, observed_at_kst", "격자 날씨")


def annual_inputs(root, start, source, *, strict=False):
    # 1월 첫 6개 시각은 전년도 12월 31일 23시 자료를 참조한다.
    pattern = CATALOG_SOURCES["daejeon"][source].pattern
    years = sorted({start.year, (start - timedelta(days=1)).year})
    paths = tuple(root / pattern.replace("20??", str(year)) for year in years)
    if strict:
        paths = tuple(p for p in paths if p.is_file())
        if not paths:
            raise FileNotFoundError(source)
    receipt = paths[0].with_name("manifest.json")
    if strict and not receipt.is_file():
        raise ValueError("대전 기상 발행 기록이 없습니다.")
    if (receipt.parent / PENDING).exists():
        raise ValueError("대전 기상 자료 게시를 마친 뒤 다시 확인하세요.")
    info = read_report(receipt, preserve_io=True)
    if info.get("region") != "daejeon" or (
        source == "asos_pressure_hourly" and info.get("station_id") != 133
    ):
        raise ValueError("대전 기상 자료의 지역과 관측 지점을 확인하세요.")
    for path in paths:
        if info["outputs"][path.name]["sha256"] != checksum(path):
            raise ValueError(f"대전 기상 자료 체크섬 불일치 · {path.name}")
        if strict and source == "weather_filled":
            # 빈 월로 판정하기 전에 전년도 경계 파일까지 각각 검사한다.
            required = {
                "nx", "ny", "observed_at_kst", "temperature_c", "relative_humidity_pct",
                "wind_speed_ms", "precipitation_1h_mm", "precipitation_type",
            }
            if missing := required.difference(pq.read_schema(path).names):
                raise ValueError(f"대전 기상 필수 열 누락 · {path.name} · {', '.join(sorted(missing))}")
    end = (start + timedelta(days=32)).replace(day=1)
    with duckdb.connect(config={"threads": 1}) as db:
        stage_observations(db, paths, start, end, pressure=source == "asos_pressure_hourly")
    return (*paths, receipt)


def discover_context(root, start, requested, files, errors, stations, profile_path, *, strict=False):
    """하나의 입력이 누락돼도 나머지 묶음은 선택 가능하게 둔다."""

    def register(keys, resolve):
        wanted = [key for key in keys if requested is None or key in requested]
        if not wanted:
            return
        try:
            paths = resolve()
        except (OSError, ValueError, KeyError, TypeError, AttributeError, duckdb.Error) as exc:
            if strict and not isinstance(exc, (FileNotFoundError, EmptyMonth)):
                raise ValueError(f"{wanted[0]} 입력 검사 실패 · {exc}") from exc
            errors.update(
                dict.fromkeys(wanted, f"입력 자료와 발행 기록을 확인하세요. {exc}")
            )
        else:
            files.update(dict.fromkeys(wanted, paths))

    def holidays():
        path = input_path(root, HOLIDAY_FILES.format(year=start.year))
        if strict and not path.is_file():
            raise FileNotFoundError(path)
        rows = holiday_items(path)
        if not rows or not all(
            len(raw := str(item["locdate"])) == 8
            and raw.isascii() and raw.isdigit()
            and date.fromisoformat(raw).year == start.year
            and item["dateName"]
            and item["isHoliday"] in ("Y", "N")
            for item in rows
        ):
            raise ValueError("공휴일의 연도·이름·휴일 여부를 확인하세요.")
        return (path,)

    def profile():
        table = profile_path
        if strict and not table.is_file():
            raise FileNotFoundError(table)
        paths = (table, table.with_name("manifest.json"))
        if not all(p.is_file() for p in paths):
            raise ValueError(f"{start:%Y-%m} 타슈 평소 이용량 B v2 파일과 manifest가 필요합니다.")
        profile_info(paths, start, stations, files.get("station_identity"))
        return paths

    register(("month", "season", "weekend"), tuple)
    register(("holidays",), holidays)
    register(PROFILE, profile)
    register(WEATHER, lambda: annual_inputs(root, start, "weather_filled", strict=strict))
    register(("pressure",), lambda: annual_inputs(root, start, "asos_pressure_hourly", strict=strict))


class EmptyMonth(ValueError):
    pass


def check_context_keys(db, table, keys, label):
    # 중복을 월별 수백만 행과 결합하기 전에 작은 기준 표에서 검출한다.
    total, unique = db.execute(
        f"SELECT count(*), count(DISTINCT ({keys})) FROM {table}"
    ).fetchall()[0]
    if not total:
        raise EmptyMonth(f"대전 {label}에 해당 월 자료가 없습니다.")
    if total != unique:
        raise ValueError(f"대전 {label}에 해당 월 자료가 없거나 결합 키가 중복됩니다.")


def stage_context(db, inputs, selected, stations):
    """작은 달력·격자 표와 과거 이력만 준비한다. 미관측값은 NULL로 유지한다."""
    files, start, end = inputs.files, inputs.start, inputs.end
    columns, joins = calendar_columns(selected), []
    if "holidays" in selected:
        load_holidays(db, files["holidays"][0])
        joins.append("LEFT JOIN holidays h ON h.day=t.day")
        columns.extend(
            (
                "h.name IS NOT NULL AS is_holiday",
                "h.name AS holiday_name",
                "coalesce(h.substitute,false) AS is_substitute_holiday",
            )
        )
    if "pressure" in selected:
        stage_observations(db, files["pressure"][:-1], start, end, pressure=True)
        joins.append("LEFT JOIN pressure p ON p.observed_at_kst=t.observation_hour")
        columns.append("p.sea_level_pressure_hpa")
    weather = [key for key in WEATHER if key in selected]
    if weather:
        stage_observations(db, files[weather[0]][:-1], start, end, pressure=False)
        joins.append(
            "LEFT JOIN weather w ON w.nx=s.nx AND w.ny=s.ny AND w.observed_at_kst=t.observation_hour"
        )
        for key in weather:
            dtype = "UTINYINT" if key == "precipitation" else "FLOAT"
            columns.extend(
                f"w.{col}::{dtype} AS {col}" for col in GROUP_OUTPUT_COLUMNS[key]
            )
    profile = [key for key in PROFILE if key in selected]
    info = None
    if profile:
        paths = files[profile[0]]
        info = profile_info(paths, start, stations, files.get("station_identity"))
        selected_columns = [col for key in profile for col in GROUP_OUTPUT_COLUMNS[key]]
        db.execute(
            f"""CREATE TEMP TABLE profile AS
                SELECT station_no,weekday,slot_10min,{",".join(selected_columns)}
                FROM read_parquet(?)""",
            [str(paths[0])],
        )
        check_context_keys(
            db, "profile", "station_no, weekday, slot_10min", "평소 이용량"
        )
        joins.append(
            "LEFT JOIN profile rp ON rp.station_no=s.station_no AND rp.weekday=t.weekday AND rp.slot_10min=t.slot_10min"
        )
        columns.extend(
            f"coalesce(rp.{col},0)::UTINYINT AS {col}"
            if col.startswith("sample_count") and not inputs.unified_schema
            else f"rp.{col}"
            for key in profile
            for col in GROUP_OUTPUT_COLUMNS[key]
        )
    if "recent_usage" in selected:
        joins.append(
            "LEFT JOIN recent_counts recent ON recent.station_no=s.station_no AND recent.prediction_at_kst=t.prediction_at_kst"
        )
        columns.extend(f"recent.{col}" for col in GROUP_OUTPUT_COLUMNS["recent_usage"])
    return "".join(", " + col for col in columns), " ".join(joins), info
