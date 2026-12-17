"""정각 실황을 먼저 보완한 뒤 서울 북부의 미수집 격자를 대여소별로 연결한다."""

import math
from datetime import datetime, time, timedelta

import duckdb
import pyarrow as pa

from ai_backend.features.monthly_inputs import (
    ACTIVE_SNAPSHOTS,
    PRESSURE_SQL,
    WEATHER_LAG_MINUTES,
    MonthInputs,
    station_query,
)
from ai_backend.features.registry import GROUP_OUTPUT_COLUMNS
from ai_backend.preprocessing.seoul_weather import HOUR, repair_grid_hours

WEATHER_POLICY = "seoul_hourly_repair_v2"
GRID_GROUPS = ("weather", "precipitation")

# 2022~2025년 보유 격자 중 변을 공유하는 이웃만 사용한다.
# 특정 시각의 결측 여부에 따라 이웃을 바꾸거나 더 먼 격자까지 찾지 않는다.
ADJACENT = {
    (59, 129): ((59, 128),),
    (60, 129): ((60, 128), (61, 129)),
}


def _window(inputs: MonthInputs) -> tuple[datetime, datetime]:
    lag = timedelta(minutes=WEATHER_LAG_MINUTES)
    return tuple(
        datetime.combine(d, time.min) - lag for d in (inputs.start, inputs.end)
    )


def stage_pressure(db: duckdb.DuckDBPyConnection, inputs: MonthInputs) -> list[str]:
    """기압이 없을 때는 같은 관측소의 한 시간 전 원본만 허용한다."""
    start, end = _window(inputs)
    db.execute(
        f"""
        CREATE TEMP TABLE pressure AS
        WITH valid AS ({PRESSURE_SQL})
        SELECT h.t AS observed_at_kst,
               coalesce(p.sea_level_pressure_hpa, prev.sea_level_pressure_hpa)
                   AS sea_level_pressure_hpa,
               p.observed_at_kst IS NULL AND prev.observed_at_kst IS NOT NULL AS filled
        FROM range(?::TIMESTAMP, ?::TIMESTAMP, INTERVAL '1 hour') h(t)
        LEFT JOIN valid p ON p.observed_at_kst=h.t
        LEFT JOIN valid prev ON prev.observed_at_kst=h.t - INTERVAL '1 hour'
        """,
        [
            [str(p) for p in inputs.files["pressure"]],
            inputs.start,
            inputs.end,
            start,
            end,
        ],
    )
    return [
        at.isoformat()
        for (at,) in db.execute(
            "SELECT observed_at_kst FROM pressure WHERE filled ORDER BY 1"
        ).fetchall()
    ]


def _stage_grids(db, inputs, groups, path):
    start, end = _window(inputs)
    grids = set(
        db.execute(
            station_query()
            + ACTIVE_SNAPSHOTS
            + """
        SELECT DISTINCT try_cast(nx AS INTEGER) x, try_cast(ny AS INTEGER) y
        FROM active JOIN stations USING (snapshot_month)
        WHERE x IS NOT NULL AND y IS NOT NULL
        """,
            [path, inputs.start, inputs.end],
        ).fetchall()
    )
    report = {}
    for group in groups:
        fields = GROUP_OUTPUT_COLUMNS[group]
        projection = ", ".join(f"try_cast({name} AS DOUBLE)" for name in fields)
        rows = db.execute(
            f"""
            SELECT try_cast(left(observed_at_kst,19) AS TIMESTAMP) AS observed_at,
                   nx::INTEGER, ny::INTEGER, {projection}
            FROM read_csv(?, header=true, all_varchar=true)
            WHERE observed_at >= ? AND observed_at < ?
            """,
            [[str(p) for p in inputs.files[group]], start - HOUR, end],
        ).fetchall()
        result, report[group] = repair_grid_hours(
            rows, fields, start, end, grids, set(ADJACENT)
        )
        # DuckDB가 월별 임시 표로 읽을 때 전부 결측인 열도 기존 학습 자료형을 유지한다.
        dtype = pa.float32() if group == "weather" else pa.uint8()
        schema = pa.schema(
            [
                ("observed_at", pa.timestamp("us")),
                ("nx", pa.int32()),
                ("ny", pa.int32()),
                *(
                    (prefix + name, dtype)
                    for prefix in ("", "raw_", "prev_")
                    for name in fields
                ),
            ]
        )
        table = pa.Table.from_arrays(
            [
                pa.array(column, type=field.type)
                for column, field in zip(zip(*result), schema, strict=True)
            ],
            schema=schema,
        )
        db.from_arrow(table).create(group)
    return report


def nearest_grid(
    nx: int, ny: int, lat: float | None, lon: float | None
) -> tuple[int, int] | None:
    """기상청 5km 격자 투영 좌표에서 반올림 전 대여소 위치와 중심 간 거리를 비교한다."""
    candidates = ADJACENT.get((nx, ny))
    if (
        not candidates
        or lat is None
        or lon is None
        or not (0 < lat < 90 and 0 < lon < 180)
    ):
        return None

    def scale(degrees: float) -> float:
        return math.tan(math.pi / 4 + math.radians(degrees) / 2)

    # 기상청 Lambert 정각원추도법의 표준 위도 30°·60°, 원점 126°E·38°N.
    cone = math.log(math.cos(math.radians(30)) / math.cos(math.radians(60))) / math.log(
        scale(60) / scale(30)
    )
    radius = 6371.00877 / 5 * math.cos(math.radians(30)) * scale(30) ** cone / cone
    distance = radius / scale(lat) ** cone
    theta = math.radians(lon - 126) * cone
    x = distance * math.sin(theta) + 43
    y = radius / scale(38) ** cone - distance * math.cos(theta) + 136
    if (math.floor(x + 0.5), math.floor(y + 0.5)) != (nx, ny):
        return None
    return min(candidates, key=lambda grid: math.dist((x, y), grid))


def stage_weather_fills(
    db: duckdb.DuckDBPyConnection, inputs: MonthInputs, groups: tuple[str, ...]
) -> dict:
    """기준판별 후보와 실제 보완한 항목별 시간 수를 학습 열과 분리해 기록한다."""
    path = str(inputs.files["stations"][0])
    report = {
        "policy": WEATHER_POLICY,
        "stations": [],
        "hourly": _stage_grids(db, inputs, groups, path),
    }
    # 좌표가 없는 이전 형식의 기준판에는 원래 격자 조인만 적용한다.
    if not {"latitude", "longitude"}.issubset(db.read_csv(path, header=True).columns):
        return report
    rows = db.execute(
        station_query(coordinates=True)
        + ACTIVE_SNAPSHOTS
        + """
        SELECT s.snapshot_month, s.station_no, nx::INTEGER, ny::INTEGER,
               try_cast(latitude AS DOUBLE), try_cast(longitude AS DOUBLE)
        FROM active JOIN stations s USING (snapshot_month)
        WHERE nx IN ('59', '60') AND ny='129' AND nullif(station_no, '') IS NOT NULL
        """,
        [path, inputs.start, inputs.end],
    ).fetchall()
    mapping = []
    for month, station, nx, ny, lat, lon in rows:
        if grid := nearest_grid(nx, ny, lat, lon):
            mapping.append((month, station, nx, ny, *grid))
    if not mapping:
        return report

    db.execute("""
        CREATE TEMP TABLE weather_neighbors (
            snapshot_month VARCHAR, station_no VARCHAR, nx INTEGER, ny INTEGER,
            source_nx INTEGER, source_ny INTEGER, PRIMARY KEY(snapshot_month, station_no)
        )
    """)
    db.executemany("INSERT INTO weather_neighbors VALUES (?, ?, ?, ?, ?, ?)", mapping)
    joins, fields, names = [], [], []
    for group in groups:
        for alias, prefix in ((group, ""), (f"adj_{group}", "source_")):
            joins.append(
                f"LEFT JOIN {group} {alias} ON {alias}.observed_at=h.observed_at "
                f"AND {alias}.nx=m.{prefix}nx AND {alias}.ny=m.{prefix}ny"
            )
        for name in GROUP_OUTPUT_COLUMNS[group]:
            names.append(name)
            # 고정 후보의 보완 결과를 가져오면 대각선 또는 두 칸 밖의 값까지 전파된다.
            # 후보 자체의 실측만 사용하고 동시각이 비었을 때만 직전 실측을 확인한다.
            fields.append(
                f"CASE WHEN {group}.{name} IS NULL THEN "
                f"coalesce(adj_{group}.raw_{name}, adj_{group}.prev_{name}) END AS {name}"
            )
            fields.append(
                f"({group}.{name} IS NULL AND adj_{group}.raw_{name} IS NULL "
                f"AND adj_{group}.prev_{name} IS NOT NULL) AS used_previous_{name}"
            )

    # 10분 칸 여섯 개가 같은 실황을 사용한다. 기준판은 예측일 기준으로 바뀐다.
    db.execute(
        "CREATE TEMP TABLE weather_fills AS "
        + station_query()
        + f"""
        , hours AS (
            SELECT t - INTERVAL '{WEATHER_LAG_MINUTES} minutes' AS observed_at,
                   snapshots.snapshot_month
            FROM range(?::TIMESTAMP, ?::TIMESTAMP, INTERVAL '1 hour') slots(t)
            ASOF JOIN snapshots ON t::DATE >= snapshots.available_on
        )
        SELECT m.*, h.observed_at, {", ".join(fields)}
        FROM hours h JOIN weather_neighbors m USING (snapshot_month)
        {" ".join(joins)}
        """,
        [path, inputs.start, inputs.end],
    )
    counts = ", ".join(
        [f"count({name})" for name in names]
        + [f"countif(used_previous_{name})" for name in names]
    )
    for month, station, nx, ny, sx, sy, *hours in db.execute(
        f"""SELECT snapshot_month, station_no, nx, ny, source_nx, source_ny, {counts}
            FROM weather_fills GROUP BY ALL ORDER BY snapshot_month, station_no"""
    ).fetchall():
        report["stations"].append(
            {
                "snapshot_month": month,
                "station_no": station,
                "nx": nx,
                "ny": ny,
                "weather_source_nx": sx,
                "weather_source_ny": sy,
                "imputed_hours": dict(zip(names, hours[: len(names)], strict=True)),
                "previous_hours": dict(zip(names, hours[len(names) :], strict=True)),
            }
        )
    return report
