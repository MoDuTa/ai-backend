"""서울 N-D. T4의 이웃별 거래 합계와 참여 이웃 수, 전체 매핑 수를 계산한다."""

from pathlib import Path

import duckdb

from ai_backend.duckdb_config import station_batch_size
from ai_backend.features.registry import GROUP_OUTPUT_COLUMNS, ND_GROUPS
from ai_backend.preprocessing.recent_usage_t4 import T4_SQL

ND_BASIS = "recorded_neighbor_t4_v1"
WINDOWS = (10, 30, 60)
DIRECTIONS = ("rental", "return")


def nd_metadata(
    selected: tuple[str, ...], files: dict[str, tuple[Path, ...]]
) -> dict | None:
    """같은 이름의 학습셋을 재사용할 때 정제 방식과 월초 입력 조건을 대조한다."""
    groups = [key for key in ND_GROUPS if key in selected]
    if not groups:
        return None
    return {
        "basis": ND_BASIS,
        "groups": groups,
        "previous_month_available": len(files["recent_t4"]) == 2,
    }


def stage_nd(db: duckdb.DuckDBPyConnection, groups: tuple[str, ...]) -> None:
    """T4를 먼저 대여소·시각당 한 행으로 줄인다. 같은 이웃의 여러 거래도 한 곳이다."""
    # 입력을 한 번에 6배로 펼치지 않도록 이웃 대여소 번호순으로 나누어 계산한다.
    db.execute(
        "CREATE TEMP TABLE nd_recent AS SELECT * FROM (" + T4_SQL + ") LIMIT 0",
        ["", ""],
    )
    stations = db.execute(
        "SELECT DISTINCT station_no FROM t4_counts ORDER BY 1"
    ).fetchall()
    size = station_batch_size()
    for i in range(0, len(stations), size):
        batch = stations[i : i + size]
        db.execute("INSERT INTO nd_recent " + T4_SQL, [batch[0][0], batch[-1][0]])

    # 전체 이웃 수는 거래 유무와 무관하다. SD는 예측일의 기준판과 적용일을 모두 확인한다.
    if "nd_sd" in groups:
        db.execute("""
            CREATE TEMP TABLE nd_sd_size AS
            SELECT a.station_no, a.day, count(*)::UTINYINT AS nd_sd_mapped_neighbors
            FROM active_days a JOIN map_sd m
              ON a.station_no=m.station_no AND a.snapshot_month=m.snapshot_month
             AND a.day>=m.available_from
            GROUP BY a.station_no, a.day
        """)
    if "nd_od" in groups:
        db.execute("""
            CREATE TEMP TABLE nd_od_size AS
            SELECT station_no, count(*)::UTINYINT AS nd_od_mapped_neighbors
            FROM map_od GROUP BY station_no
        """)
    if "nd_dc" in groups:
        db.execute("""
            CREATE TEMP TABLE nd_dc_size AS
            SELECT station_no,
                   count(*) FILTER (WHERE direction='rental')::UTINYINT AS nd_dc_rental_mapped_neighbors,
                   count(*) FILTER (WHERE direction='return')::UTINYINT AS nd_dc_return_mapped_neighbors
            FROM map_dc GROUP BY station_no
        """)


def nd_join(group: str) -> tuple[str, list[str]]:
    """세 방식은 따로 집계한다. DC에서는 해당 방향의 이웃 목록만 사용한다."""
    method = ND_GROUPS[group]
    parts = []
    for direction in DIRECTIONS:
        prefix = f"{group}_{direction}" if method == "dc" else group
        condition = (
            f" FILTER (WHERE m.direction='{direction}')" if method == "dc" else ""
        )
        for minutes in WINDOWS:
            value = f"r.recorded_{direction}_last_{minutes}m"
            parts.append(
                f"(sum({value}){condition})::BIGINT AS {group}_{direction}_sum_{minutes}m"
            )
            # 대여 0·반납 1도 기록이 있는 이웃이다. SD·OD는 양쪽의 참여 수가 같다.
            if method == "dc" or direction == "rental":
                parts.append(
                    f"(count({value}){condition})::UTINYINT AS {prefix}_active_neighbors_{minutes}m"
                )
    sd = method == "sd"
    snapshot = ", m.snapshot_month" if sd else ""
    join = f"""
        LEFT JOIN {group}_size ON {group}_size.station_no=s.station_no
            {"AND nd_sd_size.day=t.day" if sd else ""}
        LEFT JOIN (
            SELECT m.station_no, r.prediction_at_kst {snapshot}, {", ".join(parts)}
            FROM map_{method} m JOIN nd_recent r ON r.station_no=m.neighbor_station_no
            WHERE m.station_no BETWEEN ? AND ?
                {"AND r.prediction_at_kst>=m.available_from" if sd else ""}
            GROUP BY m.station_no, r.prediction_at_kst {snapshot}
        ) {group} ON {group}.station_no=s.station_no
            AND {group}.prediction_at_kst=t.prediction_at_kst
            {"AND nd_sd.snapshot_month=s.snapshot_month" if sd else ""}
    """
    # 이웃이나 거래가 전혀 없으면 두 종류의 개수만 0으로 채우고 이용량은 NULL을 유지한다.
    columns = []
    for name in GROUP_OUTPUT_COLUMNS[group]:
        if "_sum_" in name:
            columns.append(f"{group}.{name}")
        else:
            table = f"{group}_size" if name.endswith("_mapped_neighbors") else group
            columns.append(f"coalesce({table}.{name}, 0::UTINYINT) AS {name}")
    return join, columns


def nd_coverage(
    db: duckdb.DuckDBPyConnection, path: Path, groups: tuple[str, ...]
) -> dict:
    """기존 품질 보고서의 단위(이웃 × 예측 시각)로 실제 기여한 수를 기록한다."""
    fields = {}
    for group in groups:
        for direction in DIRECTIONS:
            prefix = f"{group}_{direction}" if group == "nd_dc" else group
            for minutes in WINDOWS:
                fields[f"{group}_{direction}_sum_{minutes}m"] = (
                    f"{prefix}_mapped_neighbors",
                    f"{prefix}_active_neighbors_{minutes}m",
                )
    names = sorted({name for pair in fields.values() for name in pair})
    totals = ", ".join(f"sum({name})" for name in names)
    row = db.execute(f"SELECT {totals} FROM read_parquet(?)", [str(path)]).fetchone()
    counts = dict(zip(names, row, strict=True))
    return {
        name: {
            "selected_neighbor_slots": counts[mapped],
            "observed_neighbor_slots": counts[active],
        }
        for name, (mapped, active) in fields.items()
    }
