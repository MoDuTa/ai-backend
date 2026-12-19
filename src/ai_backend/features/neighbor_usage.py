"""서울 SD·OD·DC 이웃의 예측 직전 이용량을 월별 학습셋에 붙인다."""

import json
from datetime import timedelta
from pathlib import Path

import duckdb

from ai_backend.features.data_versions import checksum
from ai_backend.features.monthly_inputs import STATION_SNAPSHOTS_SQL, MonthInputs
from ai_backend.features.monthly_quality import check_keys
from ai_backend.features.registry import ND_GROUPS, RECENT_GROUPS

DIRECTIONS = ("rental", "return")
WINDOWS = (10, 30, 60)


def _check_dc(path: Path, manifest: Path, inputs: MonthInputs) -> None:
    # DC 시간별 이력에는 추정 0건이 포함된다. 여기서는 이웃 목록만 가져온다.
    info = json.loads(manifest.read_text(encoding="utf-8"))
    if (
        info.get("apply_month") != inputs.start.strftime("%Y-%m")
        or info.get("cutoff_exclusive_kst") != f"{inputs.start}T00:00:00"
        or info.get("history_end")
        != (inputs.start - timedelta(days=1)).strftime("%Y-%m")
        or info.get("outputs", {}).get(path.name) != checksum(path)
    ):
        raise ValueError("DC 매핑의 적용 월·이력 마감·체크섬을 확인하세요.")


def stage_neighbors(
    db: duckdb.DuckDBPyConnection, inputs: MonthInputs, groups: tuple[str, ...],
    nd_groups: tuple[str, ...] = (),
) -> None:
    """직전 실적의 키를 검사하고 모든 방식과 대여소 묶음이 같은 임시 표를 쓴다."""
    files = inputs.files
    if groups:
        recent = files[RECENT_GROUPS[0]]
        check_keys(db, recent[0], inputs.start, inputs.end)
        db.execute(
            "CREATE TEMP TABLE recent_counts AS FROM read_parquet(?)", [str(recent[0])]
        )
    # 정답의 다음 달 자료 및 사후 추정 0건 판정표는 여기서 참조하지 않는다.
    db.execute(
        "CREATE TEMP TABLE active_days AS "
        + STATION_SNAPSHOTS_SQL
        + """
        SELECT day, snapshot_month, station_no FROM (
            SELECT d::DATE AS day, snapshot_month
            FROM range(?::DATE, ?::DATE, INTERVAL '1 day') AS dates(d)
            ASOF JOIN snapshots ON d >= available_on
        ) JOIN stations USING (snapshot_month)
        WHERE nullif(station_no, '') IS NOT NULL
        """,
        [str(files["stations"][0]), inputs.start, inputs.end],
    )
    # 기존 방식과 N-D를 함께 골라도 각 매핑은 한 번만 읽고 검증한다.
    mapping_paths = {ND_GROUPS[g]: files[g][len(files["recent_t4"]):] for g in nd_groups}
    if groups:
        mapping_paths.update({key: files[key][len(recent):] for key in groups})
    for key, paths in mapping_paths.items():
        if key == "dc":
            _check_dc(paths[0], paths[1], inputs)
            paths = paths[:1]
        db.execute(
            f"CREATE TEMP TABLE map_{key} AS FROM read_parquet(?) WHERE is_default",
            [[str(p) for p in paths]],
        )
        # 기준판이 월중 바뀌는 SD와 달리 OD·DC는 해당 월의 매핑을 유지한다.
        if key == "sd":
            rule = """distance_m BETWEEN 0 AND 1000 AND EXISTS (
                SELECT 1 FROM active_days a
                WHERE a.snapshot_month=m.snapshot_month AND a.day >= m.available_from
            )"""
            partition = "snapshot_month"
            params = []
        elif key == "od":
            rule = """apply_month=? AND history_end=? AND available_from<=?
                      AND snapshot_month=(SELECT DISTINCT snapshot_month FROM active_days WHERE day=?)"""
            partition = "apply_month"
            params = [
                inputs.start.strftime("%Y-%m"),
                (inputs.start - timedelta(days=1)).strftime("%Y-%m"),
                inputs.start,
                inputs.start,
            ]
        else:
            rule = """apply_month=? AND direction IN ('rental', 'return')
                      AND basis='with_zeros' AND min_hours=720
                      AND common_hours>=720 AND correlation BETWEEN 0.5 AND 1.00000000001"""
            partition = "direction"
            params = [inputs.start.strftime("%Y-%m")]
        invalid = db.execute(
            f"""
            SELECT 1 FROM map_{key} m
            WHERE (station_no <> neighbor_station_no AND rank BETWEEN 1 AND 10
                   AND {rule}) IS NOT TRUE
            UNION ALL
            SELECT 1 FROM map_{key}
            GROUP BY station_no, {partition}
            HAVING count(*) > 10 OR count(*) <> count(DISTINCT neighbor_station_no)
            LIMIT 1
            """,
            params,
        ).fetchone()
        if invalid:
            raise ValueError(
                f"{key.upper()} 매핑의 적용 기간·기본 선정 조건·중복을 확인하세요."
            )


def neighbor_coverage(db: duckdb.DuckDBPyConnection, groups: tuple[str, ...]) -> dict:
    """피처별로 월간 합산 대상과 실제 기여한 이웃 수를 비교한다. 단위는 이웃 × 예측 시각."""
    counts = ", ".join(
        f"count({d}_last_{w}m) AS {d}_{w}m" for d in DIRECTIONS for w in WINDOWS
    )
    db.execute(f"""
        CREATE TEMP TABLE daily_counts AS
        SELECT station_no, prediction_at_kst::DATE AS day, {counts}
        FROM recent_counts GROUP BY station_no, day
    """)
    coverage = {}
    for key in groups:
        sd = (
            "AND m.snapshot_month=a.snapshot_month AND m.available_from<=a.day"
            if key == "sd"
            else ""
        )
        for direction in DIRECTIONS:
            dc = f"WHERE m.direction='{direction}'" if key == "dc" else ""
            totals = ", ".join(f"sum(c.{direction}_{w}m)" for w in WINDOWS)
            # 하루에는 대여소별 예측 시각이 144개다. 관측이 없는 날에도 분모를 유지한다.
            selected, *seen = db.execute(f"""
                SELECT count(*) * 144, {totals}
                FROM active_days a JOIN map_{key} m ON a.station_no=m.station_no {sd}
                LEFT JOIN daily_counts c ON c.station_no=m.neighbor_station_no AND c.day=a.day
                {dc}
            """).fetchone()
            for minutes, observed in zip(WINDOWS, seen, strict=True):
                coverage[f"{key}_{direction}_sum_{minutes}m"] = {
                    "selected_neighbor_slots": selected,
                    "observed_neighbor_slots": observed or 0,
                }
    return coverage


def neighbor_join(key: str) -> str:
    """각 대여소 묶음에서 키당 한 행으로 줄인 뒤 결합해 방식 간 행 증식을 막는다."""
    sums = []
    for direction in DIRECTIONS:
        for minutes in WINDOWS:
            value = f"sum(r.{direction}_last_{minutes}m)"
            if key == "dc":
                value += f" FILTER (WHERE m.direction='{direction}')"
            # SUM은 관측한 0을 보존하고 해당 구간에 유효한 이웃이 없으면 NULL이다.
            sums.append(f"({value})::BIGINT AS {key}_{direction}_sum_{minutes}m")
    sd_key = ", m.snapshot_month" if key == "sd" else ""
    sd_start = "AND r.prediction_at_kst >= m.available_from" if key == "sd" else ""
    sd_join = "AND sd.snapshot_month=s.snapshot_month" if key == "sd" else ""
    return f"""
        LEFT JOIN (
            SELECT m.station_no, r.prediction_at_kst {sd_key}, {", ".join(sums)}
            FROM map_{key} m JOIN recent_counts r ON r.station_no=m.neighbor_station_no
            WHERE m.station_no BETWEEN ? AND ? {sd_start}
            GROUP BY m.station_no, r.prediction_at_kst {sd_key}
        ) {key} ON {key}.station_no=s.station_no
            AND {key}.prediction_at_kst=t.prediction_at_kst {sd_join}
    """
