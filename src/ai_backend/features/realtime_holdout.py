"""실시간 재고 회고 평가 전용 피처. 학습셋과 분리하고 결측 입력을 명시한다."""

import argparse
import gzip
import json
import os
import re
from datetime import date, timedelta
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pyarrow as pa
import pyarrow.parquet as pq

from ai_backend.collection.rows import page_rows
from ai_backend.core.paths import DAEJEON, SEOUL, RegionPaths
from ai_backend.duckdb_config import monthly_input_connection
from ai_backend.features.data_versions import checksum
from ai_backend.features.monthly_context import calendar_columns, load_holidays
from ai_backend.features.monthly_inputs import (
    CAPACITY_JOIN,
    SRTM_JOIN,
    WEATHER_LAG_MINUTES,
    pressure_sql,
    station_query,
)
from ai_backend.features.sharing_policy import (
    restricted,
    run_local_only,
    srtm_local_only,
)
from ai_backend.local_job import local_job
from ai_backend.preprocessing.publication import commit_directory
from ai_backend.preprocessing.realtime_month import WEATHER_SCHEMA
from ai_backend.scratch import scratch_root
from ai_backend.storage.filesystem import FileStore
from ai_backend.storage.inputs import input_key
from ai_backend.training.model_c_data import feature_columns
from ai_backend.training.realtime_inventory import (
    evaluation_month,
    list_sets,
    verify_selected_set,
)

SCHEMA = "realtime-features-v1"
WEATHER = {
    "T1H": ("temperature_c", -80, 60),
    "RN1": ("precipitation_1h_mm", 0, 1000),
    "REH": ("relative_humidity_pct", 0, 100),
    "WSD": ("wind_speed_ms", 0, 150),
    "PTY": ("precipitation_type", 0, 7),
}


def weather_rows(archives):
    """Drive에서 받은 날짜별 ZIP을 직접 읽는다. 예보와 다른 제품은 거부한다."""
    for archive in archives:
        with ZipFile(archive) as z:
            for entry in z.infolist():
                if entry.is_dir():
                    continue
                if (
                    not re.fullmatch(
                        r"(?:observation/)?\d{4}-\d{2}-\d{2}/\d{4}/\d+_\d+\.json\.gz",
                        entry.filename,
                    )
                    or entry.file_size > 1_000_000
                ):
                    raise ValueError(f"실황 원본 경로 확인 필요 · {entry.filename}")
                with z.open(entry) as stream, gzip.GzipFile(fileobj=stream) as raw:
                    data = json.loads(raw.read(2_000_000))
                if data["schema_version"] != 1 or not data["pages"]:
                    raise ValueError(f"실황 형식 오류 · {entry.filename}")
                for page in data["pages"]:
                    for row in page_rows("weather/observation", page):
                        if row["collected_at"].tzinfo is None:
                            raise ValueError("기상 수신 시각에 시간대가 없습니다.")
                        if row["category"] in WEATHER:
                            yield row


def stage_weather(db, rows):
    db.register("observations", pa.Table.from_pylist(list(rows), schema=WEATHER_SCHEMA))
    # 값 검사를 통과한 행만 수신 시각 계산에 참여한다.
    valid = []
    fields = []
    for key, (name, lo, hi) in WEATHER.items():
        extra = " AND v IN (0,1,2,3,5,6,7)" if key == "PTY" else ""
        valid.append(f"(category='{key}' AND v BETWEEN {lo} AND {hi}{extra})")
        fields.append(f"""max(v) FILTER (WHERE category='{key}') AS {name},
            min(received) FILTER (WHERE category='{key}') AS {name}_received,
            min(conflict_at) FILTER (WHERE category='{key}') AS {name}_conflict_at""")
    # 같은 값의 재수신은 무시하고, 다른 정상값이 도착한 시각부터만 결측 처리한다.
    db.execute(f"""
        CREATE TEMP TABLE weather AS
        WITH parsed AS (
            SELECT nx,ny,base_datetime::TIMESTAMP AS observed,category,
                   collected_at::TIMESTAMP AS received, try_cast(value AS FLOAT) AS v
            FROM observations WHERE collected_at >= base_datetime
        ), receipts AS (
            SELECT nx,ny,observed,category,v,min(received) AS received
            FROM parsed WHERE {" OR ".join(valid)}
            GROUP BY nx,ny,observed,category,v
        ), first_value_per_key AS (
            SELECT *, lead(received) OVER by_time AS conflict_at
            FROM receipts
            WINDOW by_time AS (PARTITION BY nx,ny,observed,category ORDER BY received,v)
            QUALIFY row_number() OVER by_time = 1
        )
        SELECT nx,ny,observed,{",".join(fields)} FROM first_value_per_key
        GROUP BY nx,ny,observed
    """)


def _stations(db, region, start, files):
    if region == SEOUL:
        db.execute(
            "CREATE TEMP TABLE sites AS "
            + station_query(coordinates=True)
            + """
            , t AS (SELECT * FROM snapshots WHERE available_on <= ? ORDER BY snapshot_month DESC LIMIT 1)
            SELECT s.station_no,s.snapshot_month, s.nx::INTEGER AS nx,s.ny::INTEGER AS ny,
                   capacity.rack_count::INTEGER AS rack_count, srtm.elevation_m AS srtm_elevation_m
            FROM stations s JOIN t USING(snapshot_month)
        """
            + CAPACITY_JOIN
            + SRTM_JOIN,
            [files["stations"], start, files["capacity"], files["height"]],
        )
    else:
        db.execute(
            """CREATE TEMP TABLE sites AS
            WITH snapshots AS (SELECT * FROM read_parquet(?) WHERE month_end_exclusive_kst <= ?),
            latest AS (SELECT * FROM snapshots
                WHERE snapshot_month=(SELECT max(snapshot_month) FROM snapshots)
                  AND NOT excluded_from_trips)
            SELECT s.station_no,s.snapshot_month,s.nx::INTEGER AS nx,s.ny::INTEGER AS ny,
                   i.model_station_id,e.elevation_m AS srtm_elevation_m
            FROM latest s JOIN read_parquet(?) i USING(snapshot_month,station_no)
            LEFT JOIN read_parquet(?) e ON e.station_no=s.station_no
              AND e.snapshot_month=s.snapshot_month AND e.available_from<=?
              AND e.elevation_status='ok' AND abs(e.latitude-s.latitude)<1e-8
              AND abs(e.longitude-s.longitude)<1e-8
            WHERE i.available_from_kst<=? AND nullif(trim(i.model_station_id),'') IS NOT NULL
        """,
            [files["stations"], start, files["ids"], files["height"], start, start],
        )
    count, distinct, snapshot = db.execute(
        "SELECT count(*),count(DISTINCT station_no),max(snapshot_month) FROM sites"
    ).fetchone()
    if not count or count != distinct:
        raise ValueError("대여소 기준판이 없거나 번호가 중복됩니다.")
    return snapshot, count


def _inputs(drive, region, year):
    layout = RegionPaths(drive, region)
    if region == SEOUL:
        bike = drive / input_key(drive, "processed/bike/seoul", layout=layout)
        weather = drive / input_key(drive, "processed/weather", layout=layout)
        terrain = drive / input_key(drive, "raw/terrain", layout=layout)
    else:
        bike = layout.processed / "bike"
        weather = layout.processed / "weather"
        terrain = layout.raw / "terrain"
    height = bike / "station_elevation/srtm/station_elevation.parquet"
    files = {
        "holidays": layout.calendar / f"holiday/{year}.json",
        "pressure": weather / f"sea_level_pressure_hourly/{year}.parquet",
        "height": height,
        "height_info": height.with_name("manifest.json"),
        "raw_info": terrain / "srtm/SRTMGL1.003/manifest.json",
    }
    if region == SEOUL:
        files.update(
            stations=bike / "station/station_weather_grid_snapshots.csv",
            capacity=bike / "station/station_capacity_snapshots.csv",
        )
    else:
        files.update(
            stations=bike / "station_basics/monthly/monthly.parquet",
            ids=bike / "station_identity_v1/station_identity.parquet",
            ids_info=bike / "station_identity_v1/manifest.json",
        )
    store = FileStore(drive)
    return {k: store.checked(p) for k, p in files.items()}


def verify_sources(files, region):
    def read(key):
        return json.loads(files[key].read_text(encoding="utf-8-sig"))

    report = read("height_info")
    raw = read("raw_info")
    if srtm_local_only(tuple(files.values())) or any(
        m.get("region") != region or m.get("product") != "SRTMGL1.003"
        for m in (report, raw)
    ):
        raise ValueError("팀 공유가 허용된 NASA SRTM 원본과 정제 명세가 필요합니다.")
    digests = {key: checksum(path) for key, path in files.items()}
    if (
        report["sha256"] != digests["height"]
        or digests["stations"] not in report["inputs"].values()
    ):
        raise ValueError("대여소와 고도 판본이 다릅니다.")
    tiles = {p["file"]: p["sha256"] for p in raw["files"]}
    matched = {
        Path(k).name: v for k, v in report["inputs"].items() if k.endswith(".hgt.zip")
    }
    if not matched or any(tiles.get(k) != v for k, v in matched.items()):
        raise ValueError("NASA SRTM 원본 타일 체크섬 불일치")
    for name, digest in matched.items():
        if checksum(files["raw_info"].with_name(name)) != digest:
            raise ValueError("NASA SRTM 원본 파일이 변경됐습니다.")
    if region == DAEJEON and read("ids_info")["source_sha256"] != digests["stations"]:
        raise ValueError("대전 학습용 ID 판본 불일치")
    return digests


def write_inputs(db, model, start, end, files, rows, path):
    db.execute("SET TimeZone='Asia/Seoul'")
    snap, n = _stations(db, model.region, start, files)
    load_holidays(db, Path(files["holidays"]))
    stage_weather(db, rows)
    if "pressure" in files:
        db.execute(
            "CREATE TEMP TABLE pressure AS "
            + pressure_sql(108 if model.region == SEOUL else 133),
            [files["pressure"], start, end],
        )
    else:
        # 새해의 ASOS 자료가 늦어져도 이후 시각이나 전년도 기압을 대신 넣지 않는다.
        db.execute(
            "CREATE TEMP TABLE pressure(observed_at_kst TIMESTAMP, sea_level_pressure_hpa FLOAT)"
        )
    db.execute(
        f"""CREATE TEMP TABLE times AS SELECT ts AS prediction_at_kst, ts::DATE AS day,
               date_trunc('hour', ts)-INTERVAL '{WEATHER_LAG_MINUTES} minutes' AS observed
               FROM range(?::TIMESTAMP,?::TIMESTAMP,INTERVAL '10 minutes') slots(ts)""",
        [start, end],
    )
    # 평가 기간의 전체 격자를 먼저 만든다. 실측 유무와 미래 재고로 피처 행을 고르지 않는다.
    columns = [
        "s.station_no",
        "t.prediction_at_kst",
        "s.snapshot_month",
        "s.nx",
        "s.ny",
        "isodow(t.day)::UTINYINT AS weekday",
        "(hour(t.prediction_at_kst)*6+minute(t.prediction_at_kst)//10)::UTINYINT AS slot_10min",
        *calendar_columns(("month", "season", "weekend")),
        "h.name IS NOT NULL AS is_holiday",
        "h.name AS holiday_name",
        "coalesce(h.substitute,false) AS is_substitute_holiday",
        "s.srtm_elevation_m",
        "p.sea_level_pressure_hpa",
        "s.rack_count" if model.region == SEOUL else "s.model_station_id",
    ]
    for name, _, _ in WEATHER.values():
        columns.append(
            f"""CASE WHEN w.{name}_received <= t.prediction_at_kst
                AND (w.{name}_conflict_at IS NULL OR t.prediction_at_kst < w.{name}_conflict_at)
                THEN w.{name} END AS {name}"""
        )
    sql = f"""SELECT {",".join(columns)} FROM sites s CROSS JOIN times t
        LEFT JOIN holidays h ON t.day=h.day
        LEFT JOIN pressure p ON p.observed_at_kst=t.observed
        LEFT JOIN weather w ON s.nx=w.nx AND s.ny=w.ny AND t.observed=w.observed"""
    provided = set(db.sql(sql).columns)
    absent = [k for k in model.columns if k not in provided]
    if not all(
        re.fullmatch("[a-z][a-z0-9_]*", k) and not restricted(k) for k in model.columns
    ):
        raise ValueError("허용되지 않은 입력 열입니다.")
    projection = ["prediction_at_kst", "snapshot_month"]
    if "station_no" not in model.columns:
        projection.append("station_no")
    projection.extend(
        f'NULL::FLOAT AS "{k}"' if k in absent else f'"{k}"' for k in model.columns
    )
    db.sql(
        f"SELECT {','.join(projection)} FROM ({sql}) ORDER BY station_no,prediction_at_kst"
    ).write_parquet(str(path), compression="zstd")
    counts = db.execute(
        "SELECT count(*),"
        + ",".join(f'count("{k}")' for k in model.columns)
        + " FROM read_parquet(?)",
        [str(path)],
    ).fetchone()
    if counts[0] != n * (end - start).days * 144:
        raise ValueError("피처 키 중복 또는 누락")
    return {
        "rows": counts[0],
        "station_snapshot": snap,
        "stations": n,
        "unavailable_columns": absent,
        "null_counts": {
            k: counts[0] - v for k, v in zip(model.columns, counts[1:], strict=True)
        },
    }


def feature_root(drive, city):
    return FileStore(drive).checked(RegionPaths(drive, city).evaluation / SCHEMA)


def feature_id(info):
    fields = {key: value for key, value in info.items() if key != "id"}
    return "rf-" + sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:20]


def require_shareable_model(model):
    """이전 모델도 원본 Study가 로컬 전용이면 제한 평가 자료를 공유할 수 없다."""
    if model.region not in (SEOUL, DAEJEON) or run_local_only(model.manifest):
        raise ValueError("공유 가능한 서울·대전 모델을 선택하세요.")


def _matches_limited_model(model, month, info):
    """목록과 실행에서 같은 명세를 비교한다. 실제 Parquet 열은 실행 시 확인한다."""
    return (
        isinstance(info, dict)
        and info.get("schema") == SCHEMA
        and info.get("evaluation_kind") == "limited_retrospective"
        and info.get("region") == model.region
        and info.get("profile") == model.profile
        and info.get("month") == month
        and info.get("feature_columns") == list(model.columns)
        and info.get("feature_groups", []) == list(model.training_features or ())
    )


def check_limited_features(model, path, month, info):
    """제한 평가는 공통 학습셋의 부분집합이므로 저장 모델의 실제 입력 전부와 대조한다."""
    require_shareable_model(model)
    if not _matches_limited_model(model, month, info) or feature_columns(
        [path]
    ) != tuple(model.columns):
        raise ValueError("제한 평가의 지역·월·모델 피처 조합이 다릅니다.")


def limited_choices(drive, model, meta):
    """같은 재고 판본과 모델 입력 계약을 쓰는 제한 평가만 별도로 노출한다."""
    if run_local_only(model.manifest):
        return {}
    root = feature_root(drive, model.region)
    result = {}
    month = meta["start"][:7]
    for folder in sorted(root.glob("rf-*")):
        try:
            parquet = FileStore(root).checked(folder / month / "features.parquet")
            manifest = FileStore(root).checked(parquet.with_name("manifest.json"))
            info = json.loads(manifest.read_text(encoding="utf8"))
            if (
                not _matches_limited_model(model, month, info)
                or info["set"] != meta["id"]
                or info["start"] != meta["start"]
                or info["end"] != meta["end"]
                or not parquet.is_file()
                or info["id"] != folder.name
                or feature_id(info) != info["id"]
                or not info["rows"] > 0
                or set(info["null_counts"]) != set(model.columns)
                or any(not 0 <= n <= info["rows"] for n in info["null_counts"].values())
            ):
                continue
            missing = len(info["unavailable_columns"])
            result[str(parquet)] = (
                f"제한 평가 · 미확보 {missing}개 열 · 기준판 {info['station_snapshot']} · {folder.name}"
            )
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return result


def _score_context(drive, model, meta, path):
    if str(path) not in limited_choices(drive, model, meta):
        raise ValueError("공유 평가 입력 판본이 바뀌었습니다.")
    root = feature_root(drive, model.region)
    score = FileStore(root).checked(
        path.parent.parent / f"metrics-{model.version}.json"
    )
    info = json.loads(path.with_name("manifest.json").read_text(encoding="utf8"))
    expected = {
        "model": model.identity,
        "model_run": model.version,
        "region": model.region,
        "set": meta["id"],
        "start": meta["start"],
        "end": meta["end"],
        "inventory_sha256": meta["inventory_sha256"],
        "features_sha256": info["features_sha256"],
        "feature_id": info["id"],
        "evaluation_kind": "limited_retrospective",
        "null_counts": info["null_counts"],
        "feature_rows": info["rows"],
        "unavailable_columns": info["unavailable_columns"],
        "station_snapshot": info["station_snapshot"],
    }
    if (
        checksum(path) != info["features_sha256"]
        or feature_id(info) != path.parent.parent.name
    ):
        raise ValueError("공유 평가 입력 판본이 바뀌었습니다.")
    return score, expected


def _checked_score(report, expected):
    if not isinstance(report, dict) or any(
        report.get(k) != v for k, v in expected.items()
    ):
        raise ValueError("저장한 결과의 모델·피처·실측 판본이 다릅니다.")
    return report


def shared_score(drive, model, meta, path):
    """다른 PC가 남긴 점수는 같은 모델·실측·피처일 때만 연다."""
    score, expected = _score_context(drive, model, meta, path)
    report = _checked_score(json.loads(score.read_text(encoding="utf8")), expected)
    verify_selected_set(drive, model.region, meta)
    return report


def publish_shared_score(drive, model, meta, path, report):
    """완성된 제한 평가만 게시하고, 동시 실행 시에도 먼저 게시된 결과를 보존한다."""
    require_shareable_model(model)
    score, expected = _score_context(drive, model, meta, path)
    _checked_score(report, expected)
    with TemporaryDirectory(dir=score.parent, prefix=".score-") as temp:
        staged = Path(temp) / score.name
        staged.write_text(
            json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf8"
        )
        try:
            # Q04 결과 게시와 같은 방식으로 기존 파일을 교체하지 않는다.
            if os.name == "nt":
                staged.rename(score)
            else:
                os.link(staged, score)
        except FileExistsError:
            previous = _checked_score(
                json.loads(score.read_text(encoding="utf8")), expected
            )
            return previous["evaluation_id"]
    return report["evaluation_id"]


def publish_features(
    drive, model, set_id, archives, *, daily_weather=None, reference=None
):
    require_shareable_model(model)
    meta = list_sets(drive, model.region)[set_id]
    month = evaluation_month(model, meta)
    start = date.fromisoformat(meta["start"])
    end = date.fromisoformat(meta["end"]) + timedelta(days=1)
    files = _inputs(reference or drive, model.region, start.year)
    if daily_weather is not None:
        if archives or start + timedelta(days=1) != end:
            raise ValueError("일별 정제 실황은 하루치 평가셋에만 연결합니다.")
        if not files["pressure"].exists():
            del files["pressure"]
        files["daily_weather"] = daily_weather
    with local_job(), TemporaryDirectory(dir=scratch_root()) as tmp:
        path = Path(tmp) / "features.parquet"
        digests = verify_sources(files, model.region)
        zips = [checksum(p) for p in archives]
        print("대여소 기준판·달력·기상 결합", flush=True)
        with monthly_input_connection() as db:
            # 같은 입력의 재실행에서 Parquet의 행 순서와 판본 ID를 유지한다.
            db.execute("SET threads=1")
            rows = weather_rows(archives)
            if daily_weather is not None:
                rows = pq.read_table(daily_weather, schema=WEATHER_SCHEMA).to_pylist()
                if any(row["product"] != "observation" for row in rows):
                    raise ValueError("기상 실황 자료만 사용할 수 있습니다.")
            report = write_inputs(
                db,
                model,
                start,
                end,
                {k: str(v) for k, v in files.items()},
                rows,
                path,
            )
        if digests != {k: checksum(v) for k, v in files.items()} or zips != [
            checksum(p) for p in archives
        ]:
            raise ValueError("생성 중 원본이 바뀌었습니다.")
        info = {
            "schema": SCHEMA,
            "evaluation_kind": "limited_retrospective",
            "region": model.region,
            "profile": model.profile,
            "month": month,
            "set": set_id,
            "start": meta["start"],
            "end": meta["end"],
            "feature_columns": list(model.columns),
            "feature_groups": list(model.training_features or ()),
            "reference_run": model.version,
            "features_sha256": checksum(path),
            "source_sha256": digests,
            "weather_zip_sha256": zips,
            "weather_lag_minutes": WEATHER_LAG_MINUTES,
            "elevation_product": "SRTMGL1.003",
            **report,
        }
        check_limited_features(model, path, month, info)
        if (
            not report["stations"]
            or report["null_counts"].get("srtm_elevation_m") == report["rows"]
        ):
            raise ValueError("대여소·고도 연결 실패")
        info["id"] = feature_id(info)
        root = feature_root(drive, model.region)
        root.mkdir(parents=True, exist_ok=True)
        dest = FileStore(root).child(info["id"])
        if not dest.exists():
            with TemporaryDirectory(dir=root, prefix=".prep-") as tmp_dir:
                staged = Path(tmp_dir) / info["id"]
                (staged / month).mkdir(parents=True)
                copyfile(path, staged / month / path.name)
                (staged / month / "manifest.json").write_text(
                    json.dumps(info, indent=2), encoding="utf8"
                )
                if checksum(staged / month / path.name) != info["features_sha256"]:
                    raise ValueError("게시 중 평가 입력 체크섬이 달라졌습니다.")
                commit_directory(staged, dest)
        if (
            checksum(dest / month / path.name) != info["features_sha256"]
            or json.loads((dest / month / "manifest.json").read_text(encoding="utf8"))
            != info
        ):
            raise ValueError("공유 평가 입력 판본이 다릅니다.")
        return dest / month / path.name


def main():
    from ai_backend.training.model_catalog import read_model_run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("drive", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("set_id")
    parser.add_argument("weather_zip", nargs="+", type=Path)
    args = parser.parse_args()
    model = read_model_run(args.model, "공유 Drive")
    print(publish_features(args.drive, model, args.set_id, args.weather_zip))


if __name__ == "__main__":
    main()
