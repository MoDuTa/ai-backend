"""Compare flow predictions against zero demand and preceding weeks' demand."""

import json
import re
from contextlib import contextmanager
from datetime import date, timedelta

import numpy as np
import pandas as pd

from ai_backend.core.paths import DAEJEON, RegionPaths
from ai_backend.features.data_versions import checksum
from ai_backend.features.registry import RENTAL_COUNTS
from ai_backend.storage.inputs import input_path
from ai_backend.training.flow_errors import FlowErrors
from ai_backend.training.inventory_benchmarks import HISTORY_DAYS
from ai_backend.training.monthly_checkpoint import history_months

METHODS = ("model", "zero_demand", "historical_mean")
VERSION = "recorded_56d_v4"


def saved_provenance(comparison: dict, monthly: dict, region: str) -> dict:
    """Keep the calculation version and complete per-evaluation-month input hashes."""
    version, inputs = comparison.get("version"), comparison.get("inputs")
    if (
        not isinstance(version, str)
        or not version.strip()
        or not isinstance(inputs, dict)
        or not inputs
        or inputs.keys() != monthly.keys()
    ):
        return {}
    identity_files = (
        {"identity", "identity_manifest", "rekey_manifest"}
        if region == DAEJEON
        else set()
    )
    for month, sources in inputs.items():
        if not isinstance(sources, dict) or not identity_files <= sources.keys():
            return {}
        history = sources.keys() - identity_files
        if not history or not history.issubset(history_months(month)):
            return {}
        if any(
            not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)
            for digest in sources.values()
        ):
            return {}
    return {"version": version, "inputs": inputs}


def matches_station_identity(features, digest):
    """데이터셋 생성 시 저장한 대여소 식별표 해시와 대조한다."""
    try:
        manifest = json.loads(features.with_name("manifest.json").read_bytes())
        versions = {
            source["sha256"]
            for source in manifest["source_versions"]
            if source["path"].endswith("/station_identity_v1/station_identity.parquet")
        }
        return bool(manifest.get("station_identity")) and versions == {digest}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return False


def matches_rekey_release(month, files, versions, release):
    """대전 식별표와 실제로 읽을 과거 실적이 동일한 재정제 판본인지 확인한다."""
    if release is None or release.get("identity_sha256") != versions["identity"]:
        return False
    trips = release.get("trip_checksums")
    if not isinstance(trips, dict):
        return False
    # 최초 평가에서도 명세에 등록된 월이 동기화되지 않으면 부분 평균을 쓰지 않는다.
    for key in history_months(month):
        if (key in trips) != (key in files):
            return False
        if key in files and trips[key] != versions[key]:
            return False
    return True


def history_files(month, region, drive, rental_dir):
    if region == DAEJEON:
        if drive is None:
            return {}
        bike = RegionPaths(drive, region).processed / "bike"
        identity = bike / "station_identity_v1" / "station_identity.parquet"
        if not identity.is_file() or not identity.with_name("manifest.json").is_file():
            return {}
        folder = bike / "rental_10min"
    else:
        identity = None
        folder = rental_dir or (input_path(drive, RENTAL_COUNTS) if drive else None)
    if folder is None:
        return {}
    tables = {
        key: path
        for key in history_months(month)
        if (path := folder / f"{key}.parquet").is_file()
    }
    if tables and identity is not None:
        tables.update(
            identity=identity, identity_manifest=identity.with_name("manifest.json")
        )
        tables["rekey_manifest"] = bike / "station_rekey_v1" / "manifest.json"
    return tables


def history_versions(files, drive):
    """보정 명세는 경로와 게시 상태를 확인한 사본만 평가 전후 해시에 포함한다."""
    versions = {
        key: checksum(path) for key, path in files.items() if key != "rekey_manifest"
    }
    if "rekey_manifest" not in files:
        return versions, None

    from ai_backend.features.daejeon_monthly import rekey_snapshot

    try:
        _, release, digest = rekey_snapshot(drive, files["rekey_manifest"])
    except (OSError, ValueError, TypeError):
        # 재개 시 이미 확인한 월별 실적의 판본은 보존한다.
        return versions, None
    versions["rekey_manifest"] = digest
    return versions, release


@contextmanager
def demand_history(db, files, month, horizon, *, identity_hash=None):
    """Create one profile keyed by station, weekday and 10-minute slot."""
    if not files:
        yield False
        return
    cutoff = date.fromisoformat(f"{month}-01")
    start = cutoff - timedelta(days=HISTORY_DAYS)
    identity = files.get("identity")
    months = [key for key in history_months(month) if key in files]
    paths = [str(files[key]) for key in months]
    aliases = ""
    station = "ltrim(trim(x.station_no::VARCHAR), '0')"
    if identity is not None:
        from ai_backend.preprocessing.daejeon_rekey import aliases_at, identities

        ids = identities(identity, expected_hash=identity_hash)
        current = aliases_at(ids, pd.Period(month, freq="M") - 1)
        rows = [
            (key, str(raw), str(alias))
            for key in months
            if pd.Period(key, freq="M") in ids
            for raw, alias in ids[pd.Period(key, freq="M")]
            .map(current)
            .dropna()
            .items()
        ]
        db.register(
            "demand_history_aliases",
            pd.DataFrame(rows, columns=["month", "raw", "station_no"], dtype="string"),
        )
        aliases = """JOIN demand_history_aliases a
            ON a.raw=x.station_no AND a.month=strftime(x.bucket_start_kst, '%Y-%m')"""
        station = "a.station_no"
    try:
        windows = []
        averages = []
        widths = {
            width
            for lower, upper in horizon.intervals
            for width in (upper - lower, upper)
        }
        for width in sorted(widths):
            window = f"""(PARTITION BY station_no ORDER BY t
                RANGE BETWEEN CURRENT ROW AND INTERVAL '{width - 10} minutes' FOLLOWING)"""
            for direction in ("rental", "return"):
                key = f"{direction}_{width}"
                windows.append(
                    f"""CASE WHEN count(*) OVER {window} = {width // 10}
                          AND t + INTERVAL '{width} minutes' <= ?::DATE
                         THEN sum({direction}_count) OVER {window} END AS {key}"""
                )
        # t는 구간 시작이다. 같은 폭의 누적·후속 구간도 예측 기준 시각이 달라
        # 요일·시간대 평균을 내기 전에 56일 하한을 각각 적용한다.
        for target in horizon.flow_metrics:
            direction, lower, upper = target.split("_")
            width = int(upper) - int(lower)
            averages.append(
                f"avg({direction}_{width}) FILTER "
                f"(WHERE t >= ?::DATE + INTERVAL '{lower} minutes') AS {target}"
            )
        db.execute(
            f"""
            CREATE TEMP TABLE demand_history AS
            WITH bins AS (
                SELECT {station} AS station_no, bucket_start_kst AS t,
                       max(rental_count) AS rental_count, max(return_count) AS return_count
                FROM read_parquet(?) x {aliases}
                WHERE t >= ?::DATE AND t < ?::DATE
                  AND t = time_bucket(INTERVAL '10 minutes', t)
                GROUP BY 1, 2
                HAVING count(*)=1 AND min(rental_count)>=0 AND min(return_count)>=0
            ), windows AS (
                SELECT station_no, t, {", ".join(windows)} FROM bins
            )
            SELECT station_no, isodow(t) AS weekday, hour(t)*6 + minute(t)//10 AS slot,
                   {", ".join(averages)}
            FROM windows GROUP BY 1, 2, 3
            """,
            [paths, start, cutoff, *([cutoff] * len(windows)), *([start] * len(averages))],
        )
        yield True
    finally:
        db.execute("DROP TABLE IF EXISTS demand_history")
        if identity is not None:
            db.unregister("demand_history_aliases")


def score_keys(horizon):
    return {
        f"demand/{key}/{method}": FlowErrors()
        for key in horizon.flow_metrics
        for method in METHODS
    }


def add_comparison(scores, key, actual, prediction, history):
    candidates = int(np.isfinite(actual).sum())
    common = np.isfinite(actual) & np.isfinite(history)
    for method, estimate in zip(
        METHODS,
        (prediction[common], np.zeros(common.sum()), history[common]),
        strict=True,
    ):
        scores[f"demand/{key}/{method}"].add_pairs(actual[common], estimate, candidates)


def comparison(scores, horizon):
    report = {}
    for key in horizon.flow_metrics:
        methods = {name: scores[f"demand/{key}/{name}"].report() for name in METHODS}
        model = methods["model"]
        report[key] = {
            "methods": methods,
            "mae_improvement_pct": {
                name: (baseline["mae"] - model["mae"]) / baseline["mae"] * 100
                if baseline["mae"]
                else None
                for name, baseline in methods.items()
                if name != "model"
            },
        }
    return report
