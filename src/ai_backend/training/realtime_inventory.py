"""Prepare and score a versioned holdout of observed 10-minute bicycle inventory."""

import argparse
import json
import re
from datetime import date, datetime, timedelta
from functools import partial
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from uuid import uuid4

from ai_backend.collection.sources import KST
from ai_backend.core.paths import DAEJEON, SEOUL, RegionPaths
from ai_backend.duckdb_config import monthly_input_connection
from ai_backend.features.data_versions import checksum
from ai_backend.features.monthly_quality import read_report
from ai_backend.preprocessing.publication import commit_directory
from ai_backend.preprocessing.realtime_month import convert
from ai_backend.scratch import scratch_root
from ai_backend.storage.filesystem import FileStore
from ai_backend.training.prediction_horizons import (
    SUPPORTED_HORIZONS,
    PredictionHorizon,
)

SCHEMA = "realtime-inventory-v1"
SET_ID = re.compile(r"rt-[0-9a-f]{24}")
STOCK = "inventory.parquet"


def _root(drive: Path, region: str) -> Path:
    if region not in (SEOUL, DAEJEON) or not drive.is_dir():
        raise ValueError("공유 Drive 경로와 지역을 확인하세요.")
    return FileStore(drive).checked(RegionPaths(drive, region).evaluation / SCHEMA)


def _identity(meta: dict) -> str:
    fields = ("schema", "region", "start", "end", "source_sha256", "inventory_sha256")
    identity = {key: meta[key] for key in fields}
    return (
        "rt-" + sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]
    )


def _dates(start: date, end: date) -> None:
    if end < start or start.strftime("%Y-%m") != end.strftime("%Y-%m"):
        raise ValueError("같은 달 안에서 시작일과 종료일을 선택하세요.")
    if end >= datetime.now(KST).date():
        raise ValueError("한국 시각으로 수집이 끝난 날짜까지만 선택하세요.")


def read_set(folder: Path, region: str, *, verify=False) -> dict:
    if not SET_ID.fullmatch(folder.name):
        raise ValueError("실측 평가셋 ID를 확인하세요.")
    store = FileStore(folder.parent)
    meta = read_report(store.checked(folder / "manifest.json"), preserve_io=True)
    try:
        if (
            meta["schema"] != SCHEMA
            or meta["region"] != region
            or meta["id"] != folder.name
            or _identity(meta) != folder.name
            or not all(
                re.fullmatch(r"[0-9a-f]{64}", meta[key])
                for key in ("inventory_sha256", "source_sha256")
            )
            or type(meta["rows"]) is not int
            or meta["rows"] <= 0
            or type(meta["slots"]) is not int
            or not 2 <= meta["slots"] <= meta["rows"]
        ):
            raise ValueError("실측 평가셋 명세를 확인하세요.")
        _dates(date.fromisoformat(meta["start"]), date.fromisoformat(meta["end"]))
    except (KeyError, TypeError) as exc:
        raise ValueError("실측 평가셋 명세가 불완전합니다.") from exc
    stock = store.checked(folder / STOCK)
    if not stock.is_file() or (verify and checksum(stock) != meta["inventory_sha256"]):
        raise ValueError("실측 파일이 누락됐거나 체크섬이 다릅니다.")
    return meta


def verify_selected_set(drive: Path, region: str, meta: dict) -> None:
    """목록 조회 이후 변경된 명세나 실측 파일을 선택한 평가셋에서만 확인한다."""
    if not SET_ID.fullmatch(meta["id"]):
        raise ValueError("실측 평가셋 ID를 확인하세요.")
    folder = FileStore(_root(drive, region)).child(meta["id"])
    if read_set(folder, region, verify=True) != meta:
        raise ValueError("실측 평가셋 명세가 바뀌었습니다. 목록을 새로고침하세요.")


def list_sets(drive: Path, region: str) -> dict[str, dict]:
    root = _root(drive, region)
    sets = {}
    for folder in root.glob("rt-*"):
        try:
            sets[folder.name] = read_set(folder, region)
        except (ValueError, OSError):
            continue  # 동기화 중인 파일은 선택할 수 없다.
    return dict(
        sorted(sets.items(), key=lambda item: (item[1]["end"], item[0]), reverse=True)
    )


def publish_inventory(
    source: Path,
    drive: Path,
    region: str,
    start: date,
    end: date,
    *,
    progress=print,
    include_midnight=False,
) -> dict:
    """Publish only station-level stock counts and timestamps to the evaluation folder."""
    _dates(start, end)
    root = _root(drive, region)
    month = start.strftime("%Y-%m")
    with TemporaryDirectory(dir=scratch_root()) as tmp:
        scratch = Path(tmp)
        if source.is_dir():
            progress(f"{region} {month} 재고 원본 정제")
            parquet, _ = convert(
                source,
                f"{region}/inventory",
                month,
                scratch,
                inventory_dates=(start, end),
            )
        else:
            if source.parent.name != "inventory" or source.parent.parent.name != region:
                raise ValueError(
                    "정제본은 <지역>/inventory/<월>.parquet 경로를 사용하세요."
                )
            parquet = source
        original = checksum(parquet)
        stock = scratch / STOCK
        progress("대여소별 재고 수신 시각과 중복 확인")
        # 시각 t에 알 수 있는 재고만 연결한다. 수신 뒤 처음 돌아오는 10분
        # 기준시각에 배정하므로 10분보다 오래된 재고를 이어 채우지 않는다.
        with monthly_input_connection() as db:
            db.execute("SET TimeZone = 'Asia/Seoul'")
            db.execute("SET threads=1")
            db.execute(
                """
                CREATE TEMP TABLE received_stock AS
                WITH source AS (
                    SELECT trim(station_no) AS station_no,
                           greatest(collected_at, observed_at)::TIMESTAMP AS available_at,
                           bike_count
                    FROM read_parquet(?)
                    WHERE region = ? AND source = ? AND collected_at IS NOT NULL
                      AND nullif(trim(station_no), '') IS NOT NULL AND bike_count >= 0
                      AND (observed_at IS NULL OR observed_at <= collected_at)
                )
                SELECT station_no, to_minutes(10) +
                       time_bucket(INTERVAL '10 minutes', available_at - INTERVAL '1 microsecond')
                       AS prediction_at_kst, available_at, bike_count
                FROM source
                WHERE available_at >= ?::TIMESTAMP AND available_at < ?::DATE
                """,
                [
                    str(parquet),
                    region,
                    "seoul_open_data" if region == SEOUL else "tashu",
                    datetime.combine(start, datetime.min.time())
                    - timedelta(minutes=10 if include_midnight else 0),
                    end + timedelta(days=1),
                ],
            )
            db.sql(
                """
                WITH latest AS (
                    SELECT station_no, prediction_at_kst, available_at, bike_count
                    FROM received_stock
                    WHERE prediction_at_kst >= ?::DATE AND prediction_at_kst < ?::DATE
                    QUALIFY available_at = max(available_at) OVER (
                        PARTITION BY station_no, prediction_at_kst
                    )
                )
                SELECT station_no, prediction_at_kst, available_at, min(bike_count) AS bike_count
                FROM latest
                GROUP BY station_no, prediction_at_kst, available_at
                HAVING min(bike_count) = max(bike_count)
                ORDER BY prediction_at_kst, station_no
                """,
                params=[start, end + timedelta(days=1)],
            ).write_parquet(str(stock), compression="zstd")
            rows, slots = db.execute(
                "SELECT count(*), count(DISTINCT prediction_at_kst) FROM read_parquet(?)",
                [str(stock)],
            ).fetchone()
            has_pairs = db.execute(
                """
                SELECT EXISTS (
                    SELECT 1 FROM read_parquet(?) a
                    CROSS JOIN (VALUES (30), (60), (120)) h(minutes)
                    JOIN read_parquet(?) b ON a.station_no = b.station_no
                     AND b.prediction_at_kst = a.prediction_at_kst + to_minutes(h.minutes)
                )
                """,
                [str(stock), str(stock)],
            ).fetchone()[0]
        if checksum(parquet) != original:
            raise ValueError("정제 중 원본 재고 파일이 바뀌었습니다.")
        if not has_pairs:
            raise ValueError(
                "선택한 기간에 같은 대여소의 30·60·120분 실측 쌍이 없습니다."
            )
        meta = {
            "schema": SCHEMA,
            "region": region,
            "start": start.isoformat(),
            "end": end.isoformat(),
            "source_sha256": original,
            "inventory_sha256": checksum(stock),
            "rows": rows,
            "slots": slots,
        }
        meta["id"] = _identity(meta)
        root.mkdir(parents=True, exist_ok=True)
        dest = FileStore(root).child(meta["id"])
        progress(f"{slots:,}회차 · {rows:,}행 Drive 공유")
        if not dest.exists():
            with TemporaryDirectory(dir=root, prefix=".prepare-") as staging:
                staged = Path(staging) / meta["id"]
                staged.mkdir()
                copyfile(stock, staged / STOCK)
                (staged / "manifest.json").write_text(
                    json.dumps(meta, indent=2), encoding="utf-8"
                )
                read_set(staged, region, verify=True)
                try:
                    commit_directory(staged, dest)
                except OSError:
                    if not dest.is_dir():
                        raise
        return read_set(dest, region, verify=True)


def prepare_realtime(source, drive, region, start, end, *, progress=print):
    from ai_backend.local_job import local_job

    with local_job():
        meta = publish_inventory(source, drive, region, start, end, progress=progress)
    return {"evaluation_id": meta["id"], **meta}


def evaluation_month(model, meta):
    from ai_backend.training.evaluate_model_c import model_selection_months

    if model.region != meta["region"]:
        raise ValueError("모델과 실측 평가셋의 지역이 다릅니다.")
    selection = model_selection_months(model)
    month = meta["start"][:7]
    if not model.training_months or not selection:
        raise ValueError("모델 학습 월과 검증·튜닝 월 기록을 확인하세요.")
    if month <= max((*selection, *model.training_months)):
        raise ValueError("모델 학습·검증·튜닝에 사용한 마지막 월 이후를 선택하세요.")
    return month


def score_stock(db, stock, forecasts, horizon):
    """Compare predicted net flow and unchanged inventory on identical observations."""
    db.execute("CREATE TEMP TABLE stock AS SELECT * FROM read_parquet(?)", [str(stock)])
    db.execute(
        "CREATE TEMP TABLE predictions AS SELECT * FROM read_parquet(?)",
        [str(forecasts)],
    )
    if db.execute(
        """SELECT 1 FROM predictions GROUP BY station_no, prediction_at_kst
           HAVING count(*) > 1 LIMIT 1"""
    ).fetchone():
        raise ValueError("모델 입력의 대여소·시각 키가 중복됩니다.")
    result = []
    for minutes in SUPPORTED_HORIZONS:
        if minutes > horizon.max_minutes:
            break
        intervals = PredictionHorizon(minutes).intervals
        net = "".join(f"+p.return_{a}_{b}-p.rental_{a}_{b}" for a, b in intervals)
        finite = " AND ".join(
            f"isfinite(p.{name})" for name in PredictionHorizon(minutes).targets
        )
        pairs, samples, mae, baseline = db.execute(
            f"""
            WITH observed AS (
                SELECT a.station_no, a.prediction_at_kst, a.bike_count AS initial,
                       b.bike_count AS actual
                FROM stock a JOIN stock b ON a.station_no = b.station_no
                 AND b.prediction_at_kst = a.prediction_at_kst + to_minutes(?)
            ), scored AS (
                SELECT initial, actual, CASE WHEN {finite}
                    THEN greatest(0, initial{net}) END AS estimate
                FROM observed LEFT JOIN predictions p USING (station_no, prediction_at_kst)
            )
            SELECT count(*), count(estimate), avg(abs(estimate-actual)),
                   avg(abs(initial-actual)) FILTER (WHERE estimate IS NOT NULL)
            FROM scored
            """,
            [minutes],
        ).fetchone()
        result.append(
            {
                "minutes": minutes,
                "observed_pairs": pairs,
                "scored": samples,
                "coverage": samples / pairs if pairs else None,
                "mae": mae,
                "unchanged_inventory_mae": baseline,
            }
        )
    if not any(item["scored"] for item in result):
        raise ValueError("기간 내 실측과 모델 입력에 공통 대여소·시각이 없습니다.")
    return result


def evaluate_realtime(
    model, drive: Path, set_id: str, features: Path, *, progress=print
):
    from ai_backend.local_job import local_job
    from ai_backend.training.evaluate_model_c import restore_target, snapshot_model
    from ai_backend.training.model_c_data import feature_columns
    from ai_backend.training.model_c_metrics import cache_predictions

    folder = FileStore(_root(drive, model.region)).child(set_id)
    with local_job(), TemporaryDirectory(dir=scratch_root()) as tmp:
        work = Path(tmp)
        meta = read_set(folder, model.region)
        month = evaluation_month(model, meta)
        progress("실측과 모델 피처를 고정하고 체크섬 확인")
        copyfile(folder / STOCK, work / STOCK)
        if checksum(work / STOCK) != meta["inventory_sha256"]:
            raise ValueError("Drive 실측 파일이 아직 동기화되지 않았거나 바뀌었습니다.")
        if features.parent.name != month or features.name != "features.parquet":
            raise ValueError("실측과 같은 월의 월별 피처를 선택하세요.")
        manifest = features.with_name("manifest.json")
        with monthly_input_connection() as db:
            # 원본 피처의 열·지역·조합을 확인하고 현재 평가 기간만 로컬에 고정한다.
            before = checksum(features)
            info = read_report(manifest, preserve_io=True)
            limited = info.get("evaluation_kind") == "limited_retrospective"
            if limited or "realtime-features-v1" in features.parts:
                from ai_backend.features.realtime_holdout import (
                    check_limited_features,
                    limited_choices,
                    require_shareable_model,
                )

                require_shareable_model(model)
                if (
                    not limited
                    or info.get("features_sha256") != before
                    or str(features) not in limited_choices(drive, model, meta)
                ):
                    raise ValueError("제한 평가 입력의 판본 또는 체크섬이 다릅니다.")
                check_limited_features(model, features, month, info)
            else:
                model.check_features(feature_columns([features]), month, info)
            if info.get("region", SEOUL) != model.region or info.get("month") != month:
                raise ValueError("모델과 피처의 지역·월이 일치해야 합니다.")
            private_features = work / "features.parquet"
            db.sql(
                """
                SELECT * FROM read_parquet(?)
                WHERE prediction_at_kst >= ?::DATE AND prediction_at_kst < ?::DATE
                """,
                params=[
                    str(features),
                    date.fromisoformat(meta["start"]),
                    date.fromisoformat(meta["end"]) + timedelta(days=1),
                ],
            ).write_parquet(str(private_features))
            if (
                checksum(features) != before
                or read_report(manifest, preserve_io=True) != info
            ):
                raise ValueError("평가 피처가 준비 중에 변경됐습니다.")
            saved = snapshot_model(model, work / "model")
            if limited:
                # 목록을 연 뒤에 모델의 공유 정책이 변경됐을 수도 있다.
                require_shareable_model(saved)
            progress("저장 모델로 30·60·120분 재고 채점")
            predictions, _ = cache_predictions(
                db,
                work,
                private_features,
                None,
                partial(restore_target, db, saved, 2),
                saved.horizon.targets,
            )
            prediction_time = datetime.now(KST).isoformat()
            prediction_hash = checksum(predictions)
            progress("예측 결과 고정 완료 · 실측 재고와 대조")
            results = score_stock(db, work / STOCK, predictions, saved.horizon)
        report = {
            "evaluation_id": f"realtime-{uuid4().hex[:12]}",
            "model": saved.identity,
            "set": meta["id"],
            "region": meta["region"],
            "start": meta["start"],
            "end": meta["end"],
            "features_sha256": before,
            "prediction_created_at": prediction_time,
            "prediction_sha256": prediction_hash,
            "inventory_sha256": meta["inventory_sha256"],
            "model_run": model.version,
            "evaluation_kind": "limited_retrospective" if limited else "retrospective",
            "unavailable_columns": info.get("unavailable_columns", []),
            "feature_rows": info.get("rows") if limited else None,
            "null_counts": info.get("null_counts") if limited else None,
            "station_snapshot": info.get("station_snapshot"),
            "feature_id": info.get("id"),
            "metrics": results,
        }
        if limited:
            from ai_backend.features.realtime_holdout import publish_shared_score

            progress("제한 평가 결과를 Drive에 공유")
            try:
                shared_id = publish_shared_score(drive, model, meta, features, report)
                if shared_id != report["evaluation_id"]:
                    report["previous_shared_id"] = shared_id
            except (OSError, ValueError, KeyError, TypeError) as exc:
                # Drive 권한이나 동기화 문제로도 이번에 계산한 점수는 확인할 수 있다.
                report["sharing_error"] = str(exc)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("drive", type=Path)
    parser.add_argument("region", choices=(SEOUL, DAEJEON))
    parser.add_argument("start", type=date.fromisoformat)
    parser.add_argument("end", type=date.fromisoformat)
    args = parser.parse_args()
    print(
        json.dumps(
            prepare_realtime(args.source, args.drive, args.region, args.start, args.end)
        )
    )


if __name__ == "__main__":
    main()
