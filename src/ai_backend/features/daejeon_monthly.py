"""타슈의 전월 기준판과 기록 기반 정답에 NASA 고도와 SD·OD·DC 피처를 연결한다."""

import json
import shutil
from datetime import timedelta
from hashlib import sha256

import duckdb

from ai_backend.features.daejeon_context import (
    EmptyMonth,
    discover_context,
    stage_context,
)
from ai_backend.features.daejeon_periods import split
from ai_backend.features.data_versions import checksum
from ai_backend.features.monthly_context import write_station_batches
from ai_backend.features.monthly_inputs import WEATHER_LAG_MINUTES
from ai_backend.features.monthly_quality import check_keys, read_report
from ai_backend.features.neighbor_usage import neighbor_join
from ai_backend.features.regions import DAEJEON
from ai_backend.features.registry import (
    CATALOG_SOURCES,
    DAEJEON_PROFILE_SOURCE,
    DAEJEON_SOURCES,
    GROUP_OUTPUT_COLUMNS,
    NEIGHBOR_GROUPS,
)
from ai_backend.features.sharing_policy import restricted_file
from ai_backend.preprocessing.daejeon_dc_mapping import BASIS, CASE, MIN_HOURS
from ai_backend.preprocessing.daejeon_srtm import STATION_META, STATIONS
from ai_backend.preprocessing.publication import PENDING
from ai_backend.preprocessing.seoul_srtm import PRODUCT, RAW
from ai_backend.storage.filesystem import CheckedFile, FileStore
from ai_backend.storage.inputs import input_path
from ai_backend.training.build_targets import RECORDED_TARGET_BASIS
from ai_backend.training.prediction_horizons import DEFAULT_HORIZON, PredictionHorizon


def source_path(root, key, month):
    pattern = CATALOG_SOURCES[DAEJEON][key].pattern
    return input_path(root, pattern.replace("????-??", month).format(month=month))


def manifest(path, *, snapshot=None):
    if (path.parent / PENDING).exists():
        raise ValueError("대전 정제 결과를 게시 중입니다. 완료 후 다시 확인하세요.")
    return _daejeon_report(path, read_report(snapshot or path, preserve_io=True))


def _daejeon_report(path, info):
    if not isinstance(info, dict) or info.get("region") != DAEJEON:
        raise ValueError(
            f"대전 자료의 지역과 manifest를 확인하세요. {path.parent.name}"
        )
    return info


def mapping(record, key):
    value = record.get(key)
    if isinstance(value, dict):
        return value
    raise ValueError(f"대전 manifest의 {key} 항목을 확인하세요.")


def rekey_manifest(root, release, *, boundary=None):
    """보정 명세 파일만 Drive 내부 연결을 허용하고 검증한 실제 판본을 후속 단계에 넘긴다."""
    source, report, _ = rekey_snapshot(root, release, boundary=boundary)
    return source, report


def rekey_snapshot(root, release, *, boundary=None):
    """생성과 평가에서 같은 경로를 검증하고, 읽은 명세와 그 바이트의 해시를 반환한다."""
    boundary = boundary or root.resolve(strict=True)
    if release.parent.resolve(strict=True) != boundary / release.parent.relative_to(root):
        raise ValueError("대전 보정 폴더에 연결 경로를 사용할 수 없습니다.")
    resolved = release.resolve(strict=True)
    if not resolved.is_relative_to(boundary) or restricted_file(resolved.relative_to(boundary)):
        raise ValueError("대전 보정 명세는 공유 가능한 Drive 내부 파일이어야 합니다.")
    source = root / resolved.relative_to(boundary)
    snapshot = CheckedFile.capture(source, resolved)
    if (release.parent / PENDING).exists() or (source.parent / PENDING).exists():
        raise ValueError("대전 보정 결과를 게시 중입니다. 완료 후 다시 확인하세요.")
    with snapshot.open() as stream:
        raw = stream.read()
    report = _daejeon_report(source, json.loads(raw.decode("utf-8")))
    if release.resolve(strict=True) != resolved:
        raise ValueError("조회 도중 대전 보정 명세의 연결 대상이 변경됐습니다.")
    return source, report, sha256(raw).hexdigest()


def identity_version(root, month, station_meta, station_info):
    table = source_path(root, "station_identity", month)
    receipt = table.with_name("manifest.json")
    release = table.parent.parent / "station_rekey_v1" / "manifest.json"
    # 두 폴더가 모두 없는 이전 자료만 종전 방식으로 사용할 수 있다.
    if not table.parent.exists() and not release.parent.exists():
        return (), {}
    source, report = rekey_manifest(root, release)
    return (table, receipt, source), validate_identity(
        table, receipt, report, month, station_meta, station_info
    )


def identity_snapshot(paths, hashes, scratch, month, station_meta):
    # 연결된 명세가 다른 폴더나 이름을 써도 임시 사본은 보정본 전용 경로에 둔다.
    table, receipt, _ = paths
    copies = (
        scratch / table.parent.name / table.name,
        scratch / receipt.parent.name / receipt.name,
        scratch / "station_rekey_v1/manifest.json",
    )
    for source, expected, copy in zip(paths, hashes, copies, strict=True):
        copy.parent.mkdir(exist_ok=True)
        shutil.copyfile(source, copy)
        if checksum(copy) != expected:
            raise ValueError("대전 내부 ID 입력이 생성 중 변경됐습니다.")
    validate_identity(
        copies[0], copies[1], manifest(copies[2]), month, station_meta, manifest(station_meta)
    )
    return copies


def validate_identity(table, receipt, report, month, station_meta, station_info):
    info = manifest(receipt)
    digest = checksum(table)
    if (
        report.get("version") != "station_rekey_v1"
        or report.get("identity_sha256") != digest
        or mapping(mapping(info, "outputs"), table.name).get("sha256") != digest
        or info.get("source_manifest_sha256") != checksum(station_meta)
        or info.get("source_sha256")
        != mapping(mapping(station_info, "outputs"), "monthly/monthly.parquet").get("sha256")
        or mapping(report, "trip_checksums") != mapping(station_info, "trip_checksums")
        or month not in report["trip_checksums"]
    ):
        raise ValueError("대전 내부 ID·기준판·재정제본 판본이 다릅니다.")
    return mapping(report, "outputs")


def corrected(path, version, outputs):
    if not version:
        return path
    # 보정 표의 위치는 명세의 연결 대상과 무관하게 내부 ID 표를 기준으로 정한다.
    folder = version[0].parent.parent / "station_rekey_v1"
    relative = path.relative_to(folder.parent)
    if relative.as_posix() not in outputs:
        return path
    replacement = folder / relative
    for item in (replacement, replacement.with_name("manifest.json")):
        if outputs.get(item.relative_to(folder).as_posix()) != checksum(item):
            raise ValueError(f"대전 내부 ID 보정본의 체크섬 불일치 · {relative}")
    return replacement


def target_path(root, month, horizon: PredictionHorizon):
    targets = source_path(root, "targets", month)
    if horizon != DEFAULT_HORIZON:
        # 기존 model_c_recorded_v1은 그대로 사용하고 확장 정답은 별도 폴더에서 읽는다.
        version = targets.parent.parent
        targets = (
            version.with_name(f"{version.name}_{horizon.storage_key}")
            / month
            / targets.name
        )
    return targets


def target_files(root, month, horizon: PredictionHorizon):
    targets = target_path(root, month, horizon)
    target_meta = targets.with_name("manifest.json")
    if not targets.is_file() or not target_meta.is_file():
        raise FileNotFoundError(
            f"대전 {month} {horizon.max_minutes}분 정답 또는 manifest가 없습니다."
        )
    info = manifest(target_meta)
    if info.get("max_minutes", DEFAULT_HORIZON.max_minutes) != horizon.max_minutes:
        raise ValueError("타슈 정답의 최대 예측 시간이 일치하지 않습니다.")
    if info.get("gap_policy") != "within_split":
        raise ValueError("타슈 정답을 분할별 공백 기준으로 다시 생성하세요.")
    return targets, target_meta


def validate_prebuilt(release, month, version, digest):
    """월별 표와 명세가 함께 바뀌어도 최상위 발행 기록의 판본을 따른다."""
    report = manifest(release)
    identity = checksum(version[0]) if version else None
    if report.get("identity_sha256") != identity:
        raise ValueError("타슈 확장 정답과 내부 ID의 판본이 다릅니다.")
    if not digest or mapping(mapping(report, "outputs"), month).get("sha256") != digest:
        raise ValueError(f"{month} 타슈 확장 정답과 최상위 manifest의 체크섬이 다릅니다.")
    return report


def recorded_months(period, last):
    """같은 분할 안에서는 월말 정답에 다음 달 실기록도 필요하다."""
    if period < last and split(str(period)) == split(str(period + 1)):
        return (period, period + 1)
    return (period,)


def augmentation_available(root, month, base, *, boundary=None):
    """60분 정답과 월 경계까지 필요한 실적이 모두 있어야 증강할 수 있다."""
    import pandas as pd

    if not base.is_file() or not base.with_name("manifest.json").is_file():
        return False
    path = source_path(root, "rentals", month)
    receipt = FileStore(root).checked(
        path.with_name("manifest.json"),
        f"대전 {month} 10분 실적 명세에 연결 경로를 사용할 수 없습니다. "
        "rental_10min 경로에 실제 폴더를 사용하고 실적과 같은 판본의 "
        "manifest.json을 실제 파일로 복원한 뒤 다시 시도하세요.",
    )
    if not path.is_file() or not receipt.is_file():
        return False
    expected = (boundary or root.resolve(strict=True)) / receipt.relative_to(root)
    snapshot = CheckedFile.capture(receipt, expected)
    first, last = map(pd.Period, manifest(receipt, snapshot=snapshot)["range"])
    period = pd.Period(month)
    return first < period <= last and all(
        path.with_name(f"{m}.parquet").is_file() for m in recorded_months(period, last)
    )


def discover(
    root, start, requested=None, *, horizon: PredictionHorizon = DEFAULT_HORIZON,
    target_mode: str | None = None, strict=False,
):
    month = start.strftime("%Y-%m")
    prior = (start - timedelta(days=1)).strftime("%Y-%m")
    files, errors = {}, {}
    extended = False
    stations = source_path(root, "monthly_stations", month)
    station_meta = stations.parent.parent / "manifest.json"
    targets = source_path(root, "targets", month)
    try:
        if not stations.is_file() or not station_meta.is_file():
            raise ValueError("타슈 전월 기준판 또는 manifest가 없습니다.")
        station_info = manifest(station_meta)
        if not mapping(station_info, "trip_checksums").get(prior):
            raise ValueError("타슈 전월 기준판의 거래 판본이 없습니다.")
        version, outputs = identity_version(root, month, station_meta, station_info)
        if version:
            files["station_identity"] = version
        files["stations"] = (stations, station_meta)
    except (OSError, ValueError) as exc:
        errors["stations"] = errors["srtm_elevation"] = str(exc)
        return files, errors, extended
    try:
        # 보정 대상으로 지정된 달은 보정본이 없을 때 원래 번호의 정답을 대신 쓰지 않는다.
        base = targets
        if target_mode != "prebuilt" and version:
            if targets.relative_to(version[0].parent.parent).as_posix() in outputs:
                base = source_path(root, "id_targets", month)
            try:
                extended = augmentation_available(root, month, base)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                # 30·60분 A는 10분 실적을 읽지 않는다. 증강 오류로 기준 정답을 숨기지 않는다.
                if horizon.max_minutes == 120 or target_mode == "augmented":
                    raise
                errors["daejeon_estimates"] = str(exc)
        if target_mode == "augmented" and not extended:
            raise ValueError(f"{month} 기존 증강 정답의 60분 기준 정답 또는 10분 실적이 없습니다.")
        if version and (horizon.max_minutes != 120 or extended):
            # 내부 ID 보정본은 첫 60분을 고정하고, 마지막 구간은 같은 판본의 실적으로 생성한다.
            targets = corrected(targets, version, outputs)
        else:
            targets, meta = target_files(root, month, horizon)
            if horizon.max_minutes == 120:
                release = targets.parent.parent / "manifest.json"
                validate_prebuilt(release, month, version, manifest(meta).get("sha256"))
                files["prebuilt_release"] = (release,)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        errors["rentals"] = str(exc)
        return files, errors, extended
    target_meta = targets.with_name("manifest.json")
    if targets.is_file() and target_meta.is_file():
        try:
            if manifest(target_meta).get("gap_policy") != "within_split":
                raise ValueError("타슈 정답을 분할별 공백 기준으로 다시 생성하세요.")
            files["rentals"] = (targets, target_meta)
        except (OSError, ValueError) as exc:
            errors["rentals"] = str(exc)
    discover_context(root, start, requested, files, errors, station_info,
                     source_path(root, DAEJEON_PROFILE_SOURCE, month), strict=strict)
    # 고도는 이웃의 최근 이용량 파일이 없는 월에도 독립적으로 사용할 수 있다.
    if "stations" in files and (requested is None or "srtm_elevation" in requested):
        table, tile = (
            source_path(root, k, month) for k in DAEJEON_SOURCES["srtm_elevation"]
        )
        paths = (
            table,
            table.with_name("manifest.json"),
            tile,
            tile.with_name("manifest.json"),
        )
        try:
            with duckdb.connect() as db:
                stage_elevation(db, files["stations"], paths, start)
        except (OSError, ValueError, duckdb.Error) as exc:
            if strict and table.is_file() and not isinstance(exc, EmptyMonth):
                raise
            errors["srtm_elevation"] = str(exc)
        else:
            files["srtm_elevation"] = paths
    # 세 방법은 직전 실적을 공유한다. 한 매핑이 빠져도 다른 방법은 선택할 수 있다.
    groups = [k for k in NEIGHBOR_GROUPS if requested is None or k in requested]
    want_recent = requested is None or "recent_usage" in requested
    if not groups and not want_recent:
        return files, errors, extended
    recent = source_path(root, "recent", month)
    try:
        recent = corrected(recent, version, outputs)
        common = (recent, recent.with_name("manifest.json"))
        if "stations" not in files or "rentals" not in files:
            raise ValueError("최근 이용량의 기준판·정답 판본을 확인할 수 없습니다.")
        target_info = manifest(files["rentals"][1])
        with duckdb.connect() as db:
            usage = check_usage(
                db,
                common,
                start,
                (start + timedelta(days=32)).replace(day=1),
                station_info,
                target_info,
            )
    except (OSError, ValueError, duckdb.Error) as exc:
        if strict and recent.is_file():
            raise
        errors.update(dict.fromkeys(groups, str(exc)))
        if want_recent:
            errors["recent_usage"] = str(exc)
        return files, errors, extended
    if want_recent:
        files["recent_usage"] = common
    for key in groups:
        _, source = DAEJEON_SOURCES[key]
        edges = source_path(root, source, month)
        try:
            edges = corrected(edges, version, outputs)
            paths = (*common, edges, edges.with_name("manifest.json"))
            with duckdb.connect() as db:
                db.execute(
                    """CREATE TEMP TABLE stations AS SELECT station_no FROM read_parquet(?)
                           WHERE snapshot_month=? AND month_end_exclusive_kst=?::TIMESTAMP
                           AND NOT excluded_from_trips""",
                    [str(stations), prior, start],
                )
                stage_map(db, paths, key, start, usage, station_info)
        except (OSError, ValueError, duckdb.Error) as exc:
            if strict and edges.is_file():
                raise
            errors[key] = str(exc)
        else:
            files[key] = paths
    return files, errors, extended


def stage_elevation(db, station_paths, paths, start):
    """선택 검사와 실제 생성에 동일한 기준판·출처·적용일 검사를 사용한다."""
    stations, station_meta = station_paths
    table, report, tile, receipt = paths
    if not all(p.is_file() for p in paths):
        raise ValueError("대전 NASA 고도 원본·정제본 또는 검증 기록이 없습니다.")
    info, raw = manifest(report), manifest(receipt)
    sources = raw.get("files")
    if (
        info.get("product") != PRODUCT
        or raw.get("product") != PRODUCT
        or raw.get("requested_tiles") != ["N36E127"]
        or not isinstance(sources, list)
        or len(sources) != 1
        or not isinstance(sources[0], dict)
        or sources[0].get("file") != tile.name
        or info.get("unit") != "m"
    ):
        raise ValueError("대전 NASA SRTM 제품·타일·고도 단위를 확인하세요.")
    # 대전 정제 manifest의 경로는 regions/daejeon/을 기준으로 한다.
    tile_hash = checksum(tile)
    inputs = {
        STATIONS.as_posix(): checksum(stations),
        STATION_META.as_posix(): checksum(station_meta),
        (RAW / tile.name).as_posix(): tile_hash,
    }
    if (
        info.get("inputs") != inputs
        or sources[0].get("sha256") != tile_hash
        or info.get("sha256") != checksum(table)
    ):
        raise ValueError("대전 고도의 원본·기준판·정제본 체크섬이 일치하지 않습니다.")
    prior = (start - timedelta(days=1)).strftime("%Y-%m")
    # 직전 월의 동일 좌표만 사용한다. 결측을 0m로 바꾸거나 다른 월에서 보충하지 않는다.
    db.execute(
        """
        CREATE TEMP TABLE station_heights AS
        SELECT s.station_no, s.snapshot_month,
               CASE WHEN h.elevation_status='ok' AND h.source_tile='N36E127'
                         AND h.elevation_m <> -32768
                    THEN h.elevation_m END AS srtm_elevation_m
        FROM read_parquet(?) s JOIN read_parquet(?) h
          ON h.snapshot_month=s.snapshot_month AND h.station_no=s.station_no
         AND h.latitude=s.latitude AND h.longitude=s.longitude
         AND h.available_from=?::DATE
        WHERE s.snapshot_month=? AND s.month_end_exclusive_kst=?::TIMESTAMP
          AND NOT s.excluded_from_trips AND NOT h.excluded_from_trips
    """,
        [str(stations), str(table), start, prior, start],
    )
    count, unique, valid = db.execute("""
        SELECT count(*), count(DISTINCT station_no), count(srtm_elevation_m)
        FROM station_heights
    """).fetchone()
    if count != unique:
        raise ValueError("전월 대여소별 고도 키가 중복됩니다.")
    if not valid:
        raise EmptyMonth("전월 대여소 기준판에 적용할 수 있는 NASA 고도가 없습니다.")


def validate_recent(paths, start):
    recent, usage_meta = paths
    if not all(p.is_file() for p in paths):
        raise ValueError("해당 월의 최근 이용량 또는 검증 파일이 없습니다.")
    month = start.strftime("%Y-%m")
    prior = (start - timedelta(days=1)).strftime("%Y-%m")
    report = manifest(usage_meta)
    usage = mapping(mapping(report, "outputs"), month)
    sources = mapping(usage, "sources")
    if (
        usage.get("month") != month
        or usage.get("region") != DAEJEON
        or usage.get("basis") != "recorded"
        or usage.get("gap_policy") != "recorded_only"
        or not sources.get(prior + ".parquet")
        or not sources.get(recent.name)
        or usage.get("sha256") != checksum(recent)
    ):
        raise ValueError("타슈 최근 실적의 기준 월·입력 버전·체크섬을 확인하세요.")
    return {**usage, "input_manifest_sha256": report.get("input_manifest_sha256")}


def validate_map(key, paths, start, usage, stations):
    _, _, edges, edge_meta = paths
    if not edges.is_file() or not edge_meta.is_file():
        raise ValueError(f"해당 월의 {key.upper()} 매핑 또는 검증 파일이 없습니다.")
    info = manifest(edge_meta)
    month = start.strftime("%Y-%m")
    prior = (start - timedelta(days=1)).strftime("%Y-%m")
    if key in ("sd", "od"):
        row = mapping(mapping(info, "outputs"), edges.name)
        valid = (
            info.get("method") == key
            and info.get("default_limit") == 10
            and row.get("cutoff_exclusive_kst") == f"{start}T00:00:00"
            and row.get("sha256") == checksum(edges)
        )
        if key == "sd":
            valid = (
                valid
                and info.get("default_radius_m") == 1000
                and info.get("stations_sha256")
                == mapping(mapping(stations, "outputs"), "monthly/monthly.parquet").get(
                    "sha256"
                )
                and row.get("snapshot_month") == prior
            )
        else:
            # 초기에 12개월이 없으면 확보한 첫 달부터 직전 월까지만 사용한다.
            history = sorted(m for m in mapping(info, "inputs") if m < month)[-12:]
            # 이전 OD에는 월별 판본이 없어 동일한 원천 manifest로만 호환성을 확인합니다.
            origin = info.get("rental_manifest_sha256")
            if "trip_checksums" not in info:
                if not origin or origin != usage.get("input_manifest_sha256"):
                    raise ValueError("타슈 OD의 원천 거래 판본을 확인할 수 없습니다.")
            else:
                check_history(info, stations, history)
            if origin and origin != usage.get("input_manifest_sha256"):
                raise ValueError("타슈 OD와 최근 이용량의 원천 거래 판본이 다릅니다.")
            valid = (
                valid
                and info.get("history_months") == 12
                and history
                and row.get("history_end") == prior
                and history[-1] == prior
                and row.get("history_start") == history[0]
                and row.get("history_months") == len(history)
            )
        if not valid:
            raise ValueError(
                f"타슈 {key.upper()} 매핑의 기준·마감·체크섬을 확인하세요."
            )
        return info
    expected = {
        "apply_month": month,
        "case": CASE,
        "version": "V4",
        "default_basis": BASIS,
        "default_min_hours": MIN_HOURS,
        "min_correlation": 0.5,
        "top_k": 10,
        "history_end": prior,
        "cutoff_exclusive_kst": f"{start}T00:00:00",
    }
    if any(info.get(k) != v for k, v in expected.items()) or mapping(
        info, "outputs"
    ).get(edges.name) != checksum(edges):
        raise ValueError("타슈 DC 19번 매핑의 기준·마감·체크섬을 확인하세요.")
    if usage["sources"][prior + ".parquet"] != info.get("trip_sha256"):
        raise ValueError("타슈 DC 매핑과 최근 실적의 거래 판본이 다릅니다.")
    check_history(info, stations, mapping(info, "hourly_sha256"))
    return info


def check_history(info, stations, history):
    sources = mapping(info, "trip_checksums")
    current = mapping(stations, "trip_checksums")
    if (
        not history
        or not set(history) <= sources.keys()
        or any(not sources[m] or current.get(m) != sources[m] for m in history)
    ):
        raise ValueError("타슈 이웃 매핑과 기준판의 거래 판본이 다릅니다.")


def stage_dc(db, edges, info):
    db.execute("CREATE TEMP TABLE map_dc AS FROM read_parquet(?)", [str(edges)])
    # 서울의 720시간 조건과 분리한다. 제외 전 후보나 다른 실험 행은 허용하지 않는다.
    invalid = db.execute(
        """
        WITH checked AS (
            SELECT *, row_number() OVER (PARTITION BY station_no,direction
                ORDER BY correlation DESC, common_hours DESC, neighbor_station_no) AS expected_rank,
                count(*) OVER (PARTITION BY station_no,direction,neighbor_station_no) AS copies
            FROM map_dc
        )
        SELECT count(*), count(*) FILTER (WHERE (
            apply_month=? AND "case"=? AND version='V4' AND basis=? AND exclude_joint AND is_default
            AND direction IN ('rental','return') AND min_hours=? AND common_hours>=min_hours
            AND common_hours=hours_before-joint_estimated_hours_before
            AND correlation BETWEEN 0.5 AND 1.00000000001 AND station_no<>neighbor_station_no
            AND station_no IN (SELECT station_no FROM stations)
            AND neighbor_station_no IN (SELECT station_no FROM stations)
            AND rank=expected_rank AND rank BETWEEN 1 AND 10 AND copies=1
        ) IS NOT TRUE) FROM checked
    """,
        [info["apply_month"], CASE, BASIS, MIN_HOURS],
    ).fetchall()[0]
    if invalid != (info.get("links"), 0):
        raise ValueError(
            "대전 DC의 적용 월·대여소·순위·방향 또는 연결 수가 잘못됐습니다."
        )


def stage_sd_od(db, edges, start, key, info):
    row = info["outputs"][edges.name]
    params = [start.strftime("%Y-%m")]
    # 원본에는 20위까지 있다. 후보 전체에서 순위와 기본 선정 여부를 검사한다.
    if key == "sd":
        order = "distance_m"
        rule = """snapshot_month=? AND distance_m BETWEEN 0 AND 2000
                  AND station_no IN (SELECT station_no FROM stations)
                  AND neighbor_station_no IN (SELECT station_no FROM stations)
                  AND is_default=(rank<=10 AND distance_m<=1000)"""
        params.append(row["snapshot_month"])
    else:
        # OD에는 직전 월에 활동하지 않았던 과거 이동 상대도 있을 수 있다.
        order = "total_count DESC"
        rule = """history_start=? AND history_end=? AND total_count>0
                  AND outbound_count>=0 AND inbound_count>=0
                  AND total_count=outbound_count+inbound_count AND is_default=(rank<=10)"""
        params.extend([row["history_start"], row["history_end"]])
    db.execute(
        "CREATE OR REPLACE TEMP TABLE candidates AS FROM read_parquet(?)", [str(edges)]
    )
    counts = db.execute(
        f"""
        WITH checked AS (
            SELECT *, row_number() OVER (PARTITION BY station_no
                ORDER BY {order}, neighbor_station_no) AS expected_rank,
                count(*) OVER (PARTITION BY station_no, neighbor_station_no) AS copies
            FROM candidates
        )
        SELECT count(*), count(*) FILTER (WHERE is_default),
               count(*) FILTER (WHERE (apply_month=? AND station_no<>neighbor_station_no
                AND rank=expected_rank AND rank BETWEEN 1 AND 20 AND copies=1
                AND {rule}) IS NOT TRUE)
        FROM checked
    """,
        params,
    ).fetchone()
    if counts != (row.get("rows"), row.get("default_rows"), 0):
        raise ValueError(
            f"대전 {key.upper()}의 기간·이웃·순위·기본 선정 기준을 확인하세요."
        )
    # 서울과 공통인 이웃 집계 SQL에 전월 기준판의 적용 시각을 전달한다.
    if key == "sd":
        db.execute(
            "CREATE TEMP TABLE map_sd AS SELECT *, ?::DATE AS available_from FROM candidates WHERE is_default",
            [start],
        )
    else:
        db.execute("CREATE TEMP TABLE map_od AS FROM candidates WHERE is_default")


def check_usage(db, common, start, end, stations, target_info):
    prior = (start - timedelta(days=1)).strftime("%Y-%m")
    recent = common[0]
    usage = validate_recent(common, start)
    if usage["sources"][prior + ".parquet"] != mapping(stations, "trip_checksums").get(
        prior
    ) or usage["sources"][recent.name] != mapping(target_info, "sources").get(
        recent.name
    ):
        raise ValueError("기준판·직전 실적·정답의 거래 판본이 다릅니다.")
    check_keys(db, recent, start, end)
    return usage


def stage_map(db, paths, key, start, usage, stations):
    info = validate_map(key, paths, start, usage, stations)
    if key == "dc":
        stage_dc(db, paths[2], info)
    else:
        stage_sd_od(db, paths[2], start, key, info)


def stage_recent(db, inputs, selected, stations, target_info):
    common = inputs.files[selected[0] if selected else "recent_usage"][:2]
    usage = check_usage(db, common, inputs.start, inputs.end, stations, target_info)
    db.execute(
        "CREATE TEMP TABLE recent_counts AS FROM read_parquet(?)", [str(common[0])]
    )
    if not selected:
        return usage
    for key in selected:
        stage_map(db, inputs.files[key], key, inputs.start, usage, stations)
    db.execute(
        """CREATE TEMP TABLE active_days AS
        SELECT s.station_no, s.snapshot_month, d::DATE AS day FROM stations s
        CROSS JOIN range(?::DATE,?::DATE,INTERVAL '1 day') AS days(d)""",
        [inputs.start, inputs.end],
    ).fetchall()
    return usage


def target_snapshot(root, month, paths, release, hashes, scratch):
    """발견 후 바뀐 보정 대상과 보정 파일 두 개를 고정된 릴리스 기준으로 거부한다."""
    original = source_path(root, "targets", month)
    corrected_path = source_path(root, "id_targets", month)
    folder = source_path(root, "station_identity", month).parent.parent / "station_rekey_v1"
    outputs = mapping(manifest(release), "outputs")
    corrected_key = corrected_path.relative_to(folder).as_posix()
    if corrected_key not in outputs and paths[0] == original:
        return paths
    if paths[0] != corrected_path or any(
        outputs.get(p.relative_to(folder).as_posix()) != digest
        for p, digest in zip(paths, hashes, strict=True)
    ):
        raise ValueError("대전 내부 ID 보정 정답과 릴리스의 체크섬 불일치")
    return _station_snapshot(paths, hashes, scratch, label="보정 정답")


def _station_snapshot(paths, hashes, scratch, *, label="대여소 기준판"):
    """게시 중 교체됐다가 복원되는 원본 대신 출처와 해시가 같은 사본만 읽는다."""
    table, metadata = paths
    pending = metadata.parent / PENDING
    if pending.exists():
        raise ValueError(f"대전 {label}을 게시 중입니다. 완료 후 다시 실행하세요.")
    scratch.mkdir()
    copies = (scratch / table.name, scratch / metadata.name)
    for source, copy in zip(paths, copies, strict=True):
        shutil.copyfile(source, copy)
    if pending.exists() or tuple(checksum(path) for path in copies) != hashes:
        raise ValueError(
            f"대전 {label} 또는 검증 기록이 변경됐습니다. 다시 실행하세요."
        )
    return copies


def write_features(db, inputs, selected, path, *, station_hashes):
    start, end = inputs.start, inputs.end
    month = start.strftime("%Y-%m")
    prior = (start - timedelta(days=1)).strftime("%Y-%m")
    station_path, station_meta = _station_snapshot(
        inputs.files["stations"], station_hashes, path.parent / "station-snapshot"
    )
    targets, target_meta = inputs.files["rentals"]
    stations = manifest(station_meta)
    target_info = manifest(target_meta)
    if (
        target_info.get("month") != month
        or target_info.get("split", split(month)) != split(month)
        or target_info.get("target_basis") != RECORDED_TARGET_BASIS
        or target_info.get("gap_policy") != "within_split"
        or checksum(targets) != target_info.get("sha256")
        or station_hashes[0]
        != stations.get("outputs", {}).get("monthly/monthly.parquet", {}).get("sha256")
    ):
        raise ValueError(
            "타슈 전월 기준판 또는 기록 기반 학습 정답의 월·판본을 확인하세요."
        )
    # 당월 거래에서 알게 된 대여소와 좌표는 해당 월 피처에 사용하지 않는다.
    height_column = height_join = ""
    if "srtm_elevation" in selected:
        stage_elevation(
            db, (station_path, station_meta), inputs.files["srtm_elevation"], start
        )
        height_column = ", srtm_elevation_m"
        height_join = "LEFT JOIN station_heights USING (snapshot_month, station_no)"
    db.execute(
        f"""CREATE TEMP TABLE stations AS
        SELECT station_no,snapshot_month,nx,ny{height_column} FROM read_parquet(?) {height_join}
        WHERE snapshot_month=? AND month_end_exclusive_kst=?::TIMESTAMP
          AND NOT excluded_from_trips""",
        [str(station_path), prior, start],
    )
    n, unique = db.execute("""SELECT count(*),
        count(DISTINCT station_no) FROM stations""").fetchall()[0]
    if not n or n != unique:
        raise ValueError("타슈 전월 기준판이 없거나 대여소 키가 중복됩니다.")
    columns, join = height_column, ""
    if "station_identity" in inputs.files:
        # 기준판은 월 전체를 집계한 사후 자료다. 당월의 새 번호는 다음 달부터 쓴다.
        table, _, _ = inputs.files["station_identity"]
        db.execute(
            """CREATE TEMP TABLE station_ids AS
            SELECT station_no, model_station_id FROM read_parquet(?)
            WHERE snapshot_month=? AND available_from_kst=?::TIMESTAMP""",
            [str(table), prior, start],
        )
        count, matched, distinct = db.execute(
            """SELECT count(*), count(nullif(trim(model_station_id),'')),
                      count(DISTINCT model_station_id)
               FROM stations FULL JOIN station_ids USING(station_no)"""
        ).fetchall()[0]
        if (count, matched, distinct) != (n, n, n):
            raise ValueError("대전 전월 기준판과 학습용 대여소 ID가 일대일로 맞지 않습니다.")
        columns += ", i.model_station_id"
        join = " JOIN station_ids i ON i.station_no=s.station_no "
    neighbors = tuple(k for k in selected if k in NEIGHBOR_GROUPS)
    usage = None
    if neighbors or "recent_usage" in selected:
        usage = stage_recent(db, inputs, neighbors, stations, target_info)
    extra, context, profile = stage_context(db, inputs, selected, stations)
    columns += extra
    join += " " + context
    for key in neighbors:
        columns += ", " + ", ".join(f"{key}.{name}" for name in GROUP_OUTPUT_COLUMNS[key])
        join += neighbor_join(key)
    query = f"""
        WITH slots AS (
            SELECT ts AS prediction_at_kst, ts::DATE AS day,
                   isodow(ts)::UTINYINT AS weekday,
                   (hour(ts)*6 + minute(ts)//10)::UTINYINT AS slot_10min,
                   date_trunc('hour', ts) - INTERVAL '{WEATHER_LAG_MINUTES} minutes' AS observation_hour
            FROM range(?::TIMESTAMP,?::TIMESTAMP,INTERVAL '10 minutes') AS times(ts)
        )
        SELECT s.station_no,t.prediction_at_kst,s.snapshot_month,s.nx::INTEGER AS nx,
               s.ny::INTEGER AS ny,t.weekday,t.slot_10min
               {columns}
        FROM stations s CROSS JOIN slots t {join} WHERE true
    """
    numbers = db.execute("SELECT station_no FROM stations ORDER BY 1").fetchall()
    order = " ORDER BY s.station_no,t.prediction_at_kst"
    if inputs.unified_schema:
        from ai_backend.features.unified import project
        query = f"SELECT * FROM ({project(query, inputs.unified_schema, selected)}) s WHERE true"
        order = " ORDER BY s.station_no,s.prediction_at_kst"
    write_station_batches(db, path, numbers, query, [start, end], neighbors, order)
    return profile, usage
