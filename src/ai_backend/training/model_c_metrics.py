"""Score held-out flow labels and, where observed, actual station inventory."""

import sys
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ai_backend.features.registry import (
    INVENTORY_COUNTS,
    RENTAL_COUNTS,
    TARGET_EVIDENCE_FILES,
)
from ai_backend.scratch import scratch_root
from ai_backend.storage.inputs import input_path
from ai_backend.training import demand_baselines
from ai_backend.training.flow_errors import FlowErrors
from ai_backend.training.inventory_benchmarks import (
    HISTORY_DAYS,
    SAMPLE_BASIS_VERSION,
    InventoryScores,
    compare_methods,
    load_history,
)
from ai_backend.training.model_c_data import (
    BATCH_ROWS,
    TARGETS,
    feature_batch_rows,
    month_end,
)
from ai_backend.training.monthly_checkpoint import (
    InventorySnapshot,
    MonthlyCheckpoint,
    directory_files,
    inventory_inputs,
    inventory_paths,
    stage_inventory_inputs,
)
from ai_backend.training.prediction_horizons import DEFAULT_HORIZON, PredictionHorizon
from ai_backend.training.tuning_control import StopCheck

if TYPE_CHECKING:
    import lightgbm as lgb

FLOW_TARGETS = (*TARGETS, "rental_0_60", "return_0_60")
METRICS = (*FLOW_TARGETS, "inventory_60")
SELECTION_METRICS = ("mae", "mse", "rmse")
DEMAND_INPUT_ERRORS = (duckdb.Error, OSError, ValueError, KeyError, TypeError)
INVENTORY_BATCH_STATIONS = 200
INVENTORY_TIMES = """
    x.prediction_at_kst >= ?::DATE AND x.prediction_at_kst < ?::DATE
    AND x.prediction_at_kst < ?::DATE - INTERVAL '60 minutes'
    AND date_trunc('hour', x.prediction_at_kst)=x.prediction_at_kst
"""


@dataclass(frozen=True)
class ScoringFeatures:
    fields: str
    joins: str
    count: int
    predict: Callable[[pa.RecordBatch], dict[str, np.ndarray]]


def fill_feature_batch(batch: pa.RecordBatch, matrix: np.ndarray) -> None:
    """이미 할당된 float32 행렬에 Arrow 열을 직접 기록한다."""
    for index in range(matrix.shape[1]):
        matrix[:, index] = batch.column(index).to_numpy(zero_copy_only=False)


def feature_batch(batch: pa.RecordBatch, feature_count: int) -> np.ndarray:
    matrix = np.empty((batch.num_rows, feature_count), dtype=np.float32)
    fill_feature_batch(batch, matrix)
    return matrix


def normalize_selection_metric(metric: str = "mae") -> str:
    if (
        isinstance(metric, str)
        and (name := metric.strip().lower()) in SELECTION_METRICS
    ):
        return name
    raise ValueError(
        f"검증 지표는 {', '.join(SELECTION_METRICS).upper()} 중 하나를 선택하세요."
    )


def target_average(
    target_scores: Mapping, metric: str = "mae", horizon=DEFAULT_HORIZON
) -> float | None:
    """Equally weighted target scores. Missing rows or unrecorded legacy metrics are unranked."""
    metric = normalize_selection_metric(metric)
    values = []
    for key in horizon.targets:
        target = target_scores.get(key)
        if not isinstance(target, Mapping):
            return None
        count, value = target.get("samples"), target.get(metric)
        if type(count) is not int or count <= 0:
            return None
        if type(value) not in (int, float) or not 0 <= value <= sys.float_info.max:
            return None
        values.append(value)
    return float(mean(values))


def rank_reports[RunId: (int, str)](
    reports: Mapping[RunId, Mapping],
    metric: str = "mae",
) -> list[tuple[RunId, float]]:
    """Rank reports from a common evaluation cohort; break equal scores by trial or run ID."""
    metric = normalize_selection_metric(metric)
    scored = []
    for run_id, report in reports.items():
        if report.get("selection_unavailable_reason"):
            continue
        horizon = PredictionHorizon(report.get("max_minutes", 60))
        overall = report.get("overall")
        if (
            isinstance(overall, Mapping)
            and (score := target_average(overall, metric, horizon)) is not None
        ):
            scored.append((run_id, score))
    return sorted(scored, key=lambda item: (item[1], item[0]))


def lightgbm_scoring(
    fields: str,
    joins: str,
    count: int,
    models: dict[str, "lgb.Booster"],
    threads: int,
    *,
    tree_limit: int = 0,
) -> ScoringFeatures:
    def predict(batch: pa.RecordBatch) -> dict[str, np.ndarray]:
        matrix = feature_batch(batch, count)
        return {
            key: model.predict(
                matrix, num_threads=threads, num_iteration=tree_limit or None
            )
            for key, model in models.items()
        }

    return ScoringFeatures(fields, joins, count, predict)


def nonnegative_estimates(
    features: ScoringFeatures,
    batch: pa.RecordBatch,
) -> dict[str, np.ndarray]:
    estimates = {}
    for key, prediction in features.predict(batch).items():
        values = np.asarray(prediction, dtype=np.float64).reshape(-1)
        if len(values) != batch.num_rows or not np.isfinite(values).all():
            raise ValueError(f"모델이 유효한 예측값을 반환하지 않았습니다. {key}")
        estimates[key] = np.maximum(values, 0)
    return estimates


def score_flows(
    db: duckdb.DuckDBPyConnection,
    source: str,
    features: ScoringFeatures,
    horizon=DEFAULT_HORIZON,
    *,
    baseline_scores: dict[str, FlowErrors] | None = None,
    has_history: bool = False,
    check_stop: StopCheck | None = None,
) -> dict[str, FlowErrors]:
    scores = {key: FlowErrors() for key in horizon.flow_metrics}
    labels = ", ".join(f"x.target_{target}" for target in horizon.targets)
    joins = ""
    projection = ""
    if has_history:
        offsets = {int(key.split("_")[1]) for key in horizon.flow_metrics}
        for offset in sorted(offsets):
            ref = f"(x.prediction_at_kst + INTERVAL '{offset} minutes')"
            joins += f""" LEFT JOIN demand_history h{offset}
                ON h{offset}.station_no=x.station_no
                AND h{offset}.weekday=isodow({ref})
                AND h{offset}.slot=hour({ref})*6+minute({ref})//10 """
        for key in horizon.flow_metrics:
            offset = key.split("_")[1]
            projection += f", h{offset}.{key}"
    batches = db.sql(
        f"""SELECT {features.fields}, {labels}{projection}
             FROM read_parquet(?) x {features.joins} {joins}""",
        params=[source],
    )
    for batch in batches.to_arrow_reader(feature_batch_rows(features.count)):
        if check_stop:
            check_stop()
        estimates = nonnegative_estimates(features, batch)
        actuals = {
            key: np.asarray(
                batch.column(features.count + index).to_numpy(zero_copy_only=False),
                dtype=np.float64,
            )
            for index, key in enumerate(horizon.targets)
        }
        # 캐시의 LEFT JOIN이 추가한 전체 정답 결측 행은 후보에 포함하지 않는다.
        eligible = np.zeros(batch.num_rows, dtype=bool)
        for values in actuals.values():
            eligible |= np.isfinite(values)
        candidates = int(eligible.sum())
        if baseline_scores is not None:
            index = features.count + len(horizon.targets)
            history = {
                key: batch.column(index + i).to_numpy(zero_copy_only=False)
                if has_history else np.full(batch.num_rows, np.nan)
                for i, key in enumerate(horizon.flow_metrics)
            }
        for key in horizon.targets:
            scores[key].add_pairs(actuals[key], estimates[key], candidates)
            if baseline_scores is not None:
                demand_baselines.add_comparison(
                    baseline_scores, key, actuals[key], estimates[key], history[key]
                )
        for mode in ("rental", "return"):
            # 행별로 합산한 관측값과 예측값 간 오차를 계산한다. 결측은 뒤 누적 구간에도 유지된다.
            actual = actuals[f"{mode}_0_30"]
            prediction = estimates[f"{mode}_0_30"]
            for start, end in horizon.intervals[1:]:
                key = f"{mode}_{start}_{end}"
                actual = actual + actuals[key]
                prediction = prediction + estimates[key]
                cumulative = f"{mode}_0_{end}"
                scores[cumulative].add_pairs(actual, prediction, candidates)
                if baseline_scores is not None:
                    demand_baselines.add_comparison(
                        baseline_scores, cumulative, actual, prediction, history[cumulative]
                    )
    return scores


def _rack_count(path: Path) -> str:
    # 조합에 거치대 수가 없으면 최신 기준판을 소급하지 않는다.
    if "rack_count" in pq.read_schema(path).names:
        return "try_cast(x.rack_count AS DOUBLE)"
    return "NULL::DOUBLE"


def score_inventory(
    db: duckdb.DuckDBPyConnection,
    inventory_dir: Path | None,
    feature_source: Path,
    month: str,
    cutoff: date,
    features: ScoringFeatures,
    scores: InventoryScores,
    *,
    use_history: bool,
    minutes: int = 60,
    require_stock: bool = False,
    require_next_stock: bool | None = None,
) -> None:
    if minutes not in (60, 120):
        raise ValueError("재고 평가는 60분 또는 120분만 지원합니다.")
    times_filter = INVENTORY_TIMES.replace("60 minutes", f"{minutes} minutes")
    following = month_end(month)
    first = date.fromisoformat(f"{month}-01")
    times = [first, following, cutoff]
    # 대여소별로 나눠 정각 키 중복 검사와 재고 결합 시의 최대 메모리를 제한한다.
    # 모든 배치의 후보 집계가 끝나야 분모가 확정된다. 이후 실측 조회 실패와 구분한다.
    scores.candidates = None
    scores.sample_basis = None
    starts_empty = scores.model.samples == 0
    stations = db.execute(
        f"""
        SELECT DISTINCT station_no FROM read_parquet(?) x
        WHERE {times_filter} ORDER BY station_no
        """,
        [str(feature_source), *times],
    ).fetchall()
    if stations and stations[-1][0] is None:
        raise ValueError(f"{month} 재고 평가에 대여소 번호가 없는 행이 있습니다.")
    ranges = [
        (
            stations[i][0],
            stations[min(i + INVENTORY_BATCH_STATIONS, len(stations)) - 1][0],
        )
        for i in range(0, len(stations), INVENTORY_BATCH_STATIONS)
    ]
    candidates = 0
    for lo, hi in ranges:
        counts, unique = db.execute(
            f"""
            SELECT count(*), count(DISTINCT (station_no, prediction_at_kst))
            FROM read_parquet(?) x
            WHERE {times_filter} AND station_no BETWEEN ? AND ?
            """,
            [str(feature_source), *times, lo, hi],
        ).fetchall()[0]
        if counts != unique:
            raise ValueError(f"{month} 재고 평가에 중복 대여소·정각 키가 있습니다.")
        candidates += counts
    scores.candidates = candidates
    stock_path = (
        inventory_dir / f"{month}.parquet" if inventory_dir is not None else None
    )
    if stock_path is None or not stock_path.is_file():
        if require_stock:
            raise FileNotFoundError(
                f"{month} 확인된 실측 재고 파일에 접근할 수 없습니다. {stock_path}"
            )
        return
    # 종료 재고는 시점 관측값이다. 다음 달 00:00은 평가 기간 내부의 월 경계에만 사용한다.
    files = [str(inventory_dir / f"{month}.parquet")]
    if following < cutoff and require_next_stock is not False:
        next_stock = inventory_dir / f"{following:%Y-%m}.parquet"
        if next_stock.is_file():
            files.append(str(next_stock))
        elif require_next_stock:
            raise FileNotFoundError(
                f"{month} 월말 평가에 필요한 다음 달 재고 파일에 접근할 수 없습니다. {next_stock}"
            )
    # 실제 정각 재고를 두 시점에서 모두 관측한 행을 평가합니다.
    # 대여·반납 정답의 유무는 재고 평가 표본을 결정하지 않습니다.
    history_join = (
        """
        LEFT JOIN inventory_history h ON h.station_no=x.station_no
            AND h.weekday=isodow(x.prediction_at_kst) AND h.hour=hour(x.prediction_at_kst)
        """
        if use_history
        else ""
    )
    capacity = _rack_count(feature_source)
    history_projection = "h.net_returns" if use_history else "NULL::DOUBLE"
    # 재고를 두 번 조인하면 같은 대여소의 시각 조합이 중간 결과로 불어날 수 있다.
    # 시간 범위 창으로 종료 시각이 정확히 일치하는 관측만 짝으로 쓴다.
    observed_hash, common_hash = sha256(), sha256()
    for lo, hi in ranges:
        batches = db.sql(
            f"""
            WITH stock AS (
                SELECT station_no, observed_at_kst, max(stock_count) AS stock_count
                FROM read_parquet(?)
                WHERE observed_at_kst >= ?::DATE AND observed_at_kst <= ?::DATE + INTERVAL '{minutes - 60} minutes'
                  AND observed_at_kst < ?::DATE AND stock_count >= 0
                  AND observed_at_kst = date_trunc('hour', observed_at_kst)
                  AND station_no BETWEEN ? AND ?
                GROUP BY station_no, observed_at_kst HAVING min(stock_count) = max(stock_count)
            ), paired AS (
                SELECT station_no, observed_at_kst, stock_count,
                       max(stock_count) OVER seq AS end_stock
                FROM stock WINDOW seq AS (
                    PARTITION BY station_no ORDER BY observed_at_kst
                    RANGE BETWEEN INTERVAL '{minutes} minutes' FOLLOWING
                              AND INTERVAL '{minutes} minutes' FOLLOWING
                )
            )
            SELECT {features.fields}, s0.stock_count, s0.end_stock,
                   {history_projection}, hour(x.prediction_at_kst), {capacity},
                   to_json([x.station_no::VARCHAR, x.prediction_at_kst::VARCHAR,
                            s0.stock_count::VARCHAR, s0.end_stock::VARCHAR])::VARCHAR
            FROM read_parquet(?) x
            JOIN paired s0 ON s0.station_no=x.station_no
                AND s0.observed_at_kst=x.prediction_at_kst
                AND s0.end_stock IS NOT NULL
            {features.joins}
            {history_join}
            WHERE {times_filter} AND x.station_no BETWEEN ? AND ?
            ORDER BY x.station_no, x.prediction_at_kst
            """,
            params=[
                files,
                first,
                following,
                cutoff,
                lo,
                hi,
                str(feature_source),
                *times,
                lo,
                hi,
            ],
        )
        for batch in batches.to_arrow_reader(feature_batch_rows(features.count)):
            estimates = nonnegative_estimates(features, batch)
            current = batch.column(features.count).to_numpy(zero_copy_only=False)
            actual = batch.column(features.count + 1).to_numpy(zero_copy_only=False)
            estimate = current.astype(np.float64)
            for direction, sign in (("return", 1), ("rental", -1)):
                for start, end in PredictionHorizon(minutes).intervals:
                    estimate += sign * estimates[f"{direction}_{start}_{end}"]
            expected = np.maximum(estimate, 0)
            changes = batch.column(features.count + 2).to_numpy(zero_copy_only=False)
            hours = batch.column(features.count + 3).to_numpy(zero_copy_only=False)
            capacity_values = batch.column(features.count + 4).to_numpy(
                zero_copy_only=False
            )
            # 고정된 키 순서로 관측값과 기준선 입력만 기록한다. 모델 예측은 제외한다.
            rows = batch.column(features.count + 5).to_pylist()
            for row, net in zip(rows, changes, strict=True):
                observed_input = row.encode("utf-8") + b"\n"
                observed_hash.update(observed_input)
                if isfinite(net):
                    common_hash.update(observed_input)
                    common_hash.update(float(net).hex().encode("ascii") + b"\n")
            scores.add(current, actual, expected, changes, hours, capacity_values)
    if starts_empty and scores.model.samples:
        scores.sample_basis = {
            "version": SAMPLE_BASIS_VERSION,
            "observed_sha256": observed_hash.hexdigest(),
            "common_sha256": common_hash.hexdigest(),
        }


def cache_predictions(
    db, folder: Path, original: Path, staged: Path | None, load, targets, *, flow_only=False
):
    """한 달의 키·정답·변환된 피처를 고정해 모델별 결과를 같은 행 순서로 합친다."""
    source = folder / "input.parquet"
    result = folder / "predictions.parquet"
    # 고정 평가에서는 예측 후에 평가 키로 정답을 연결한다.
    labels = [f"target_{key}" for key in targets] if staged is not None else []
    keys = ["_station", "_time", *labels, "_capacity"]
    for index, target in enumerate(targets):
        scoring = load(target)
        if not index:
            # 재고는 정답이 없는 정각도 필요하다. 수요만 채점할 때는 기간 경계를
            # 적용한 결합본에 피처와 유효한 정답이 이미 함께 들어 있다.
            inputs = staged if flow_only and staged is not None else original
            alias = "x" if flow_only else "y"
            projection = "".join(f"{alias}.{key}, " for key in labels)
            join = ""
            params = [str(inputs)]
            if staged is not None and not flow_only:
                join = "LEFT JOIN read_parquet(?) y ON x.station_no=y.station_no AND x.prediction_at_kst=y.prediction_at_kst"
                params.append(str(staged))
            db.sql(
                f"""
                SELECT x.station_no AS _station, x.prediction_at_kst AS _time,
                       {projection}{_rack_count(inputs)} AS _capacity, {scoring.fields}
                FROM read_parquet(?) x {join} {scoring.joins}
                """,
                params=params,
            ).write_parquet(str(source))
        with pq.ParquetFile(source) as parquet, (folder / target).open("wb") as output:
            columns = parquet.schema_arrow.names[len(keys) :]
            for batch in parquet.iter_batches(
                batch_size=feature_batch_rows(scoring.count), columns=columns
            ):
                nonnegative_estimates(scoring, batch)[target].tofile(output)
                del batch
        del scoring

    with ExitStack() as stack:
        streams = [stack.enter_context((folder / key).open("rb")) for key in targets]
        parquet = stack.enter_context(pq.ParquetFile(source))
        names = ["station_no", "prediction_at_kst", *labels, "rack_count", *targets]
        schema = pa.schema(
            [
                (name, parquet.schema_arrow.field(key).type)
                for name, key in zip(names, keys)
            ]
            + [(key, pa.float64()) for key in targets]
        )
        writer = stack.enter_context(pq.ParquetWriter(result, schema))
        for batch in parquet.iter_batches(batch_size=BATCH_ROWS, columns=keys):
            predictions = [
                pa.array(np.fromfile(stream, dtype=np.float64, count=batch.num_rows))
                for stream in streams
            ]
            writer.write_batch(
                pa.RecordBatch.from_arrays(
                    [*batch.columns, *predictions], schema=schema
                )
            )
        if any(stream.read(1) for stream in streams):
            raise ValueError("검증 피처와 예측 결과의 행 수가 다릅니다.")

    # Q04는 한 달의 여러 모델을 함께 채점한다. 병합 파일을 닫은 뒤
    # 각 타깃의 원시 배열을 바로 해제해 다음 모델과 디스크를 중복 사용하지 않는다.
    for target in targets:
        (folder / target).unlink()
    if staged is not None:
        source.unlink()

    def cached(batch):
        return {target: batch.column(i).to_numpy() for i, target in enumerate(targets)}

    return result, ScoringFeatures(
        ", ".join(f"x.{t}" for t in targets), "", len(targets), cached
    )


def evaluate_months(
    db: duckdb.DuckDBPyConnection,
    inventory_features: dict[str, Path],
    staged: dict[str, Path],
    months: tuple[str, ...],
    features: ScoringFeatures | Callable[[str], ScoringFeatures],
    inventory_dir: Path | None,
    progress: Callable[[str], None] | None = None,
    *,
    rental_dir: Path | None = None,
    drive_root: Path | None = None,
    selection_metric: str = "mae",
    include_inventory: bool = True,
    checkpoint: MonthlyCheckpoint | None = None,
    horizon: PredictionHorizon = DEFAULT_HORIZON,
    demand_region: str | None = None,
    check_stop: StopCheck | None = None,
) -> dict:
    """Score flows for every run; tuning trials can skip inventory and its historical baselines."""
    selection_metric = normalize_selection_metric(selection_metric)
    monthly, inventory_notes = {}, []
    totals = {key: FlowErrors() for key in horizon.flow_metrics}
    demand_monthly, demand_sources, demand_notes = {}, {}, {}
    if demand_region is not None:
        totals.update(demand_baselines.score_keys(horizon))
    durations = horizon.inventory_minutes if include_inventory else ()
    failures = {m: {} for m in durations}
    comparisons = {m: {} for m in durations}
    stock_totals = {m: InventoryScores() for m in durations}
    if include_inventory and drive_root is not None:
        inventory_dir = inventory_dir or input_path(drive_root, INVENTORY_COUNTS)
        rental_dir = rental_dir or input_path(drive_root, RENTAL_COUNTS)
    candidates = None
    if durations and rental_dir is not None:
        rental_root = rental_dir.resolve()
        evidence_dir = rental_root.parent / "features"
        # 공용 폴더 바로 옆에 있는 별도 추출본에도 공용 수집 근거를 적용하지 않습니다.
        separate_extract_using_shared_evidence = (
            drive_root is not None
            and rental_root != (input_path(drive_root, RENTAL_COUNTS)).resolve()
            and evidence_dir.resolve()
            == (input_path(drive_root, Path(TARGET_EVIDENCE_FILES[0]).parent)).resolve()
        )
        if not separate_extract_using_shared_evidence:
            operations, coverage = (
                evidence_dir / Path(path).name for path in TARGET_EVIDENCE_FILES
            )
            candidates = (operations, coverage)
    cutoff = month_end(months[-1])
    snapshot = InventorySnapshot() if checkpoint and durations else None
    seen = set()

    def selected_evidence():
        return (
            candidates if candidates and all(p.is_file() for p in candidates) else None
        )

    def selection(month=None):
        directories = {}
        listings = {}
        if checkpoint and durations:
            paths = {
                "inventory": inventory_dir,
                "rental": rental_dir,
                "evidence": candidates[0].parent if candidates else None,
            }
            try:
                for key, folder in paths.items():
                    if folder is None:
                        continue
                    if folder not in listings:
                        observed = set()
                        listings[folder] = observed
                        listings[folder] = directory_files(folder, observed=observed)
                    directories[key] = listings[folder] is not None
                    if directories[key]:
                        seen.add(key)
                    elif key in seen:
                        raise OSError(f"검증 경로 연결이 끊겼습니다. {key}")
                evidence = selected_evidence()
            except OSError:
                if month is not None and inventory_dir is not None:
                    for target_month in dict.fromkeys(months):
                        found = {
                            key: True
                            for key, path in inventory_paths(
                                target_month, cutoff, inventory_dir, rental_dir
                            )
                            if path.name in (listings.get(path.parent) or ())
                        }
                        if "stock" not in found:
                            found = {k: v for k, v in found.items() if k == "next"}
                        if not found:
                            continue
                        has_history = any(key not in ("stock", "next") for key in found)
                        if (
                            has_history
                            and candidates
                            and all(
                                p.name in (listings.get(p.parent) or ())
                                for p in candidates
                            )
                        ):
                            found.update({p.name: True for p in candidates})
                        identity = checkpoint.identity(
                            target_month, months, horizon, selection_metric, found
                        )
                        identity["directories"] = directories
                        checkpoint.remember_interrupted_listing(target_month, identity)
                raise
        else:
            evidence = selected_evidence()
        return directories, evidence, listings

    def compute(month, identity, evidence, demand_files):
        # 체크포인트 검증은 모든 예측 구간에 같은 입력 목록을 사용한다.
        stock_dir = inventory_dir
        selected_files = None
        require_next_stock = None
        if identity is not None:
            inputs = identity["inputs"]
            if not inputs.get("stock"):
                stock_dir = None
            require_next_stock = inputs.get("next") is not None
        with ExitStack() as cache:
            if identity is not None and stock_dir is not None:
                folder = cache.enter_context(TemporaryDirectory(dir=scratch_root()))
                stock_dir, selected_files, evidence = stage_inventory_inputs(
                    Path(folder), month, stock_dir, rental_dir, evidence, inputs
                )
            month_features = features
            stock_file, flow_file = inventory_features[month], staged[month]
            if callable(features):
                folder = cache.enter_context(TemporaryDirectory(dir=scratch_root()))
                flow_file, month_features = cache_predictions(
                    db, Path(folder), stock_file, flow_file, features, horizon.targets,
                    flow_only=not durations,
                )
                stock_file = flow_file
            baseline_scores = (
                demand_baselines.score_keys(horizon) if demand_region is not None else None
            )
            identity_hash = demand_sources.get(month, {}).get("identity")
            try:
                has_history = cache.enter_context(
                    demand_baselines.demand_history(
                        db, demand_files, month, horizon, identity_hash=identity_hash
                    )
                )
            except DEMAND_INPUT_ERRORS:
                has_history = False
                demand_notes[month] = "기준선 이력 또는 대여소 식별표를 읽지 못했습니다."
            scores = score_flows(
                db, str(flow_file), month_features, horizon,
                baseline_scores=baseline_scores, has_history=has_history,
                check_stop=check_stop,
            )
            if baseline_scores is not None:
                scores.update(baseline_scores)
            stocks = {}
            for minutes in durations:
                inventory = InventoryScores(candidates=None)
                use_history = False
                try:
                    if stock_dir is not None and (
                        identity is not None
                        or (stock_dir / f"{month}.parquet").is_file()
                    ):
                        use_history = load_history(
                            db,
                            rental_dir,
                            date.fromisoformat(f"{month}-01"),
                            evidence=evidence,
                            minutes=minutes,
                            selected_files=selected_files,
                        )
                except (duckdb.Error, OSError, ValueError, MemoryError) as exc:
                    if checkpoint:
                        # The input-only partial was saved before compute().
                        raise RuntimeError(
                            f"{month} 대여·반납 완료 · 재고 검증 실패 · 이어 실행 필요 ({exc})"
                        ) from exc
                    if isinstance(exc, MemoryError):
                        raise
                    failures[minutes][month] = "history"
                    inventory_notes.append(
                        f"{month} 과거 대여·반납 집계를 읽지 못했습니다. {exc}"
                    )
                try:
                    score_inventory(
                        db,
                        stock_dir,
                        stock_file,
                        month,
                        cutoff,
                        month_features,
                        inventory,
                        use_history=use_history,
                        minutes=minutes,
                        require_stock=identity is not None and stock_dir is not None,
                        require_next_stock=require_next_stock,
                    )
                except (duckdb.Error, OSError, ValueError, MemoryError) as exc:
                    if checkpoint:
                        # The input-only partial was saved before compute().
                        raise RuntimeError(
                            f"{month} 대여·반납 완료 · 재고 검증 실패 · 이어 실행 필요 ({exc})"
                        ) from exc
                    if isinstance(exc, (MemoryError, ValueError)):
                        raise
                    failures[minutes][month] = "stock"
                    inventory_notes.append(
                        f"{month} 실측 재고를 읽지 못했습니다. {exc}"
                    )
                    # 평가는 월 단위로 완료된 결과만 사용합니다.
                    inventory = InventoryScores(candidates=inventory.candidates)
                stocks[minutes] = inventory
            return scores, stocks

    def month_identity(month, directories, evidence, listings):
        def identify(inputs):
            result = checkpoint.identity(
                month, months, horizon, selection_metric, inputs
            )
            result["directories"] = directories
            return result

        inputs = (
            inventory_inputs(
                month,
                cutoff,
                inventory_dir,
                rental_dir,
                evidence,
                snapshot=snapshot,
                listings=listings,
                before_hash=lambda selected: checkpoint.remember_selection(
                    month, identify(selected)
                ),
            )
            if durations
            else {}
        )
        return identify(inputs)

    fixed_selection = selection() if checkpoint is None else None
    for month in dict.fromkeys(months):
        identity = cached = None
        if checkpoint:
            checkpoint.boundary()
        if progress:
            progress(month)
        if check_stop:
            check_stop(force=True)
        directories, evidence, listings = (
            fixed_selection if fixed_selection is not None else selection(month)
        )
        demand_files, required_demand = {}, {}
        if demand_region is not None:
            previous_demand = checkpoint.demand_inputs(month) if checkpoint else {}
            demand_sources[month] = {}
            try:
                demand_files = demand_baselines.history_files(
                    month, demand_region, drive_root, rental_dir
                )
                demand_sources[month], release = demand_baselines.history_versions(
                    demand_files, drive_root
                )
                if previous_demand.keys() - demand_files.keys():
                    demand_notes[month] = "재개에 필요한 이전 기준선 이력 파일이 누락됐습니다."
                elif "identity" in demand_files and not demand_baselines.matches_station_identity(
                    inventory_features[month], demand_sources[month]["identity"]
                ):
                    demand_notes[month] = "평가셋과 대전 대여소 식별표의 판본을 확인할 수 없습니다."
                elif "identity" in demand_files and release is None:
                    demand_notes[month] = "대전 보정 명세의 경로·지역·게시 상태를 확인하세요."
                elif "identity" in demand_files and not demand_baselines.matches_rekey_release(
                    month, demand_files, demand_sources[month], release
                ):
                    demand_notes[month] = (
                        "대전 식별표와 과거 10분 실적의 배포 판본을 확인할 수 없습니다. "
                        "명세에 등록된 월별 실적 파일의 누락 여부를 확인하세요."
                    )
                elif not demand_files:
                    demand_notes[month] = "기준선에 사용할 과거 이력 파일을 찾지 못했습니다."
            except DEMAND_INPUT_ERRORS:
                demand_notes[month] = "과거 이력 파일 목록 또는 판본을 확인하지 못했습니다."
            required_demand = {**previous_demand, **demand_sources[month]}
            if month in demand_notes:
                demand_files = {}
        if checkpoint:
            identity = month_identity(month, directories, evidence, listings)
            if demand_region is not None:
                identity["demand_baseline"] = {
                    "version": demand_baselines.VERSION,
                    "inputs": required_demand,
                }
            present = (
                {
                    key
                    for key, path in inventory_paths(
                        month, cutoff, inventory_dir, rental_dir
                    )
                    if path.name in (listings.get(path.parent) or ())
                }
                | {p.name for p in evidence or ()}
                if durations and inventory_dir is not None
                else None
            )
            cached = checkpoint.load(month, identity, present=present)
        if cached is not None and (
            month in demand_notes
            or cached[0].keys() != totals.keys()
            or cached[1].keys() != stock_totals.keys()
        ):
            cached = None
        if cached is None:
            if checkpoint and (snapshot is not None or required_demand):
                # Preserve the selected inputs even if prediction or final verification fails.
                checkpoint.save(month, identity, {}, {}, partial=True)
            try:
                scores, stocks = compute(month, identity, evidence, demand_files)
            except MemoryError as exc:
                raise MemoryError(f"{month} 평가 중 메모리 부족") from exc
            if demand_files and month not in demand_notes:
                try:
                    current, _ = demand_baselines.history_versions(demand_files, drive_root)
                    if current != demand_sources[month]:
                        raise ValueError("changed")
                except DEMAND_INPUT_ERRORS:
                    demand_notes[month] = "평가 중 기준선 이력 또는 보정 명세의 판본·게시 상태가 변경됐습니다."
                    blank = demand_baselines.score_keys(horizon)
                    for key in horizon.flow_metrics:
                        for method in demand_baselines.METHODS:
                            blank[f"demand/{key}/{method}"].candidates = scores[key].samples
                    scores.update(blank)
            if checkpoint:
                if durations:
                    current_dirs, current_evidence, current_files = selection()
                    if (
                        current_dirs != directories
                        or current_evidence != evidence
                        or identity["inputs"]
                        != inventory_inputs(
                            month,
                            cutoff,
                            inventory_dir,
                            rental_dir,
                            evidence,
                            listings=current_files,
                        )
                    ):
                        raise ValueError(
                            f"{month} 검증 중 재고 또는 과거 이용량 자료가 변경되었습니다."
                        )
                if month in demand_notes and required_demand:
                    # 실패한 기준선은 완료 통계로 캐시하지 않는다. 다음 재개에서 다시 시도한다.
                    checkpoint.save(month, identity, {}, {}, partial=True)
                else:
                    checkpoint.save(month, identity, scores, stocks)
        else:
            scores, stocks = cached
        monthly[month] = {key: scores[key].report() for key in horizon.flow_metrics}
        if demand_region is not None:
            demand_monthly[month] = demand_baselines.comparison(scores, horizon)
        for key, errors in scores.items():
            totals[key].merge(errors)
        for minutes, inventory in stocks.items():
            comparisons[minutes][month] = inventory.comparison()
            stock_totals[minutes].merge(inventory)
            monthly[month][f"inventory_{minutes}"] = inventory.model.report()
    if snapshot is not None:
        _, final_evidence, final_files = selection()
        snapshot.verify(final_evidence, final_files)
    overall = {key: totals[key].report() for key in horizon.flow_metrics}
    pooled = FlowErrors()
    for target in horizon.targets:
        pooled.merge(totals[target])
    for minutes, total in stock_totals.items():
        overall[f"inventory_{minutes}"] = total.model.report()
    target_averages = {
        "overall": {
            metric: target_average(overall, metric, horizon)
            for metric in SELECTION_METRICS
        },
        "monthly": {
            month: {
                metric: target_average(row, metric, horizon)
                for metric in SELECTION_METRICS
            }
            for month, row in monthly.items()
        },
    }
    report = {
        "monthly": monthly,
        "evaluation_months": list(dict.fromkeys(months)),
        "pooled_flows": pooled.report(),
        "inventory_included": include_inventory,
        "overall": overall,
        "max_minutes": horizon.max_minutes,
        "target_averages": target_averages,
        "selection_metric": selection_metric,
        "selection_score": target_averages["overall"][selection_metric],
    }
    if demand_region is not None:
        report["demand_comparison"] = {
            "version": demand_baselines.VERSION,
            "history_days": HISTORY_DAYS,
            "inputs": demand_sources,
            "notes": demand_notes,
            "overall": demand_baselines.comparison(totals, horizon),
            "monthly": demand_monthly,
        }
    if include_inventory:
        report["inventory_notes"] = inventory_notes
        report["inventory_breakdown"] = {
            str(minutes): {
                "hour": {str(h): e.report() for h, e in total.by_hour.items()},
                "capacity": {name: e.report() for name, e in total.by_capacity.items()},
            }
            for minutes, total in stock_totals.items()
        }
    for minutes, inventory_total in stock_totals.items():
        report[
            "inventory_comparison" if minutes == 60 else "inventory_comparison_120"
        ] = {
            **({"failures": failures[minutes]} if failures[minutes] else {}),
            "history_days": HISTORY_DAYS,
            "monthly": comparisons[minutes],
            "overall": inventory_total.comparison(),
            "periods": {
                period: compare_methods(scores)
                for period, scores in inventory_total.periods.items()
            },
        }
    return report
