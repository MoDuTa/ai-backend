"""Score held-out flow labels and, where observed, actual station inventory."""

import sys
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import duckdb
import lightgbm as lgb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ai_backend.features.registry import (
    INVENTORY_COUNTS,
    RENTAL_COUNTS,
    TARGET_EVIDENCE_FILES,
)
from ai_backend.scratch import scratch_root
from ai_backend.training.inventory_benchmarks import (
    HISTORY_DAYS,
    InventoryScores,
    StockErrors,
    compare_methods,
    load_history,
)
from ai_backend.training.model_c_data import BATCH_ROWS, TARGETS, month_end

FLOW_TARGETS = (*TARGETS, "rental_0_60", "return_0_60")
METRICS = (*FLOW_TARGETS, "inventory_60")
SELECTION_METRICS = ("mae", "mse", "rmse")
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


def feature_batch(batch: pa.RecordBatch, feature_count: int) -> np.ndarray:
    matrix = np.empty((batch.num_rows, feature_count), dtype=np.float32)
    for index in range(feature_count):
        matrix[:, index] = batch.column(index).to_numpy(zero_copy_only=False)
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


def target_average(target_scores: Mapping, metric: str = "mae") -> float | None:
    """Four equally weighted target scores. Missing rows or unrecorded legacy metrics are unranked."""
    metric = normalize_selection_metric(metric)
    values = []
    for key in TARGETS:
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
        overall = report.get("overall")
        if (
            isinstance(overall, Mapping)
            and (score := target_average(overall, metric)) is not None
        ):
            scored.append((run_id, score))
    return sorted(scored, key=lambda item: (item[1], item[0]))


def add_errors(errors: StockErrors, actual: np.ndarray, predicted: np.ndarray) -> None:
    usable = np.isfinite(actual)
    errors.add(predicted[usable] - actual[usable])


def lightgbm_scoring(
    fields: str, joins: str, count: int, models: dict[str, lgb.Booster], threads: int
) -> ScoringFeatures:
    def predict(batch: pa.RecordBatch) -> dict[str, np.ndarray]:
        matrix = feature_batch(batch, count)
        return {
            key: model.predict(matrix, num_threads=threads)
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
) -> dict[str, StockErrors]:
    scores = {key: StockErrors() for key in FLOW_TARGETS}
    labels = ", ".join(f"x.target_{target}" for target in TARGETS)
    batches = db.sql(
        f"SELECT {features.fields}, {labels} FROM read_parquet(?) x {features.joins}",
        params=[source],
    )
    for batch in batches.to_arrow_reader(BATCH_ROWS):
        estimates = nonnegative_estimates(features, batch)
        actuals = {
            key: np.asarray(
                batch.column(features.count + index).to_numpy(zero_copy_only=False),
                dtype=np.float64,
            )
            for index, key in enumerate(TARGETS)
        }
        for key in TARGETS:
            add_errors(scores[key], actuals[key], estimates[key])
        for mode in ("rental", "return"):
            first, second = f"{mode}_0_30", f"{mode}_30_60"
            add_errors(
                scores[f"{mode}_0_60"],
                actuals[first] + actuals[second],
                estimates[first] + estimates[second],
            )
    return scores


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
) -> None:
    following = month_end(month)
    first = date.fromisoformat(f"{month}-01")
    times = [first, following, cutoff]
    [(counts, largest)] = db.execute(
        f"""
        SELECT coalesce(sum(rows), 0), max(rows) FROM (
            SELECT count(*) AS rows
            FROM read_parquet(?) x WHERE {INVENTORY_TIMES}
            GROUP BY x.station_no, x.prediction_at_kst
        )
        """,
        [str(feature_source), *times],
    ).fetchall()
    if largest and largest > 1:
        raise ValueError(f"{month} 재고 평가에 중복 대여소·정각 키가 있습니다.")
    scores.candidates = counts
    if inventory_dir is None or not (inventory_dir / f"{month}.parquet").is_file():
        return
    # 종료 재고는 시점 관측값이다. 다음 달 00:00은 평가 기간 내부의 월 경계에만 사용한다.
    files = [str(inventory_dir / f"{month}.parquet")]
    if following < cutoff:
        next_stock = inventory_dir / f"{following:%Y-%m}.parquet"
        if next_stock.is_file():
            files.append(str(next_stock))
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
    history_projection = "h.net_returns" if use_history else "NULL::DOUBLE"
    batches = db.sql(
        f"""
        WITH stock AS (
            SELECT station_no, observed_at_kst, max(stock_count) AS stock_count
            FROM read_parquet(?)
            WHERE observed_at_kst >= ?::DATE AND observed_at_kst <= ?::DATE
              AND observed_at_kst < ?::DATE AND stock_count >= 0
            GROUP BY station_no, observed_at_kst HAVING count(DISTINCT stock_count) = 1
        )
        SELECT {features.fields}, s0.stock_count, s1.stock_count,
               {history_projection}, hour(x.prediction_at_kst)
        FROM read_parquet(?) x
        JOIN stock s0 ON s0.station_no=x.station_no
            AND s0.observed_at_kst=x.prediction_at_kst
        JOIN stock s1 ON s1.station_no=x.station_no
            AND s1.observed_at_kst=x.prediction_at_kst + INTERVAL '1 hour'
        {features.joins}
        {history_join}
        WHERE {INVENTORY_TIMES}
        """,
        params=[
            files,
            first,
            following,
            cutoff,
            str(feature_source),
            *times,
        ],
    )
    for batch in batches.to_arrow_reader(BATCH_ROWS):
        estimates = nonnegative_estimates(features, batch)
        current = batch.column(features.count).to_numpy(zero_copy_only=False)
        actual = batch.column(features.count + 1).to_numpy(zero_copy_only=False)
        expected = np.maximum(
            current
            + estimates["return_0_30"]
            + estimates["return_30_60"]
            - estimates["rental_0_30"]
            - estimates["rental_30_60"],
            0,
        )
        changes = batch.column(features.count + 2).to_numpy(zero_copy_only=False)
        hours = batch.column(features.count + 3).to_numpy(zero_copy_only=False)
        scores.add(current, actual, expected, changes, hours)


def cache_predictions(db, folder: Path, original: Path, staged: Path, load, targets):
    """한 달의 키·정답·변환된 피처를 고정해 모델별 결과를 같은 행 순서로 합친다."""
    source = folder / "input.parquet"
    result = folder / "predictions.parquet"
    labels = [f"target_{key}" for key in targets]
    keys = ["_station", "_time", *labels]
    for index, target in enumerate(targets):
        scoring = load(target)
        if not index:
            projection = ", ".join(f"y.{key}" for key in labels)
            db.sql(
                f"""
                SELECT x.station_no AS _station, x.prediction_at_kst AS _time,
                       {projection}, {scoring.fields}
                FROM read_parquet(?) x
                LEFT JOIN read_parquet(?) y
                  ON x.station_no=y.station_no AND x.prediction_at_kst=y.prediction_at_kst
                {scoring.joins}
            """,
                params=[str(original), str(staged)],
            ).write_parquet(str(source))
        with pq.ParquetFile(source) as parquet, (folder / target).open("wb") as output:
            columns = parquet.schema_arrow.names[len(keys) :]
            for batch in parquet.iter_batches(batch_size=BATCH_ROWS, columns=columns):
                nonnegative_estimates(scoring, batch)[target].tofile(output)
        del scoring

    with ExitStack() as stack:
        streams = [stack.enter_context((folder / key).open("rb")) for key in targets]
        parquet = stack.enter_context(pq.ParquetFile(source))
        names = ["station_no", "prediction_at_kst", *labels, *targets]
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
) -> dict:
    """Score flows for every run; tuning trials can skip inventory and its historical baselines."""
    selection_metric = normalize_selection_metric(selection_metric)
    monthly, inventory_notes = {}, []
    totals = {key: StockErrors() for key in FLOW_TARGETS}
    monthly_comparison, inventory_total = {}, InventoryScores()
    if include_inventory and drive_root is not None:
        inventory_dir = inventory_dir or drive_root / INVENTORY_COUNTS
        rental_dir = rental_dir or drive_root / RENTAL_COUNTS
    evidence = None
    if include_inventory and rental_dir is not None:
        rental_root = rental_dir.resolve()
        evidence_dir = rental_root.parent / "features"
        # 공용 폴더 바로 옆에 있는 별도 추출본에도 공용 수집 근거를 적용하지 않습니다.
        separate_extract_using_shared_evidence = (
            drive_root is not None
            and rental_root != (drive_root / RENTAL_COUNTS).resolve()
            and evidence_dir.resolve()
            == (drive_root / Path(TARGET_EVIDENCE_FILES[0]).parent).resolve()
        )
        if not separate_extract_using_shared_evidence:
            operations, coverage = (
                evidence_dir / Path(path).name for path in TARGET_EVIDENCE_FILES
            )
            if operations.is_file() and coverage.is_file():
                evidence = (operations, coverage)
    cutoff = month_end(months[-1])
    for month in months:
        if progress:
            progress(month)
        with ExitStack() as cache:
            month_features = features
            stock_file, flow_file = inventory_features[month], staged[month]
            if callable(features):
                folder = cache.enter_context(TemporaryDirectory(dir=scratch_root()))
                flow_file, month_features = cache_predictions(
                    db, Path(folder), stock_file, flow_file, features, TARGETS
                )
                stock_file = flow_file
            scores = score_flows(db, str(flow_file), month_features)
            monthly[month] = summarize(scores)
            for key, errors in scores.items():
                totals[key].merge(errors)
            if not include_inventory:
                continue
            inventory = InventoryScores()
            use_history = False
            try:
                if (
                    inventory_dir is not None
                    and (inventory_dir / f"{month}.parquet").is_file()
                ):
                    use_history = load_history(
                        db,
                        rental_dir,
                        date.fromisoformat(f"{month}-01"),
                        evidence=evidence,
                    )
            except (duckdb.Error, OSError, ValueError) as exc:
                inventory_notes.append(
                    f"{month} 과거 대여·반납 집계를 읽지 못했습니다. {exc}"
                )
            try:
                score_inventory(
                    db,
                    inventory_dir,
                    stock_file,
                    month,
                    cutoff,
                    month_features,
                    inventory,
                    use_history=use_history,
                )
            except (duckdb.Error, OSError) as exc:
                inventory_notes.append(f"{month} 실측 재고를 읽지 못했습니다. {exc}")
                # 평가는 월 단위로 완료된 결과만 사용합니다.
                inventory = InventoryScores(candidates=inventory.candidates)
            monthly_comparison[month] = inventory.comparison()
            inventory_total.merge(inventory)
            monthly[month]["inventory_60"] = inventory.model.report()
    overall = summarize(totals)
    if include_inventory:
        overall["inventory_60"] = inventory_total.model.report()
    target_averages = {
        "overall": {
            metric: target_average(overall, metric) for metric in SELECTION_METRICS
        },
        "monthly": {
            month: {metric: target_average(row, metric) for metric in SELECTION_METRICS}
            for month, row in monthly.items()
        },
    }
    report = {
        "monthly": monthly,
        "overall": overall,
        "target_averages": target_averages,
        "selection_metric": selection_metric,
        "selection_score": target_averages["overall"][selection_metric],
    }
    if include_inventory:
        report["inventory_notes"] = inventory_notes
        report["inventory_comparison"] = {
            "history_days": HISTORY_DAYS,
            "monthly": monthly_comparison,
            "overall": inventory_total.comparison(),
            "periods": {
                period: compare_methods(scores)
                for period, scores in inventory_total.periods.items()
            },
        }
    return report


def summarize(scores: dict[str, StockErrors]) -> dict[str, dict]:
    result = {}
    for key, errors in scores.items():
        stats = errors.report()
        result[key] = {
            "samples": errors.samples,
            "mae": stats["mae"],
            "mse": errors.squared / errors.samples if errors.samples else None,
            "rmse": stats["rmse"],
        }
    return result
