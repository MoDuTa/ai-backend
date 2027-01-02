import math
import os
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ai_backend.training.inventory_benchmarks import InventoryScores
from ai_backend.training.model_c_data import TARGETS
from ai_backend.training.model_c_metrics import (
    SELECTION_METRICS,
    ScoringFeatures,
    cache_predictions,
    evaluate_months,
    normalize_selection_metric,
    rank_reports,
    score_inventory,
    target_average,
)


def write_month(folder: Path, month: str, target_columns: list[list]) -> Path:
    rows = len(target_columns[0])
    start = datetime.fromisoformat(f"{month}-01T08:00")
    table = {
        "station_no": ["1"] * rows,
        "prediction_at_kst": [start + timedelta(minutes=i * 10) for i in range(rows)],
        "feature": list(range(rows)),
    }
    table.update(
        {
            f"target_{target}": pa.array(values, type=pa.int32())
            for target, values in zip(TARGETS, target_columns, strict=True)
        }
    )
    path = folder / f"{month}.parquet"
    pq.write_table(pa.table(table), path)
    return path


def test_cache_releases_raw_arrays_after_merging_each_model(tmp_path):
    original = write_month(tmp_path, "2024-01", [[1, 2]] * len(TARGETS))

    def load(target):
        return ScoringFeatures(
            "x.feature", "", 1, lambda batch: {target: batch.column(0).to_numpy()}
        )

    with duckdb.connect() as db:
        result, _ = cache_predictions(db, tmp_path, original, None, load, TARGETS)
        assert all(not (tmp_path / target).exists() for target in TARGETS)
        data = pq.read_table(result)
        for target in TARGETS:
            assert data[target].to_pylist() == [0.0, 1.0]


def test_month_and_target_metrics_share_rows_and_pool_errors_before_taking_roots(
    tmp_path,
):
    # A different valid sample count per target makes pooled or monthly-mean shortcuts visible.
    monthly_files = {
        "2024-01": write_month(tmp_path, "2024-01", [[0], [2], [None], [4]]),
        "2024-02": write_month(
            tmp_path,
            "2024-02",
            [[2, 4, 6], [None, 2, None], [3, None, None], [0, 0, 0]],
        ),
    }
    # All flows predict zero after the normal inventory pipeline's nonnegative clipping.
    scoring = ScoringFeatures(
        "x.feature",
        "",
        1,
        lambda batch: {key: np.full(batch.num_rows, -2.0) for key in TARGETS},
    )
    with duckdb.connect() as db:
        report = evaluate_months(
            db,
            monthly_files,
            monthly_files,
            tuple(monthly_files),
            scoring,
            inventory_dir=None,
            selection_metric="RMSE",
        )
    overall = report["overall"]
    assert [overall[key]["samples"] for key in TARGETS] == [4, 2, 1, 4]
    assert [overall[key]["mae"] for key in TARGETS] == pytest.approx([3, 2, 3, 1])
    assert [overall[key]["mse"] for key in TARGETS] == pytest.approx([14, 4, 9, 4])
    assert [overall[key]["rmse"] for key in TARGETS] == pytest.approx(
        [math.sqrt(14), 2, 3, 2]
    )
    assert report["monthly"]["2024-01"][TARGETS[2]] == {
        "samples": 0,
        "mae": None,
        "mse": None,
        "rmse": None,
        "candidate_samples": 1,
        "bias": None,
        "r2": None,
        "wape": None,
    }
    assert report["monthly"]["2024-02"][TARGETS[0]]["rmse"] == pytest.approx(
        math.sqrt(56 / 3)
    )
    assert overall[TARGETS[0]]["r2"] == pytest.approx(1 - 56 / 20)
    assert overall[TARGETS[0]]["bias"] == -3
    assert overall[TARGETS[0]]["wape"] == 100
    assert overall[TARGETS[1]]["r2"] is None
    assert overall[TARGETS[2]]["r2"] is None
    assert overall[TARGETS[2]]["candidate_samples"] == 4
    assert report["pooled_flows"]["samples"] == 11
    assert report["pooled_flows"]["mae"] == pytest.approx(23 / 11)
    averages = report["target_averages"]
    assert averages["overall"] == pytest.approx(
        {"mae": 2.25, "mse": 7.75, "rmse": (math.sqrt(14) + 7) / 4}
    )
    assert averages["monthly"]["2024-01"] == dict.fromkeys(SELECTION_METRICS)
    assert averages["monthly"]["2024-02"]["mae"] == pytest.approx((4 + 2 + 3 + 0) / 4)
    assert report["selection_metric"] == "rmse"
    assert report["selection_score"] == averages["overall"]["rmse"]


@pytest.mark.parametrize("missing", [False, True])
def test_demand_input_failure_preserves_model_scores_and_required_history(tmp_path, missing):
    from ai_backend.training.monthly_checkpoint import MonthlyCheckpoint
    from ai_backend.training.prediction_horizons import DEFAULT_HORIZON

    month = "2024-03"
    staged = write_month(tmp_path, month, [[3]] * len(TARGETS))
    rentals = tmp_path / "rentals"
    rentals.mkdir()
    history = rentals / "2024-02.parquet"
    if not missing:
        history.write_bytes(b"invalid parquet")
    checkpoint = MonthlyCheckpoint(tmp_path / "checkpoint", {"run_id": "run-1"}, lambda: None)
    if missing:
        identity = checkpoint.identity(month, (month,), DEFAULT_HORIZON, "mae", {})
        identity["demand_baseline"] = {"inputs": {"2024-02": "known-history"}}
        checkpoint.save(month, identity, {}, {}, partial=True)
        # 새 재고가 나타나면 해시 계산 전에 부분 기록이 먼저 갱신된다.
        before_hash = checkpoint.identity(
            month, (month,), DEFAULT_HORIZON, "mae", {"stock": True}
        )
        checkpoint.remember_selection(month, before_hash)
        assert checkpoint.demand_inputs(month) == {"2024-02": "known-history"}

    scoring = ScoringFeatures(
        "x.feature", "", 1, lambda batch: {k: np.zeros(batch.num_rows) for k in TARGETS}
    )
    files = {month: staged}
    with duckdb.connect() as db:
        report = evaluate_months(
            db, files, files, (month,), scoring, None, rental_dir=rentals,
            include_inventory=False, demand_region="seoul", checkpoint=checkpoint,
        )
    assert report["overall"]["rental_0_30"]["mae"] == 3
    comparison = report["demand_comparison"]
    assert ("누락" if missing else "읽지 못했") in comparison["notes"][month]
    baseline = comparison["overall"]["rental_0_30"]["methods"]["historical_mean"]
    assert (baseline["samples"], baseline["candidate_samples"], baseline["mae"]) == (0, 1, None)
    assert "2024-02" in checkpoint.demand_inputs(month)


def test_same_cohort_ranks_on_selected_metric_and_omits_incomplete_targets():
    typical = {key: {"samples": 10, "mae": 2, "mse": 4, "rmse": 2} for key in TARGETS}
    outliers = {key: {"samples": 10, "mae": 1, "mse": 9, "rmse": 3} for key in TARGETS}
    no_rows = {
        **typical,
        TARGETS[1]: {"samples": 0, "mae": None, "mse": None, "rmse": None},
    }
    reports = {
        7: {"overall": outliers},
        3: {"overall": outliers},
        1: {"overall": typical},
        5: {"overall": no_rows},
        8: {"overall": {}},
        6: {"overall": outliers, "selection_unavailable_reason": "정답 기준 혼합"},
    }
    assert rank_reports(reports) == [(3, 1.0), (7, 1.0), (1, 2.0)]
    assert rank_reports(reports, "MSE") == [(1, 4.0), (3, 9.0), (7, 9.0)]
    assert rank_reports(reports, "rmse") == [(1, 2.0), (3, 3.0), (7, 3.0)]
    assert rank_reports({"b": reports[3], "a": reports[7]}) == [("a", 1.0), ("b", 1.0)]
    legacy = {key: {"samples": 10, "mae": 1.75} for key in TARGETS}
    assert target_average(legacy) == 1.75
    assert target_average(legacy, "mse") is None
    with pytest.raises(ValueError, match="검증 지표"):
        normalize_selection_metric("R2")
    with pytest.raises(ValueError, match="검증 지표"):
        rank_reports({}, "bogus")


def test_stock_ending_at_the_next_split_is_not_used_or_read(tmp_path):
    stock = tmp_path / "stock"
    stock.mkdir()
    features = tmp_path / "features.parquet"
    scoring = ScoringFeatures(
        "x.feature",
        "",
        1,
        lambda batch: {key: np.zeros(batch.num_rows) for key in TARGETS},
    )
    with duckdb.connect() as db:
        db.sql("""
            SELECT '1' AS station_no, 0 AS feature, hour AS prediction_at_kst
            FROM range(TIMESTAMP '2024-01-31 22:00', TIMESTAMP '2024-02-01 00:00',
                       INTERVAL '1 hour') AS times(hour)
        """).write_parquet(str(features))
        db.sql("""
            SELECT '1' AS station_no, observed_at_kst, stock_count FROM
            (VALUES (TIMESTAMP '2024-01-31 22:00', 3), (TIMESTAMP '2024-01-31 23:00', 5))
            AS data(observed_at_kst, stock_count)
        """).write_parquet(str(stock / "2024-01.parquet"))
        february = stock / "2024-02.parquet"
        # A held-out month may be unsynced or unreadable and still must not affect tuning.
        february.write_bytes(b"unavailable test input")
        validation = InventoryScores()
        score_inventory(
            db,
            stock,
            features,
            "2024-01",
            date(2024, 2, 1),
            scoring,
            validation,
            use_history=False,
        )
        assert validation.model.samples == validation.candidates == 1
        assert validation.model.report()["mae"] == 2

        db.sql("""
            SELECT '1' AS station_no, TIMESTAMP '2024-02-01 00:00' AS observed_at_kst,
                   9 AS stock_count
        """).write_parquet(str(february))
        through_february = InventoryScores()
        score_inventory(
            db,
            stock,
            features,
            "2024-01",
            date(2024, 3, 1),
            scoring,
            through_february,
            use_history=False,
        )
        assert through_february.model.samples == through_february.candidates == 2
        assert through_february.model.report()["mae"] == 3


def test_resume_monthly_validation_and_recover_partial(tmp_path, monkeypatch):
    from ai_backend.training import model_c_metrics as metrics
    from ai_backend.training.monthly_checkpoint import MonthlyCheckpoint

    files = {
        m: write_month(tmp_path, m, [values] * 4)
        for m, values in [("2024-01", [1]), ("2024-02", [3, 7, 9])]
    }
    calls = []

    def predict(batch):
        calls.append(batch.num_rows)
        return {k: np.zeros(batch.num_rows) for k in TARGETS}

    scoring = ScoringFeatures("x.feature", "", 1, predict)
    root = tmp_path / "validation"

    def stop():
        if (root / "2024-01.json").exists():
            raise InterruptedError

    checkpoint = MonthlyCheckpoint(root, {"sha256": "a"}, stop)
    with duckdb.connect() as db:

        def run(cp):
            return evaluate_months(
                db, files, files, tuple(files), scoring, None, checkpoint=cp
            )

        expected = run(None)
        calls.clear()
        with pytest.raises(InterruptedError):
            run(checkpoint)
        assert calls == [1]
        checkpoint = MonthlyCheckpoint(root, {"sha256": "a"}, lambda: None)
        assert run(checkpoint) == expected
        assert calls == [1, 3]
        calls.clear()
        assert run(checkpoint) == expected and not calls
        first = root / "2024-01.json"
        # Even with a valid checksum, a pre-extension checkpoint must be rescored.
        import json

        from ai_backend.training.monthly_checkpoint import digest

        for legacy in (True, False):
            record = json.loads(first.read_bytes())
            payload = record["payload"]
            if legacy:
                del payload["identity"]["flow_statistics"]
            del payload["flows"][TARGETS[0]]["actual_m2"]
            record["sha256"] = digest(payload)
            first.write_text(json.dumps(record), encoding="utf8")
            assert run(checkpoint) == expected and calls == [1]
            calls.clear()
        first.write_bytes(b"broken")
        assert run(checkpoint) == expected and calls == [1]
        prior = first.read_bytes()
        changed = MonthlyCheckpoint(root, {"sha256": "b"}, lambda: None)

        def fail(*args, **kwargs):
            raise MemoryError("out of memory")

        with monkeypatch.context() as scoped:
            scoped.setattr(metrics, "score_inventory", fail)
            with pytest.raises(MemoryError, match="2024-01 평가 중 메모리 부족"):
                run(None)
            with pytest.raises(RuntimeError, match="재고 검증 실패"):
                run(changed)
        assert (root / "2024-01.partial.json").exists()
        assert first.read_bytes() == prior
        with monkeypatch.context() as scoped:
            original_replace = Path.replace

            def fail_completed(path, destination):
                if destination == first:
                    fail()
                return original_replace(path, destination)

            scoped.setattr(Path, "replace", fail_completed)
            with pytest.raises(MemoryError):
                run(changed)
        assert first.read_bytes() == prior
        calls.clear()
        assert run(changed) == expected and calls == [1, 3]
        assert not (root / "2024-01.partial.json").exists()


def test_inventory_checkpoint_preserves_periods_and_tracks_inputs(tmp_path):
    from ai_backend.training.flow_errors import FlowErrors
    from ai_backend.training.monthly_checkpoint import (
        MonthlyCheckpoint,
        inventory_inputs,
    )
    from ai_backend.training.prediction_horizons import PredictionHorizon

    stock = tmp_path / "stock"
    rental = tmp_path / "rental"
    stock.mkdir()
    rental.mkdir()
    month = "2024-03"
    cutoff = date(2024, 5, 1)
    (stock / "2024-03.parquet").write_bytes(b"march")

    def inputs():
        return inventory_inputs(month, cutoff, stock, rental)

    initial = inputs()
    (stock / "2024-04.parquet").write_bytes(b"april")
    following = inputs()
    assert following != initial
    (rental / "2024-02.parquet").write_bytes(b"history")
    assert inputs() != following
    cp = MonthlyCheckpoint(tmp_path / "cp", {"datasets": ["v1"]}, lambda: None)

    def identity():
        return cp.identity(
            month, (month, "2024-04"), PredictionHorizon(120), "mae", inputs()
        )

    scores = InventoryScores(candidates=4)
    scores.add(
        *(
            np.array(v)
            for v in ([2, 3, 4], [1, 2, 5], [3, 4, 2], [1, 2, np.nan], [8, 18, 22])
        )
    )
    # v2는 동일한 파일 해시로도 일부 표본을 누락했을 수 있다.
    cp.save(month, {**identity(), "version": 2}, {}, {})
    assert cp.load(month, identity()) is None
    cp.save(
        month,
        identity(),
        {
            "test": FlowErrors(
                2,
                3,
                5,
                -1,
                candidates=2,
                actual_absolute=3,
                actual_mean=1.5,
                actual_m2=0.5,
            )
        },
        {60: scores, 120: scores},
    )
    flows, restored = cp.load(month, identity())
    assert flows["test"].signed == -1
    assert restored == {60: scores, 120: scores}
    assert restored[120].comparison()["observation_coverage_pct"] == 75
    (rental / "2024-02.parquet").write_bytes(b"revised")
    assert cp.load(month, identity()) is None


def hide_during_call(monkeypatch, name, path):
    """Remove the file only while scoring, between the two fingerprint checks."""
    from ai_backend.training import model_c_metrics as metrics

    original = getattr(metrics, name)

    def run(*args, **kwargs):
        local = (
            args[1] / path.name
            if name == "score_inventory"
            else next(f for f in kwargs["selected_files"] if f.name == path.name)
        )
        assert local != path
        hidden = local.rename(local.with_suffix(".hidden"))
        try:
            return original(*args, **kwargs)
        finally:
            hidden.rename(local)

    monkeypatch.setattr(metrics, name, run)


@pytest.mark.parametrize("minutes", [60, 120])
def test_resume_real_inventory_and_history(tmp_path, minutes, monkeypatch):
    from ai_backend.training.monthly_checkpoint import MonthlyCheckpoint
    from ai_backend.training.prediction_horizons import PredictionHorizon

    horizon = PredictionHorizon(minutes)
    stock = tmp_path / "stock"
    history = tmp_path / "rental"
    stock.mkdir()
    history.mkdir()
    files = {}
    for month in ("2024-03", "2024-04"):
        start = datetime.fromisoformat(f"{month}-01T08:00")
        previous = start - timedelta(days=7)
        files[month] = tmp_path / f"{month}.parquet"
        pq.write_table(
            pa.table(
                {
                    "station_no": ["1"],
                    "prediction_at_kst": [start],
                    "feature": [2],
                    **{key: [start.month] for key in horizon.target_columns},
                }
            ),
            files[month],
        )
        pq.write_table(
            pa.table(
                {
                    "station_no": ["1"] * 3,
                    "observed_at_kst": [start + timedelta(hours=i) for i in range(3)],
                    "stock_count": [6, 4, start.month],
                }
            ),
            stock / files[month].name,
        )
        pq.write_table(
            pa.table(
                {
                    "station_no": ["1"] * 12,
                    "bucket_start_kst": [
                        previous + timedelta(minutes=10 * i) for i in range(12)
                    ],
                    "rental_count": [1, 0, 0, 0, 0, 0] * 2,
                    "return_count": [0] * 12,
                }
            ),
            history / f"{previous:%Y-%m}.parquet",
        )
    scoring = ScoringFeatures(
        "x.feature",
        "",
        1,
        lambda batch: {key: np.zeros(batch.num_rows) for key in horizon.targets},
    )
    root = tmp_path / "validation"

    def stop():
        if (root / "2024-03.json").exists():
            raise InterruptedError

    with duckdb.connect() as db:

        def run(cp):
            return evaluate_months(
                db,
                files,
                files,
                tuple(files),
                scoring,
                stock,
                rental_dir=history,
                checkpoint=cp,
                horizon=horizon,
            )

        expected = run(None)
        feb = history / "2024-02.parquet"
        cp = MonthlyCheckpoint(root, {"run_id": "history"}, lambda: None)
        march = root / "2024-03.json"
        partial = root / "2024-03.partial.json"
        with monkeypatch.context() as scoped:
            hide_during_call(scoped, "load_history", feb)
            with pytest.raises(RuntimeError, match="재고 검증 실패"):
                run(cp)
        assert not march.exists()
        before = partial.read_bytes()
        hidden = feb.rename(tmp_path / "feb.parquet")
        with pytest.raises(OSError, match="2024-02"):
            run(cp)
        assert partial.read_bytes() == before
        hidden.rename(feb)
        with pytest.raises(InterruptedError):
            run(MonthlyCheckpoint(root, cp.model, stop))
        assert not partial.exists()
        before = march.read_bytes()
        hidden = feb.rename(tmp_path / "feb.parquet")
        with pytest.raises(OSError, match="2024-02"):
            run(cp)
        assert march.read_bytes() == before
        hidden.rename(feb)
        assert run(cp) == expected
        for duration in horizon.inventory_minutes:
            comp = expected[
                "inventory_comparison" if duration == 60 else "inventory_comparison_120"
            ]
            assert comp["overall"]["samples"] == 2
            assert sum(row["samples"] for row in comp["periods"].values()) == 2
            for row in comp["monthly"].values():
                assert set(row["sample_basis"]) == {
                    "version", "observed_sha256", "common_sha256"
                }
        history.rename(tmp_path / "detached")
        with pytest.raises(OSError, match="rental"):
            run(cp)


@pytest.mark.parametrize("component", ["stock", "rental", "features"])
def test_inventory_directory_io_error_is_not_absence(tmp_path, monkeypatch, component):
    from ai_backend.training.monthly_checkpoint import MonthlyCheckpoint

    cp = MonthlyCheckpoint(tmp_path / "validation", {}, lambda: None)
    original = os.scandir

    def denied(path):
        if Path(path) == tmp_path / component:
            raise PermissionError(component)
        return original(path)

    monkeypatch.setattr(os, "scandir", denied)
    with pytest.raises(PermissionError, match=component):
        evaluate_months(
            None,
            {},
            {},
            ("2024-01",),
            None,
            tmp_path / "stock",
            rental_dir=tmp_path / "rental",
            checkpoint=cp,
        )
    assert not cp.root.exists()


def test_only_selected_evidence_invalidates_checkpoints(tmp_path, monkeypatch):
    from ai_backend.features.registry import RENTAL_COUNTS, TARGET_EVIDENCE_FILES
    from ai_backend.training import model_c_metrics as metrics
    from ai_backend.training.monthly_checkpoint import MonthlyCheckpoint

    history = tmp_path / RENTAL_COUNTS
    history.mkdir(parents=True)
    extract = history.parent / "alternate"
    extract.mkdir()
    for folder in (history, extract):
        (folder / "2023-12.parquet").write_bytes(b"sample")
    evidence = tuple(tmp_path / key for key in TARGET_EVIDENCE_FILES)
    for path in evidence:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"data")
    month = "2024-01"
    files = {month: write_month(tmp_path, month, [[1]] * 4)}
    calls = []

    def load(*args, evidence, **kwargs):
        if evidence:
            assert all(
                p.is_file() and not p.is_relative_to(history.parent) for p in evidence
            )
        calls.append(tuple(p.name for p in evidence) if evidence else None)
        return False

    monkeypatch.setattr(metrics, "load_history", load)
    monkeypatch.setattr(metrics, "score_inventory", lambda *args, **kwargs: None)
    scoring = ScoringFeatures(
        "x.feature",
        "",
        1,
        lambda batch: {key: np.zeros(batch.num_rows) for key in TARGETS},
    )
    with duckdb.connect() as db:

        def run(folder):
            return evaluate_months(
                db,
                files,
                files,
                (month,),
                scoring,
                tmp_path,
                rental_dir=folder,
                drive_root=tmp_path,
                checkpoint=MonthlyCheckpoint(
                    tmp_path / f"cp-{folder.name}", {}, lambda: None
                ),
            )

        run(extract)
        run(history)
        evidence[0].write_bytes(b"changed")
        run(extract)
        run(history)
        assert calls == [None] + [tuple(p.name for p in evidence)] * 2
        hidden = evidence[0].rename(tmp_path / "hidden-evidence")
        run(extract)
        with pytest.raises(OSError, match="수집 근거"):
            run(history)
        hidden.rename(evidence[0])
        run(history)
        assert calls == [None] + [tuple(p.name for p in evidence)] * 2
        evidence[0].write_bytes(b"again")
        monkeypatch.setattr(
            metrics, "score_inventory", lambda *args, **kwargs: evidence[0].unlink()
        )
        with pytest.raises(ValueError, match="변경"):
            run(history)


def test_partial_checkpoint_blocks_missing_directory_on_resume(tmp_path, monkeypatch):
    from ai_backend.training import model_c_metrics as metrics
    from ai_backend.training.monthly_checkpoint import MonthlyCheckpoint

    month = "2024-03"
    stock = tmp_path / "stock"
    stock.mkdir()
    start = datetime.fromisoformat(f"{month}-01T08:00")
    features = tmp_path / f"{month}.parquet"
    pq.write_table(
        pa.table(
            {
                "station_no": ["1"],
                "prediction_at_kst": [start],
                "feature": [1],
                **{f"target_{k}": [1.0] for k in TARGETS},
            }
        ),
        features,
    )
    pq.write_table(
        pa.table(
            {
                "station_no": ["1", "1"],
                "observed_at_kst": [start, start + timedelta(hours=1)],
                "stock_count": [5, 4],
            }
        ),
        stock / f"{month}.parquet",
    )
    scoring = ScoringFeatures(
        "x.feature",
        "",
        1,
        lambda batch: {k: np.zeros(batch.num_rows) for k in TARGETS},
    )
    cp = MonthlyCheckpoint(tmp_path / "validation", {"run_id": "r1"}, lambda: None)

    def fail_inventory(*args, **kwargs):
        raise MemoryError("inventory boom")

    with duckdb.connect() as db:
        with monkeypatch.context() as scoped:
            scoped.setattr(metrics, "score_inventory", fail_inventory)
            with pytest.raises(RuntimeError, match="재고 검증 실패"):
                evaluate_months(
                    db,
                    {month: features},
                    {month: features},
                    (month,),
                    scoring,
                    stock,
                    checkpoint=cp,
                )
        assert not (cp.root / f"{month}.json").exists()
        assert (cp.root / f"{month}.partial.json").is_file()

        # 같은 경로가 살아 있으면 부분 기록은 재사용하지 않고 None을 반환해 재계산한다.
        identity = {
            "version": 2,
            "directories": {"inventory": True},
        }
        assert cp.load(month, identity) is None

        # 이전 부분 기록에서 True였던 경로가 사라지면 완료 저장 없이 OSError로 차단한다.
        stock.rename(tmp_path / "detached-stock")
        with pytest.raises(OSError, match="inventory"):
            evaluate_months(
                db,
                {month: features},
                {month: features},
                (month,),
                scoring,
                stock,
                checkpoint=cp,
            )
        assert not (cp.root / f"{month}.json").exists()

        partial = cp.root / f"{month}.partial.json"
        partial.write_bytes(b"corrupted")
        with pytest.raises(ValueError, match="검증 기록 손상"):
            evaluate_months(
                db,
                {month: features},
                {month: features},
                (month,),
                scoring,
                stock,
                checkpoint=cp,
            )
        assert partial.read_bytes() == b"corrupted"


@pytest.mark.parametrize("link", ["is_symlink", "is_junction"])
@pytest.mark.parametrize("component", ["root", "completed", "partial"])
def test_monthly_checkpoint_load_and_save_reject_links(
    tmp_path, monkeypatch, link, component
):
    from ai_backend.training.inventory_benchmarks import StockErrors
    from ai_backend.training.monthly_checkpoint import MonthlyCheckpoint

    month = "2024-03"
    cp = MonthlyCheckpoint(tmp_path / "validation", {"run_id": "r1"}, lambda: None)
    identity = {"version": 2, "month": month, "directories": {"inventory": True}}
    if component != "partial":
        cp.save(month, identity, {"t": StockErrors(1, 1.0, 1.0, 1.0)}, {})
    cp.save(month, identity, {"t": StockErrors(1, 1.0, 1.0, 1.0)}, {}, partial=True)

    target = {
        "root": cp.root,
        "completed": cp.root / f"{month}.json",
        "partial": cp.root / f"{month}.partial.json",
    }[component]
    original = getattr(Path, link)
    monkeypatch.setattr(Path, link, lambda path: path == target or original(path))

    before = set(cp.root.iterdir())
    if component == "completed":
        assert cp.load(month, identity) is None
        with pytest.raises(OSError, match="inventory"):
            cp.load(month, {**identity, "directories": {"inventory": False}})
    else:
        assert cp.load(month, {**identity, "directories": {"inventory": False}}) is None
        if component == "root":
            assert cp.load(month, identity) is None
    with pytest.raises(OSError, match="링크"):
        cp.save(month, identity, {"t": StockErrors(1, 1.0, 1.0, 1.0)}, {})
    assert set(cp.root.iterdir()) == before


def test_confirmed_stock_disappearing_during_scoring_blocks_completion(
    tmp_path, monkeypatch
):
    from ai_backend.training import model_c_metrics as metrics
    from ai_backend.training.monthly_checkpoint import MonthlyCheckpoint

    month = "2024-03"
    stock = tmp_path / "stock"
    stock.mkdir()
    start = datetime.fromisoformat(f"{month}-01T08:00")
    features = tmp_path / f"{month}.parquet"
    pq.write_table(
        pa.table(
            {
                "station_no": ["1"],
                "prediction_at_kst": [start],
                "feature": [1],
                **{f"target_{k}": [1.0] for k in TARGETS},
            }
        ),
        features,
    )
    scoring = ScoringFeatures(
        "x.feature",
        "",
        1,
        lambda batch: {k: np.zeros(batch.num_rows) for k in TARGETS},
    )

    # 처음부터 재고 파일이 없는 월은 기존처럼 정상 완료된다.
    cp_absent = MonthlyCheckpoint(
        tmp_path / "val-absent", {"run_id": "r0"}, lambda: None
    )
    with duckdb.connect() as db:
        report = evaluate_months(
            db,
            {month: features},
            {month: features},
            (month,),
            scoring,
            stock,
            checkpoint=cp_absent,
        )
        assert report["monthly"][month]["inventory_60"]["samples"] == 0
        assert (cp_absent.root / f"{month}.json").is_file()

        # 확인된 재고 파일이 score_inventory 시점에 일시적으로 사라지면 완료를 차단한다.
        stock_file = stock / f"{month}.parquet"
        pq.write_table(
            pa.table(
                {
                    "station_no": ["1", "1"],
                    "observed_at_kst": [start, start + timedelta(hours=1)],
                    "stock_count": [5, 4],
                }
            ),
            stock_file,
        )
        cp = MonthlyCheckpoint(tmp_path / "val-present", {"run_id": "r1"}, lambda: None)
        real_score = metrics.score_inventory
        real_is_file = Path.is_file

        def blip_during_score(*args, **kwargs):
            with monkeypatch.context() as scoped:
                scoped.setattr(
                    Path,
                    "is_file",
                    lambda path: (
                        False
                        if path == args[1] / stock_file.name
                        else real_is_file(path)
                    ),
                )
                return real_score(*args, **kwargs)

        monkeypatch.setattr(metrics, "score_inventory", blip_during_score)
        with pytest.raises(RuntimeError, match="재고 검증 실패") as failure:
            evaluate_months(
                db,
                {month: features},
                {month: features},
                (month,),
                scoring,
                stock,
                checkpoint=cp,
            )
        assert isinstance(failure.value.__cause__, FileNotFoundError)
        assert not (cp.root / f"{month}.json").exists()
        assert (cp.root / f"{month}.partial.json").is_file()


@pytest.mark.parametrize("change", ["history", "evidence", "deselected", "added"])
def test_shared_history_snapshot(tmp_path, change):
    from ai_backend.training.monthly_checkpoint import (
        InventorySnapshot,
        inventory_inputs,
    )

    stock = tmp_path / "stock"
    history = tmp_path / "history"
    stock.mkdir()
    history.mkdir()
    for month in ("2024-03", "2024-04"):
        (stock / f"{month}.parquet").write_bytes(b"stock")
    feb = history / "2024-02.parquet"
    feb.write_bytes(b"history")
    evidence = (tmp_path / "operations", tmp_path / "coverage")
    for path in evidence:
        path.write_bytes(b"original")
    snapshot = InventorySnapshot()

    def capture(month, selected):
        return inventory_inputs(
            month, date(2024, 5, 1), stock, history, selected, snapshot=snapshot
        )

    capture("2024-03", None if change == "added" else evidence)
    if change == "history":
        feb.write_bytes(b"changed")
    if change == "evidence":
        evidence[0].write_bytes(b"changed")
    with pytest.raises(ValueError, match="변경"):
        capture("2024-04", None if change == "deselected" else evidence)


def month_boundary_inputs(tmp_path, minutes):
    from ai_backend.training.prediction_horizons import PredictionHorizon

    horizon = PredictionHorizon(minutes)
    stock = tmp_path / "stock"
    stock.mkdir()
    files = {}
    for month, start in (
        ("2024-03", datetime(2024, 3, 31, 23)),
        ("2024-04", datetime(2024, 4, 1)),
    ):
        files[month] = tmp_path / f"{month}.parquet"
        pq.write_table(
            pa.table(
                {
                    "station_no": ["1"],
                    "prediction_at_kst": [start],
                    "feature": [1],
                    **{key: [1] for key in horizon.target_columns},
                }
            ),
            files[month],
        )
        times = [start] if month == "2024-03" else [start, start + timedelta(hours=1)]
        pq.write_table(
            pa.table(
                {
                    "station_no": ["1"] * len(times),
                    "observed_at_kst": times,
                    "stock_count": [5] * len(times),
                }
            ),
            stock / files[month].name,
        )
    scoring = ScoringFeatures(
        "x.feature",
        "",
        1,
        lambda batch: {key: np.zeros(batch.num_rows) for key in horizon.targets},
    )
    return files, scoring, stock, horizon


@pytest.mark.parametrize("partial", [True, False])
def test_misnamed_checkpoint_blocks_resume_without_overwrite(tmp_path, partial):
    from ai_backend.training.monthly_checkpoint import MonthlyCheckpoint

    files, scoring, stock, horizon = month_boundary_inputs(tmp_path, 60)
    cp = MonthlyCheckpoint(
        tmp_path / "validation", {"run_id": "misnamed"}, lambda: None
    )
    with duckdb.connect() as db:

        def run():
            return evaluate_months(
                db,
                files,
                files,
                tuple(files),
                scoring,
                stock,
                checkpoint=cp,
                horizon=horizon,
            )

        expected = run()
        completed = cp.root / "2024-03.json"
        pending = cp.root / "2024-03.partial.json"
        if partial:
            import json

            identity = json.loads(completed.read_bytes())["payload"]["identity"]
            cp.save("2024-03", identity, {}, {}, partial=True)
            pending.replace(completed)
        else:
            completed.rename(pending)
        missing = (stock / "2024-03.parquet").rename(tmp_path / "hidden.parquet")
        before = {p: p.read_bytes() for p in cp.root.iterdir()}
        with pytest.raises(ValueError, match="검증 기록 손상"):
            run()
        assert {p: p.read_bytes() for p in cp.root.iterdir()} == before
        if partial:
            completed.rename(pending)
        else:
            pending.rename(completed)
        with pytest.raises(OSError, match="실측 재고"):
            run()
        missing.rename(stock / "2024-03.parquet")
        assert run() == expected


@pytest.mark.parametrize("failure", ["stock", "history", "evidence"])
def test_interrupted_listing_preserves_observed_files(tmp_path, monkeypatch, failure):
    from ai_backend.training.monthly_checkpoint import MonthlyCheckpoint

    files, scoring, stock, horizon = month_boundary_inputs(tmp_path, 60)
    history = tmp_path / "history"
    history.mkdir()
    evidence = tmp_path / "features"
    evidence.mkdir()
    cp = MonthlyCheckpoint(tmp_path / "validation", {"run_id": "listing"}, lambda: None)
    original = os.scandir
    march = stock / "2024-03.parquet"
    failed = {"stock": stock, "history": history, "evidence": evidence}[failure]
    calls = []

    def fail_during_scan(entries):
        if failed == stock:
            yield next(entry for entry in entries if entry.name == march.name)
        raise PermissionError("listing offline")

    @contextmanager
    def interrupted(path):
        path = Path(path)
        if path == stock:
            calls.append(path)
        with original(path) as entries:
            yield fail_during_scan(entries) if path == failed else entries

    with duckdb.connect() as db:

        def run(checkpoint):
            return evaluate_months(
                db,
                files,
                files,
                tuple(files),
                scoring,
                stock,
                rental_dir=history,
                checkpoint=checkpoint,
                horizon=horizon,
            )

        expected = run(None)
        assert expected["monthly"]["2024-03"]["inventory_60"]["samples"] == 1
        with monkeypatch.context() as scoped:
            scoped.setattr(os, "scandir", interrupted)
            with pytest.raises(PermissionError, match="listing offline"):
                run(cp)
        assert calls == [stock]
        partial = cp.root / "2024-03.partial.json"
        before = partial.read_bytes()
        if failure == "evidence":
            # A later, shorter listing must not erase the April dependency.
            failed = stock
            with monkeypatch.context() as scoped:
                scoped.setattr(os, "scandir", interrupted)
                with pytest.raises(PermissionError, match="listing offline"):
                    run(cp)
            assert partial.read_bytes() == before
            april = stock / "2024-04.parquet"
            backup = april.rename(tmp_path / "april")
            with pytest.raises(OSError, match="2024-04"):
                run(cp)
            backup.rename(april)
        hidden = march.rename(tmp_path / "hidden")
        with pytest.raises(OSError, match="실측 재고"):
            run(cp)
        assert partial.read_bytes() == before
        assert not (cp.root / "2024-03.json").exists()
        hidden.rename(march)
        assert run(cp) == expected


def test_checksum_failure_preserves_selected_stock(tmp_path, monkeypatch):
    from ai_backend.training import monthly_checkpoint as checkpoints

    files, scoring, stock, horizon = month_boundary_inputs(tmp_path, 60)
    cp = checkpoints.MonthlyCheckpoint(
        tmp_path / "validation", {"run_id": "hash"}, lambda: None
    )
    original = checkpoints.checksum

    def fail(path):
        if path.name == "2024-04.parquet":
            raise PermissionError("offline")
        return original(path)

    with duckdb.connect() as db:

        def run(checkpoint):
            return evaluate_months(
                db,
                files,
                files,
                tuple(files),
                scoring,
                stock,
                checkpoint=checkpoint,
                horizon=horizon,
            )

        expected = run(None)
        with monkeypatch.context() as scoped:
            scoped.setattr(checkpoints, "checksum", fail)
            with pytest.raises(PermissionError, match="offline"):
                run(cp)
        partial = cp.root / "2024-03.partial.json"
        before = partial.read_bytes()
        path = stock / "2024-03.parquet"
        hidden = path.rename(tmp_path / "hidden")
        with pytest.raises(OSError, match="실측 재고"):
            run(cp)
        assert partial.read_bytes() == before
        hidden.rename(path)
        assert run(cp) == expected


def test_independent_evaluation_fixes_evidence_at_start(tmp_path, monkeypatch):
    from ai_backend.features.registry import TARGET_EVIDENCE_FILES
    from ai_backend.training import model_c_metrics as metrics

    files, scoring, stock, horizon = month_boundary_inputs(tmp_path, 60)
    rental = tmp_path / "rental"
    rental.mkdir()

    def progress(month):
        if month == "2024-04":
            folder = tmp_path / "features"
            folder.mkdir()
            for relative in TARGET_EVIDENCE_FILES:
                (folder / Path(relative).name).touch()

    seen = []

    def history(*args, evidence, **kwargs):
        seen.append(evidence)
        return False

    monkeypatch.setattr(metrics, "load_history", history)
    with duckdb.connect() as db:
        evaluate_months(
            db,
            files,
            files,
            tuple(files),
            scoring,
            stock,
            rental_dir=rental,
            horizon=horizon,
            progress=progress,
        )
    assert seen == [None, None]


def test_scoring_error_survives_partial_write_failure(tmp_path, monkeypatch):
    from ai_backend.training import model_c_metrics as metrics
    from ai_backend.training.monthly_checkpoint import MonthlyCheckpoint

    files, scoring, stock, horizon = month_boundary_inputs(tmp_path, 60)
    cp = MonthlyCheckpoint(tmp_path / "validation", {"run_id": "score"}, lambda: None)

    def no_space(*args, **kwargs):
        raise OSError("disk full")

    def fail(*args, **kwargs):
        monkeypatch.setattr(MonthlyCheckpoint, "save", no_space)
        raise ValueError("original error")

    monkeypatch.setattr(metrics, "score_inventory", fail)
    with (
        duckdb.connect() as db,
        pytest.raises(RuntimeError, match="original error") as caught,
    ):
        evaluate_months(
            db,
            files,
            files,
            tuple(files),
            scoring,
            stock,
            horizon=horizon,
            checkpoint=cp,
        )
    assert isinstance(caught.value.__cause__, ValueError)
    assert (cp.root / "2024-03.partial.json").exists()


def test_recompute_v3_and_reject_corrupt_copy(tmp_path, monkeypatch):
    import json

    from ai_backend.training import monthly_checkpoint as checkpoints

    files, scoring, stock, horizon = month_boundary_inputs(tmp_path, 60)
    cp = checkpoints.MonthlyCheckpoint(
        tmp_path / "validation", {"run_id": "v3"}, lambda: None
    )
    with duckdb.connect() as db:

        def run():
            return evaluate_months(
                db,
                files,
                files,
                tuple(files),
                scoring,
                stock,
                checkpoint=cp,
                horizon=horizon,
            )

        expected = run()
        path = cp.root / "2024-03.json"
        record = json.loads(path.read_bytes())
        record["payload"]["identity"]["version"] = 3
        record["sha256"] = checkpoints.digest(record["payload"])
        old = json.dumps(record).encode()
        path.write_bytes(old)
        with monkeypatch.context() as scoped:
            scoped.setattr(
                checkpoints.shutil,
                "copyfile",
                lambda src, dst: dst.write_bytes(b"broken"),
            )
            with pytest.raises(ValueError, match="복사 중"):
                run()
        assert path.read_bytes() == old
        assert (cp.root / "2024-03.partial.json").exists()
        assert run() == expected
        assert json.loads(path.read_bytes())["payload"]["identity"]["version"] == 4


def test_inventory_source_swap_during_scoring(tmp_path, monkeypatch):
    from ai_backend.training import model_c_metrics as metrics
    from ai_backend.training.monthly_checkpoint import MonthlyCheckpoint

    files, scoring, stock, horizon = month_boundary_inputs(tmp_path, 60)
    cp = MonthlyCheckpoint(tmp_path / "validation", {"run_id": "swap"}, lambda: None)
    april = stock / "2024-04.parquet"
    original = metrics.score_inventory
    staged = []

    def swap(*args, **kwargs):
        staged.append(args[1])
        backup = april.rename(tmp_path / "original.parquet")
        try:
            table = pq.read_table(backup)
            pq.write_table(table.set_column(2, "stock_count", pa.array([9, 5])), april)
            return original(*args, **kwargs)
        finally:
            backup.replace(april)

    with duckdb.connect() as db:

        def run(checkpoint):
            return evaluate_months(
                db,
                files,
                files,
                tuple(files),
                scoring,
                stock,
                checkpoint=checkpoint,
                horizon=horizon,
            )

        expected = run(None)
        with monkeypatch.context() as scoped:
            scoped.setattr(metrics, "score_inventory", swap)
            assert run(cp) == expected
        assert staged and all(not path.exists() for path in staged)
        assert run(cp) == expected
        completed = cp.root / "2024-03.json"
        completed.write_bytes(b"broken")
        (stock / "2024-03.parquet").rename(tmp_path / "hidden.parquet")
        with pytest.raises(ValueError, match="검증 기록 손상"):
            run(cp)
        assert completed.read_bytes() == b"broken"


@pytest.mark.parametrize("change", ["replace", "remove", "after_score"])
def test_validation_input_consistency(tmp_path, monkeypatch, change):
    from ai_backend.training import model_c_metrics as metrics
    from ai_backend.training.monthly_checkpoint import MonthlyCheckpoint

    files, scoring, stock, horizon = month_boundary_inputs(tmp_path, 60)
    cp = MonthlyCheckpoint(tmp_path / "validation", {"run_id": "r1"}, lambda: None)
    april = stock / "2024-04.parquet"
    hidden = tmp_path / "hidden.parquet"

    def progress(month):
        if month == "2024-04":
            april.rename(hidden)
            if change == "replace":
                table = pq.read_table(hidden)
                pq.write_table(
                    table.set_column(2, "stock_count", pa.array([9, 5])), april
                )

    original = metrics.score_inventory

    def remove_after_score(*args, **kwargs):
        original(*args, **kwargs)
        april.rename(hidden)

    with duckdb.connect() as db:

        def run(checkpoint, callback=None):
            return evaluate_months(
                db,
                files,
                files,
                tuple(files),
                scoring,
                stock,
                checkpoint=checkpoint,
                horizon=horizon,
                progress=callback,
            )

        with monkeypatch.context() as scoped:
            if change == "after_score":
                scoped.setattr(metrics, "score_inventory", remove_after_score)
            with pytest.raises(ValueError, match="변경"):
                run(cp, progress)
        assert not (cp.root / "2024-04.json").exists()
        if change == "after_score":
            assert (cp.root / "2024-03.partial.json").is_file()
            assert not (cp.root / "2024-03.json").exists()
        if change != "replace":
            with pytest.raises(OSError, match="2024-04"):
                run(cp)
            hidden.rename(april)
        assert run(cp) == run(None)


@pytest.mark.parametrize("changed_month", ["2024-03", "2024-04"])
def test_cached_month_inputs_checked_until_final_result(tmp_path, changed_month):
    from ai_backend.training.monthly_checkpoint import MonthlyCheckpoint

    files, scoring, stock, horizon = month_boundary_inputs(tmp_path, 60)
    cp = MonthlyCheckpoint(tmp_path / "validation", {"run_id": "cached"}, lambda: None)
    path = stock / files[changed_month].name
    hidden = tmp_path / "hidden.parquet"

    def progress(month):
        if month == "2024-04":
            path.rename(hidden)

    with duckdb.connect() as db:

        def run(callback=None):
            return evaluate_months(
                db,
                files,
                files,
                tuple(files),
                scoring,
                stock,
                checkpoint=cp,
                horizon=horizon,
                progress=callback,
            )

        expected = run()
        before = {p: p.read_bytes() for p in cp.root.iterdir()}
        with pytest.raises(ValueError, match="변경"):
            run(progress)
        assert {p: p.read_bytes() for p in cp.root.iterdir()} == before
        hidden.rename(path)
        assert run() == expected


@pytest.mark.parametrize("minutes", [60, 120])
def test_resume_requires_next_month_stock_used_at_month_end(
    tmp_path, minutes, monkeypatch
):
    from ai_backend.training.monthly_checkpoint import MonthlyCheckpoint

    files, scoring, stock, horizon = month_boundary_inputs(tmp_path, minutes)
    root = tmp_path / "validation"
    march = root / "2024-03.json"

    def stop():
        if march.exists():
            raise InterruptedError

    with duckdb.connect() as db:

        def run(cp):
            return evaluate_months(
                db,
                files,
                files,
                tuple(files),
                scoring,
                stock,
                checkpoint=cp,
                horizon=horizon,
            )

        expected = run(None)
        assert expected["monthly"]["2024-03"][f"inventory_{minutes}"]["samples"] == 1
        model = {"run_id": "r1"}
        april = stock / "2024-04.parquet"
        cp = MonthlyCheckpoint(root, model, lambda: None)
        with monkeypatch.context() as scoped:
            hide_during_call(scoped, "score_inventory", april)
            with pytest.raises(RuntimeError, match="재고 검증 실패"):
                run(cp)
        assert not march.exists()
        assert (root / "2024-03.partial.json").is_file()
        with pytest.raises(InterruptedError):
            run(MonthlyCheckpoint(root, model, stop))
        before = march.read_bytes()
        hidden = april.rename(tmp_path / "hidden.parquet")
        with pytest.raises(OSError, match="2024-04"):
            run(cp)
        assert march.read_bytes() == before
        assert not (root / "2024-04.json").exists()
        hidden.rename(april)
        assert run(cp) == expected


@pytest.mark.parametrize("prior_empty_result", [False, True])
def test_missing_stock_file_in_existing_dir_blocks_resume_and_recovers(
    tmp_path, monkeypatch, prior_empty_result
):
    from ai_backend.training import model_c_metrics as metrics
    from ai_backend.training.monthly_checkpoint import MonthlyCheckpoint

    month = "2024-03"
    stock = tmp_path / "stock"
    stock.mkdir()
    start = datetime.fromisoformat(f"{month}-01T08:00")
    features = tmp_path / f"{month}.parquet"
    pq.write_table(
        pa.table(
            {
                "station_no": ["1"],
                "prediction_at_kst": [start],
                "feature": [1],
                **{f"target_{k}": [1.0] for k in TARGETS},
            }
        ),
        features,
    )
    stock_file = stock / f"{month}.parquet"
    pq.write_table(
        pa.table(
            {
                "station_no": ["1", "1"],
                "observed_at_kst": [start, start + timedelta(hours=1)],
                "stock_count": [5, 4],
            }
        ),
        stock_file,
    )
    scoring = ScoringFeatures(
        "x.feature",
        "",
        1,
        lambda batch: {k: np.zeros(batch.num_rows) for k in TARGETS},
    )
    cp = MonthlyCheckpoint(tmp_path / "validation", {"run_id": "r1"}, lambda: None)

    def fail_inventory(*args, **kwargs):
        raise MemoryError("inventory boom")

    with duckdb.connect() as db:
        completed_path = cp.root / f"{month}.json"
        hidden = tmp_path / "hidden-stock.parquet"
        original = None
        if prior_empty_result:
            # 재고 없이 완료한 뒤 자료가 도착해 재검증하는 경우.
            stock_file.rename(hidden)
            files = {month: features}
            empty = evaluate_months(
                db, files, files, (month,), scoring, stock, checkpoint=cp
            )
            assert empty["monthly"][month]["inventory_60"]["samples"] == 0
            original = completed_path.read_bytes()
            hidden.rename(stock_file)

        # 1) 부분 기록(.partial.json) 생성 후 재고 폴더는 유지한 채 파일만 이동
        with monkeypatch.context() as scoped:
            scoped.setattr(metrics, "score_inventory", fail_inventory)
            with pytest.raises(RuntimeError, match="재고 검증 실패"):
                evaluate_months(
                    db,
                    {month: features},
                    {month: features},
                    (month,),
                    scoring,
                    stock,
                    checkpoint=cp,
                )
        partial_path = cp.root / f"{month}.partial.json"
        assert partial_path.is_file()
        partial_snapshot = partial_path.read_bytes()

        stock_file.rename(hidden)
        assert stock.is_dir()
        with pytest.raises(OSError, match="실측 재고 파일"):
            evaluate_months(
                db,
                {month: features},
                {month: features},
                (month,),
                scoring,
                stock,
                checkpoint=cp,
            )
        if original is None:
            assert not completed_path.exists()
        else:
            assert completed_path.read_bytes() == original
        assert partial_path.read_bytes() == partial_snapshot

        # 다른 실행 ID의 재개는 타 실행의 이전 기록에 막히지 않는다.
        other = MonthlyCheckpoint(cp.root, {"run_id": "r2"}, lambda: None)
        assert (
            other.load(
                month,
                {
                    "version": 2,
                    "model": {"run_id": "r2"},
                    "month": month,
                    "inputs": {"stock": None},
                    "directories": {"inventory": True},
                },
            )
            is None
        )

        # 파일 복원 후 재개하면 재고 지표까지 정상 계산하고 완료 기록을 저장한다.
        hidden.rename(stock_file)
        report = evaluate_months(
            db,
            {month: features},
            {month: features},
            (month,),
            scoring,
            stock,
            checkpoint=cp,
        )
        assert report["monthly"][month]["inventory_60"]["samples"] == 1
        assert completed_path.is_file() and not partial_path.exists()
        completed_snapshot = completed_path.read_bytes()

        # 2) 완료 기록(.json)이 있는 상태에서 재고 폴더는 유지한 채 파일만 이동
        stock_file.rename(hidden)
        with pytest.raises(OSError, match="실측 재고 파일"):
            evaluate_months(
                db,
                {month: features},
                {month: features},
                (month,),
                scoring,
                stock,
                checkpoint=cp,
            )
        assert completed_path.read_bytes() == completed_snapshot

        # 다시 복원 후 재개하면 정상 완료 결과를 반환한다.
        hidden.rename(stock_file)
        resumed = evaluate_months(
            db,
            {month: features},
            {month: features},
            (month,),
            scoring,
            stock,
            checkpoint=cp,
        )
        assert resumed["monthly"][month]["inventory_60"]["samples"] == 1

        # 3) 처음부터 재고 파일이 없었던 월은 재개 시에도 정상 완료된다.
        empty_stock = tmp_path / "empty-stock"
        empty_stock.mkdir()
        cp_empty = MonthlyCheckpoint(
            tmp_path / "val-empty", {"run_id": "r3"}, lambda: None
        )
        first = evaluate_months(
            db,
            {month: features},
            {month: features},
            (month,),
            scoring,
            empty_stock,
            checkpoint=cp_empty,
        )
        second = evaluate_months(
            db,
            {month: features},
            {month: features},
            (month,),
            scoring,
            empty_stock,
            checkpoint=cp_empty,
        )
        assert first["monthly"][month]["inventory_60"]["samples"] == 0
        assert second == first


def test_interrupted_listing_preserves_next_month_regardless_of_scan_order(
    tmp_path, monkeypatch
):
    import os

    from ai_backend.training.monthly_checkpoint import MonthlyCheckpoint

    files, scoring, stock, horizon = month_boundary_inputs(tmp_path, 60)
    march = stock / "2024-03.parquet"
    april = stock / "2024-04.parquet"
    real_scandir = os.scandir

    class ReverseFailScan:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def __iter__(self):
            entries = {entry.name: entry for entry in real_scandir(stock)}
            yield entries["2024-04.parquet"]
            raise PermissionError("listing offline")

    def interrupted_scan(path):
        if Path(path) == stock:
            return ReverseFailScan()
        return real_scandir(path)

    cp = MonthlyCheckpoint(tmp_path / "validation", {"run_id": "order"}, lambda: None)
    with duckdb.connect() as db:

        def run(checkpoint):
            return evaluate_months(
                db,
                files,
                files,
                tuple(files),
                scoring,
                stock,
                checkpoint=checkpoint,
                horizon=horizon,
            )

        expected = run(None)
        assert expected["monthly"]["2024-03"]["inventory_60"]["samples"] == 1
        assert expected["monthly"]["2024-04"]["inventory_60"]["samples"] == 1

        # 4월 파일이 먼저 열거된 뒤 OSError가 발생해도 3월(next)·4월(stock) 의존성이 보존된다.
        with monkeypatch.context() as scoped:
            scoped.setattr(os, "scandir", interrupted_scan)
            with pytest.raises(PermissionError, match="listing offline"):
                run(cp)
        assert (cp.root / "2024-03.partial.json").is_file()
        assert (cp.root / "2024-04.partial.json").is_file()

        # 두 파일이 모두 빠진 채 재개하면 0건으로 완료되지 않고 차단된다.
        hidden_march = march.rename(tmp_path / "hidden-march.parquet")
        hidden_april = april.rename(tmp_path / "hidden-april.parquet")
        with pytest.raises(OSError, match="2024-04"):
            run(cp)
        assert not (cp.root / "2024-03.json").exists()
        assert not (cp.root / "2024-04.json").exists()

        # 두 파일이 복원되면 정상 재개되어 전체 표본을 복구한다.
        hidden_march.rename(march)
        hidden_april.rename(april)
        assert run(cp) == expected

        # 반대로 3월 재고가 원래 없고 4월 재고만 존재하던 상황에서는 복구 후 교착하지 않는다.
        cp_absent = MonthlyCheckpoint(
            tmp_path / "validation-absent", {"run_id": "order-absent"}, lambda: None
        )
        march.rename(hidden_march)
        with monkeypatch.context() as scoped:
            scoped.setattr(os, "scandir", interrupted_scan)
            with pytest.raises(PermissionError, match="listing offline"):
                run(cp_absent)
        recovered = run(cp_absent)
        assert recovered["monthly"]["2024-03"]["inventory_60"]["samples"] == 0
        assert recovered["monthly"]["2024-04"]["inventory_60"]["samples"] == 1

        # 재고가 없는 3월은 과거 이용량 폴더 열거 실패 시 불필요한 1월 이용량을 필수 입력으로 남기지 않는다.
        rental_dir = tmp_path / "rental"
        rental_dir.mkdir()
        jan = rental_dir / "2024-01.parquet"
        jan.write_bytes(b"unused-jan")

        class RentalFailScan:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def __iter__(self):
                entries = {entry.name: entry for entry in real_scandir(rental_dir)}
                yield entries["2024-01.parquet"]
                raise PermissionError("rental offline")

        def rental_interrupted_scan(path):
            if Path(path) == rental_dir:
                return RentalFailScan()
            return real_scandir(path)

        cp_no_stock = MonthlyCheckpoint(
            tmp_path / "validation-no-stock",
            {"run_id": "order-no-stock"},
            lambda: None,
        )
        with monkeypatch.context() as scoped:
            scoped.setattr(os, "scandir", rental_interrupted_scan)
            with pytest.raises(PermissionError, match="rental offline"):
                evaluate_months(
                    db,
                    files,
                    files,
                    tuple(files),
                    scoring,
                    stock,
                    rental_dir=rental_dir,
                    checkpoint=cp_no_stock,
                    horizon=horizon,
                )
        jan.unlink()
        resumed = evaluate_months(
            db,
            files,
            files,
            tuple(files),
            scoring,
            stock,
            rental_dir=rental_dir,
            checkpoint=cp_no_stock,
            horizon=horizon,
        )
        assert resumed["monthly"]["2024-03"]["inventory_60"]["samples"] == 0
        assert resumed["monthly"]["2024-04"]["inventory_60"]["samples"] == 1


@pytest.mark.parametrize("minutes", [30, 60, 120])
def test_paired_flow_statistics_by_horizon(tmp_path, minutes):
    from ai_backend.training.prediction_horizons import PredictionHorizon

    horizon = PredictionHorizon(minutes)
    columns = {"feature": [0, 1, 2, 3]}
    for key in horizon.targets:
        columns[f"target_{key}"] = (
            [1, 3, None, None] if key.startswith("rental_0") else [0, 0, 0, None]
        )
    source = tmp_path / "batch.parquet"
    pq.write_table(pa.table(columns), source)

    def predict(batch):
        index = batch.column(0).to_numpy()
        return {
            key: np.array([0, 2, 100, 100])[index]
            if key == "rental_0_30"
            else np.ones(len(index))
            for key in horizon.targets
        }

    with duckdb.connect() as db:
        files = {"2024-01": source}
        result = evaluate_months(
            db,
            files,
            files,
            tuple(files),
            ScoringFeatures("x.feature", "", 1, predict),
            None,
            horizon=horizon,
            include_inventory=False,
        )
    scores = result["overall"]
    assert set(scores) == set(horizon.flow_metrics)
    assert scores["rental_0_30"] == {
        "samples": 2,
        "candidate_samples": 3,
        "mae": 1,
        "mse": 1,
        "rmse": 1,
        "bias": -1,
        "wape": 50,
        "r2": 0,
    }
    assert scores["return_0_30"]["bias"] == 1
    assert scores["return_0_30"]["wape"] is None
    assert scores["return_0_30"]["r2"] is None
    if minutes >= 60:
        assert scores["rental_0_60"]["r2"] == 1
        assert scores["rental_0_60"]["wape"] == 0
        assert scores["rental_0_60"]["samples"] == 2
    if minutes == 120:
        assert scores["rental_0_120"]["bias"] == 1
        assert scores["rental_0_120"]["wape"] == 50
        assert scores["return_0_120"]["bias"] == 3


def test_flow_batches_match_direct_and_keep_invalid_prediction_error():
    from ai_backend.training.flow_errors import FlowErrors

    actual = np.array([0.0, 0.0, 5.0, np.inf, 12.0, np.nan])
    predicted = np.array([1.0, 8.0, 2.0, 40.0, 14.0, 16.0])
    total = FlowErrors()
    for subset in (slice(0, 2), slice(2, 6)):
        total.add_pairs(actual[subset], predicted[subset], len(actual[subset]))
    assert total.report() == pytest.approx(
        {
            "samples": 4,
            "candidate_samples": 6,
            "mae": 3.5,
            "mse": 19.5,
            "rmse": math.sqrt(19.5),
            "bias": 2,
            "wape": 1400 / 17,
            "r2": 1 - 78 / 96.75,
        }
    )
    predicted[-1] = np.nan
    with pytest.raises(ValueError, match="예측값"):
        total.add_pairs(actual, predicted, 6)


def test_stock_failure_is_distinct_from_missing_observations(tmp_path, monkeypatch):
    import json

    from ai_backend.training import model_c_metrics
    from ai_backend.training.model_catalog import read_report
    from ai_backend.ui.model_c_results import inventory_status

    files = {m: write_month(tmp_path, m, [[1]] * 4) for m in ("2024-01", "2024-02")}
    scoring = ScoringFeatures(
        "x.feature", "", 1, lambda b: {k: np.ones(b.num_rows) for k in TARGETS}
    )
    original = model_c_metrics.score_inventory

    def fail_second(db, folder, path, month, *args, **kwargs):
        if month == "2024-02":
            raise OSError("offline")
        return original(db, folder, path, month, *args, **kwargs)

    monkeypatch.setattr(model_c_metrics, "score_inventory", fail_second)
    with duckdb.connect() as db:
        result = evaluate_months(db, files, files, tuple(files), scoring, None)
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(result), encoding="utf8")
    saved = read_report(path, "features-base")
    assert saved["pooled_flows"] == result["pooled_flows"]
    status = inventory_status(saved, 60)
    assert "미완료" in status
    assert "2024-01 실측 부족" in status
    assert "2024-02 실측 조회 실패" in status
    assert saved["inventory_comparison"]["overall"]["candidate_samples"] is None


def test_constant_fractional_observations_have_no_r2_across_batches():
    from ai_backend.training.flow_errors import FlowErrors

    total = FlowErrors()
    for size in (3, 2):
        total.add_pairs(np.full(size, 0.1), np.ones(size), size)
    assert total.report()["r2"] is None
    assert total.report()["bias"] == pytest.approx(0.9)
