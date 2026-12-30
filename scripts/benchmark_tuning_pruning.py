"""Small synthetic Seoul control. Never reads an existing dataset or writes a Study."""

import json
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
import optuna
import pyarrow as pa
import pyarrow.parquet as pq

from ai_backend.training import tune_model_c as tuning
from ai_backend.training.build_targets import RECORDED_TARGET_BASIS
from ai_backend.training.model_c_preparation import prepare_model_c_data
from ai_backend.training.prediction_horizons import PredictionHorizon
from ai_backend.training.train_model_c import Selection
from ai_backend.training.tuning_monitor import MonitorSpec, build_monitor
from ai_backend.training.tuning_observer import TuningObserver
from ai_backend.training.tuning_pruning import PruningSpec
from ai_backend.training.tuning_space import build_tuning_space

RATES = (0.08, 0.13, 0.10, 0.01, 0.18, 0.025, 0.16, 0.06)
ROUNDS = 40
HORIZON = PredictionHorizon(120)
CHOICE = Selection("features-base", ("2025-06",), "2025-07", "2025-07", 120)


def fixture(root):
    rng = np.random.default_rng(42)
    sources = {}
    for month in ("2025-06", "2025-07"):
        folder = root / CHOICE.profile / month
        folder.mkdir(parents=True)
        (folder / "manifest.json").write_text(
            json.dumps(
                {
                    "region": "seoul",
                    "month": month,
                    "max_minutes": 120,
                    "target_basis": RECORDED_TARGET_BASIS,
                    "target_columns": list(HORIZON.target_columns),
                    "target_windows": ["0_30", "30_60", "60_120"],
                }
            ),
            encoding="utf-8",
        )
        # Two weeks, one station. Generate the labels and the net stock change
        # from the same 10-minute flows. Leave room for the last two hours.
        n = 14 * 144
        slots = np.arange(n + 12) % 144
        peak = np.sin(2 * np.pi * slots / 144)
        flows = [rng.poisson(1.5 + sign * peak) for sign in (1, -1)]
        times = [
            datetime.fromisoformat(month + "-01") + timedelta(minutes=i * 10)
            for i in range(n + 12)
        ]
        keys = {"station_no": ["1"] * n, "prediction_at_kst": times[:n]}
        x, y = folder / "features.parquet", folder / "targets.parquet"
        pq.write_table(pa.table({**keys, "slot_10min": slots[:n]}), x)
        labels = {}
        for col, (lo, hi), flow in zip(
            HORIZON.target_columns,
            [p for p in HORIZON.intervals for _ in flows],
            flows * len(HORIZON.intervals),
            strict=True,
        ):
            labels[col] = sum(flow[i : n + i] for i in range(lo // 10, hi // 10))
        pq.write_table(pa.table({**keys, **labels}), y)
        sources[month] = (x, y)
    stock = 500 + np.r_[0, (flows[1] - flows[0]).cumsum()[:-1]]
    pq.write_table(
        pa.table(
            {
                "station_no": ["1"] * len(times[::6]),
                "observed_at_kst": times[::6],
                "stock_count": stock[::6],
            }
        ),
        root / "2025-07.parquet",
    )
    return sources


def run(root, prune, rates):
    space = build_tuning_space(
        "lightgbm",
        objectives=["regression"],
        ranges={"learning_rate": [0.01, 0.2]},
        fixed_settings={"rounds": ROUNDS, "num_threads": 1, "min_data_in_leaf": 10},
    )
    models, fits, validations, monitor, setup = [], [], [], [], []

    def timed(func, times, capture=None):
        def wrapped(*args, **kwargs):
            start = perf_counter()
            try:
                result = func(*args, **kwargs)
            finally:
                times.append(perf_counter() - start)
            if capture is not None:
                capture.append(result)
            return result

        return wrapped

    def enqueue(study):
        for rate in rates:
            study.enqueue_trial({"learning_rate": rate})

    score = TuningObserver.monitor_score

    def record(self, elapsed):
        monitor.append(elapsed)
        score(self, elapsed)

    with (
        patch.object(tuning, "fit_model_c", timed(tuning.fit_model_c, fits, models)),
        patch.object(tuning, "score_model_c", timed(tuning.score_model_c, validations)),
        patch.object(tuning, "build_monitor", timed(tuning.build_monitor, setup)),
        patch.object(TuningObserver, "monitor_score", record),
    ):
        start = perf_counter()
        study = tuning.tune_model_c(
            root,
            CHOICE,
            space,
            seed=42,
            n_trials=len(RATES),
            on_study_ready=enqueue,
            tuning_options={"pruning": {}} if prune else {},
        )
        wall = perf_counter() - start
    report = tuning.study_summary(study)
    assert tuple(t.params["learning_rate"] for t in study.trials) == rates
    kept = [row["trial"] for row in report["ranking"]]
    assert len(kept) == len(models) == len(validations)
    assert report["trial_counts"].get("PRUNED", 0) + len(kept) == len(RATES)
    skipped = sum(
        t.user_attrs["pruning_steps"][-1]["skipped_targets"]
        for t in study.trials
        if t.state == optuna.trial.TrialState.PRUNED
    )
    return {
        "wall": wall,
        "kept": kept,
        "skipped": skipped,
        "extra": sum(monitor + setup),
        "models": models,
        "fits": fits,
        "validations": validations,
        "report": report,
    }


def replay(data, full):
    # Counterfactual only. Never fit a second set of trees or charge future reports.
    start = perf_counter()
    sample = build_monitor(data, MonitorSpec())
    history = []
    saved = 0.0
    rejected = {}
    for i, models in enumerate(full["models"]):
        scores = []
        for step, fraction in enumerate((0.25, 0.50, 0.75)):
            value = sample.average(
                {
                    target: sample.score(
                        target,
                        model.predict(
                            sample.for_target(target).X,
                            num_iteration=int(ROUNDS * fraction),
                            num_threads=1,
                        ),
                    )
                    for target, model in models.items()
                }
            )
            if len(history) >= PruningSpec().min_references and value > median(
                row[step] for _, row in history
            ):
                saved += (1 - fraction) * full["fits"][i] + full["validations"][i]
                rejected[i] = fraction
                break
            scores.append(value)
        else:
            history.append((i, scores))
    extra = perf_counter() - start
    return {
        "wall": full["wall"] - saved + extra,
        "extra": extra,
        "skipped": 0,
        "kept": [i for i, _ in history],
        "rejected": rejected,
    }


def compare(root, sources, rates, pair_first):
    runs = {p: run(root, p, rates) for p in (pair_first, not pair_first)}
    full, pair = runs[False], runs[True]
    order = full["kept"]
    assert len(order) == len(RATES)
    assert pair["kept"] == [i for i in order if i in pair["kept"]]
    for i in pair["kept"]:
        assert (
            full["report"]["trials"][i]["score"] == pair["report"]["trials"][i]["score"]
        )
    with prepare_model_c_data(
        root,
        CHOICE.profile,
        sources,
        ("2025-06",),
        ("2025-07",),
        threads=1,
        horizon=HORIZON,
    ) as data:
        tree = replay(data, full)
        # Inventory is an independent diagnostic outside the timing and decisions.
        stocks = [
            tuning.score_model_c(data, models, threads=1, inventory_dir=root)[
                "overall"
            ]["inventory_120"]["mae"]
            for models in full["models"]
        ]
    assert all(v is not None for v in stocks)
    stock_order = sorted(order, key=stocks.__getitem__)
    rows = {}
    for name, result in (("full", full), ("pair", pair), ("tree", tree)):
        kept = result["kept"]
        winner = next(i for i in order if i in kept)
        overall = full["report"]["trials"][winner]["validation"]["overall"]
        rows[name] = {
            "wall": result["wall"],
            "extra": result["extra"],
            "net": full["wall"] - result["wall"],
            "skipped": result["skipped"],
            "lost": sorted(set(order[:3]) - set(kept)),
            "winner": winner,
            "kept": [i for i in order if i in kept],
            "long_rmse": mean(
                overall[d + "_0_120"]["rmse"] for d in ("rental", "return")
            ),
            "stock_rank": stock_order.index(winner) + 1,
            "stock_mae": stocks[winner],
            "stock_order": [i for i in stock_order if i in kept],
            "rejected": result.get("rejected"),
        }
    return rows


if __name__ == "__main__":
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with TemporaryDirectory() as folder:
        root = Path(folder)
        sources = fixture(root)
        for index in range(3):
            for rates in (RATES, RATES[::-1]):
                comparison = compare(root, sources, rates, bool(index % 2))
                print(json.dumps({"rates": rates, **comparison}), flush=True)
