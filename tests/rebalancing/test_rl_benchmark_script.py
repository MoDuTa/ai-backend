"""독립 벤치마크가 엔진과 기존 실험을 바꾸지 않는지 확인한다."""

import json
from argparse import Namespace
from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from ai_backend.rebalancing.adapters.base import CityDay
from ai_backend.rebalancing.contracts import (
    CenterState,
    Demand,
    Mileage,
    NetworkSnapshot,
    StationAction,
    StationForecast,
    StationState,
    TruckTask,
    Usage,
)
from ai_backend.rebalancing.engine import (
    EventKind,
    SimulationEngine,
    Trip,
    TruckCompletion,
)
from ai_backend.rebalancing.evaluation.dispatch import mock_network
from ai_backend.rebalancing.predictors import FixedDemandPredictor


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import benchmark_rl

    return benchmark_rl


def test_measurement_restores_methods_on_exception(bench):
    original = SimulationEngine._execute_step
    meter = bench.Meter()
    with pytest.raises(RuntimeError, match="중단"), ExitStack() as stack:
        meter.instrument(stack, None, "unused")
        assert SimulationEngine._execute_step is not original
        raise RuntimeError("중단")
    assert SimulationEngine._execute_step is original


def test_meter_preserves_boundary_order_bikes_and_payments(bench):
    at = datetime(2025, 7, 2, tzinfo=timezone(timedelta(hours=9)))
    boundary = at + timedelta(minutes=10)
    initial = NetworkSnapshot(
        at,
        (StationState("A", "west", 3, 1, True), StationState("B", "west", 3, 0, True)),
        (CenterState("west", 1, 1, 0, 1),),
    )

    def replay():
        engine = SimulationEngine(
            initial,
            [
                Trip("out", at, boundary, "A", "B"),
                Trip("back", boundary, boundary + timedelta(minutes=5), "B", "A"),
            ],
        )
        engine.schedule_completion(
            TruckCompletion("truck", boundary, TruckTask("vehicle", "B", delivery=1))
        )
        return engine.step(), engine.step({"B": StationAction(Mileage.RENTAL_100)})

    original = replay()
    meter = bench.Meter()
    with ExitStack() as stack:
        meter.instrument(stack, None, "unused")
        first, second = replay()
    assert (first, second) == original
    assert [(e.kind, e.after) for e in second.events if e.at == boundary] == [
        (EventKind.RETURN, 1),
        (EventKind.TRUCK, 2),
        (EventKind.RENTAL, 1),
    ]
    assert first.balance.total == second.balance.total == 2
    assert meter.totals["events"] == 5
    assert meter.totals["same_time_RETURN_TRUCK"] == 1
    assert meter.totals["same_time_TRUCK_RENTAL"] == 1
    assert meter.totals["approved_points"] == 100
    assert meter.totals["approved_payments"] == 1
    assert meter.totals["completed"] == meter.totals["delivered"] == 1
    assert meter.totals["picked_up"] == 0

    # 원래 엔진에는 손대지 않고 계측에 들어오는 결과만 바꿔 회귀 감지를 확인한다.
    broken = replace(second.balance, stations=second.balance.stations + 1)
    with pytest.raises(RuntimeError, match="수량 보존"):
        meter.record_step(first.balance, replace(second, balance=broken))
    with pytest.raises(RuntimeError, match="지급액"):
        meter.record_step(first.balance, replace(second, payments=()))
    with pytest.raises(RuntimeError, match="시각 역전"):
        meter.record_step(first.balance, replace(second, events=second.events[::-1]))


def test_summary_ignores_warmup_and_never_extrapolates_short_runs(bench, tmp_path):
    for i, time in enumerate([500, 1, 3, 2]):
        row = {
            "step_s": [time, time],
            "wall_s": time * 2 + 1,
            "seconds": {"B17": 1},
            "peak_bytes": 100 + i,
            "steps": 2,
        }
        (tmp_path / f"08-{i}.json").write_text(json.dumps(row), encoding="utf8")
    summary = bench.summarize(tmp_path, "08")
    assert summary["repeats"] == 3
    assert summary["wall_mean_s"] == 5
    assert summary["step_p50_p95_p99_ms"] == [2000, 3000, 3000]
    assert summary["hours_excluding_setup_eval"] is None
    assert "regression" not in summary


def test_regression_summary_keeps_repeats_separate_and_checks_counts(bench, tmp_path):
    for i in range(3):
        row = {
            "repeat": i,
            "steps": 1,
            "step_s": [1],
            "wall_s": 1,
            "seconds": {},
            "peak_bytes": 100,
            "totals": {"balanced_steps": 1},
            "calls": {"B12": 2, "B13": 3},
            "decision_coverage": [
                {
                    "at": "2025-07-02T00:00:00+09:00",
                    "registered": 4,
                    "active": i,
                    "inactive": {"missing_usage": 4 - i},
                }
            ],
        }
        (tmp_path / f"07-{i}.json").write_text(json.dumps(row), encoding="utf8")
    results = bench.summarize(tmp_path, "07")["regression"]
    assert [r["active_pct"] for r in results] == [25, 50]
    assert results[0]["checkpoints"]["00:00"]["active"] == 1
    assert results[0]["inactive"] == {"missing_usage": 3}
    assert results[0]["routing_calls"] == 5
    row["decision_coverage"][0]["registered"] += 1
    with pytest.raises(ValueError, match="제외 건수"):
        bench.regression_summary(row)
    row["totals"]["balanced_steps"] = 0
    with pytest.raises(ValueError, match="회차 누락"):
        bench.regression_summary(row)


@pytest.mark.parametrize(
    "mode,active,recent",
    [(m, True, True) for m in ("01", "02", "06", "07", "08")]
    + [("08", False, False), ("08", True, False)],
)
def test_steps_on_small_network(bench, tmp_path, mode, active, recent):
    if mode in ("07", "08"):
        pytest.importorskip("gymnasium")
    if mode == "08":
        pytest.importorskip("torch")
    at = datetime(2025, 7, 2, tzinfo=timezone(timedelta(hours=9)))
    usage = Usage(0, 0) if recent else Usage()
    steps = 2 if active else 1
    stations = tuple(
        StationState(str(i), None, 10, count, active, usage_history=(usage,) * 6)
        for i, count in enumerate([0, 6, 12], 1)
    )
    locations = {str(i): (37.5, 127 + i / 1000) for i in range(1, 4)}
    city = mock_network(NetworkSnapshot(at, stations), locations, 1)
    data = CityDay("2025-06", city, locations, (), (), frozenset(), {}, {}, 0, ())
    args = Namespace(
        day=at.date(), steps=steps, seed=42, out=tmp_path, device="cpu", lead_minutes=0
    )
    predictor = FixedDemandPredictor(
        StationForecast(Demand(1, 1), Demand(1, 1), Demand(2, 2))
    )
    meter = bench.Meter()
    times = bench.run(args, data, mode, None if mode == "01" else predictor, meter)
    assert len(times) == steps
    assert meter.calls["B15"] == steps
    assert meter.calls["B17"] == int(mode == "08")
    assert meter.totals["balanced_steps"] == steps
    if mode in ("07", "08"):
        assert [item["at"] for item in meter.coverage] == [
            (at + timedelta(minutes=10 * i)).isoformat() for i in range(steps)
        ]
        assert [item["active"] for item in meter.coverage] == [
            3 if active else 0
        ] * steps
        assert [item["complete_recent"] for item in meter.coverage] == [
            3 if active and recent else 0
        ] * steps
        assert all(len(item["valid_recent"]) == 6 for item in meter.coverage)
        if mode == "08":
            assert meter.totals["trained_actions"] == (6 if active else 0)
            assert meter.totals["forced_actions"] == 0
            assert meter.totals["actor_steps"] == (2 if active else 0)
            assert meter.totals["terminated"] == meter.totals["truncated"] == 0
            if active:
                assert meter.totals["final_kl"] >= 0
                assert 0 <= meter.totals["mean_entropy"] <= 1.000001
            else:
                assert meter.times["actor"] == 0
                assert meter.totals["checkpoint_bytes"] > 0
    assert [station.inventory for station in city.stations] == [0, 6, 12]
    assert not list(tmp_path.iterdir())


def test_dispatch_pair_matches_requests_and_respects_cadence(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import benchmark_dispatch_pair as pair

    at = datetime(2025, 1, 13, tzinfo=timezone(timedelta(hours=9)))
    stations = tuple(
        StationState(str(i), None, 10, 5, True, usage_history=(Usage(0, 0),) * 6)
        for i in range(7)
    )
    start = at + timedelta(hours=8)
    data = CityDay(
        "2024-06",
        NetworkSnapshot(at, stations),
        {s.station_no: (37.5, 127 + i / 100) for i, s in enumerate(stations)},
        (Trip("first", start, start + timedelta(minutes=12), "0", "1"),),
        (),
        frozenset(),
        {},
        {},
        0,
        (),
    )
    predictor = FixedDemandPredictor(StationForecast(*[Demand(0, 0)] * 3))
    row = pair.compare(data, predictor)
    assert row["counts"]["rental"] == 1
    assert row["counts"]["return"] == 1
    for key in ("R4", "R5"):
        assert row["results"][key]["rounds"]["scheduled"] == 8
    assert [s.inventory for s in data.initial.stations] == [5] * 7
    row.update(day="2025-01-13", identity={"seed": 42})
    other = dict(
        row,
        day="2025-01-14",
        counts=dict(
            row["counts"],
            rental=9,
            rental_candidate=1,
            rental_baseline=2,
            return_baseline=1,
            baseline_abandoned=1,
        ),
    )
    total = pair.summarize([row, other])
    assert total["R4"]["failure_rate"] == 0.1
    assert total["R5"]["failure_rate"] == 0.2
    assert total["R5"]["return_failure_rate"] == 0.5
    assert total["R5"]["abandoned"] == 1
    assert total["R4"]["abandoned"] == 0
    with pytest.raises(ValueError, match="중복"):
        pair.summarize([row, row])
    with pytest.raises(ValueError, match="측정 조건"):
        pair.summarize([row, dict(other, identity={"seed": 43})])


def test_dispatch_pair_rejects_non_validation_day(tmp_path, monkeypatch):
    import sys

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import benchmark_dispatch_pair as pair

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_dispatch_pair",
            "--drive-root",
            str(tmp_path),
            "--output",
            str(tmp_path / "pairs"),
            "--day",
            "2025-01-07",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        pair.main()
    assert exc.value.code == 2
    assert not (tmp_path / "pairs").exists()


def test_dispatch_pair_resume_requires_same_script(tmp_path, monkeypatch):
    import sys
    from hashlib import sha256

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import benchmark_dispatch_pair as pair

    day = "2025-01-13"
    script = tmp_path / "pair.py"
    script.write_bytes(b"seed = 42")
    monkeypatch.setattr(pair, "__file__", str(script))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script),
            "--drive-root",
            str(tmp_path),
            "--output",
            str(tmp_path),
            "--day",
            day,
            "--resume",
        ],
    )
    split = pair.load_registered_split(pair.SEOUL)
    monkeypatch.setattr(pair, "verify_registered_split", lambda *_: split)
    monkeypatch.setattr(pair, "check_unused", lambda *_: None)
    monkeypatch.setattr(pair, "summarize", lambda rows: len(rows))
    identity = {
        "code": pair.code_hash(),
        "script_sha256": sha256(script.read_bytes()).hexdigest(),
        "ortools": pair.ortools.__version__,
        "split": split.identity(),
        "predictor": pair.get_region(pair.SEOUL).inputs().average_version,
        "preset": "R06",
        "seed": 42,
    }
    saved = tmp_path / f"{day}.json"
    saved.write_text(json.dumps({"day": day, "identity": identity}), encoding="utf-8")
    pair.main()
    script.write_bytes(b"seed = 43")
    with pytest.raises(ValueError, match="기존 측정 조건"):
        pair.main()
