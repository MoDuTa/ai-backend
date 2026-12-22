"""독립 벤치마크가 엔진과 기존 실험을 바꾸지 않는지 확인한다."""

import json
from argparse import Namespace
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from ai_backend.rebalancing.adapters.base import CityDay
from ai_backend.rebalancing.contracts import (
    Demand,
    NetworkSnapshot,
    StationForecast,
    StationState,
    Usage,
)
from ai_backend.rebalancing.engine import SimulationEngine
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


@pytest.mark.parametrize("mode", ["01", "02", "06", "07", "08"])
def test_two_steps_on_small_network(bench, tmp_path, mode):
    if mode in ("07", "08"):
        pytest.importorskip("gymnasium")
    if mode == "08":
        pytest.importorskip("torch")
    at = datetime(2025, 7, 2, tzinfo=timezone(timedelta(hours=9)))
    stations = tuple(
        StationState(str(i), None, 10, count, True, usage_history=(Usage(0, 0),) * 6)
        for i, count in enumerate([0, 6, 12], 1)
    )
    locations = {str(i): (37.5, 127 + i / 1000) for i in range(1, 4)}
    city = mock_network(NetworkSnapshot(at, stations), locations, 1)
    data = CityDay("2025-06", city, locations, (), (), frozenset(), {}, {}, 0, ())
    args = Namespace(day=at.date(), steps=2, seed=42, out=tmp_path, device="cpu")
    predictor = FixedDemandPredictor(
        StationForecast(Demand(1, 1), Demand(1, 1), Demand(2, 2))
    )
    meter = bench.Meter()
    times = bench.run(args, data, mode, None if mode == "01" else predictor, meter)
    assert len(times) == 2
    assert meter.calls["B15"] == 2
    assert meter.calls["B17"] == int(mode == "08")
    assert [station.inventory for station in city.stations] == [0, 6, 12]
    assert not list(tmp_path.iterdir())
