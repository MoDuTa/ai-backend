"""공유 날짜표부터 실제 CPU PPO 저장·재개까지, 합성 대여소만 사용한다."""

from dataclasses import replace
from datetime import date, datetime, time, timedelta
from threading import Event

import pytest

from ai_backend.rebalancing.experiment_settings import Experiment
from ai_backend.ui.rl_runs import RunRequest, read_latest
from ai_backend.ui.rl_training import train_region


def fixture_inputs(monkeypatch, drive, region):
    from ai_backend.rebalancing import independent_run, regions
    from ai_backend.rebalancing.adapters.base import CityDay
    from ai_backend.rebalancing.contracts import Demand, NetworkSnapshot, StationState
    from ai_backend.rebalancing.date_split import load_registered_split
    from ai_backend.rebalancing.date_split_sharing import publish_date_split
    from ai_backend.rebalancing.engine import Opening, Trip
    from ai_backend.rebalancing.engine.budget import KST, allocate_month, save_plan
    from ai_backend.rebalancing.predictors import HistoricalAveragePredictor

    year = 2025 if region == "seoul" else 2026
    day = date(year, 1, 2)
    publish_date_split(drive, load_registered_split(region))
    locations = {
        str(i): (37.5, 127.0 + i * 0.001) for i in range(11 if region == "seoul" else 2)
    }

    def city(root, d, cache):
        at = datetime.combine(d, time(), KST)
        initial = NetworkSnapshot(
            at, tuple(StationState(k, None, 10, 5, True) for k in locations)
        )
        return CityDay(
            d.strftime("%Y-%m"),
            initial,
            locations,
            (
                Trip(
                    "success",
                    at + timedelta(minutes=15),
                    at + timedelta(minutes=23),
                    "0",
                    "1",
                ),
            ),
            (),
            frozenset(),
            {},
            {},
            0,
            (),
            opening=Opening(assumed_receipt=True),
            region=region,
        )

    def forecast(root, d):
        return HistoricalAveragePredictor(
            d,
            (
                (key, w, i, Demand(0, 0))
                for key in locations
                for w in (d.isoweekday(), d.isoweekday() % 7 + 1)
                for i in range(144)
            ),
        )

    area = regions.get_region(region)
    inputs = regions.RegionalInputs(city, forecast, "synthetic-average")
    monkeypatch.setitem(regions._REGIONS, region, replace(area, inputs=lambda: inputs))
    monkeypatch.setattr(
        independent_run, "_holidays", lambda root, y: ({date(y, 1, 1)}, True)
    )
    for month in (1, 2):
        at = datetime(year, month, 1, tzinfo=KST)
        save_plan(
            drive / "config" / "rebalancing" / "budgets",
            allocate_month(
                at.strftime("%Y-%m"),
                {region: len(locations)},
                source="fixture",
                as_of=at,
            ),
        )
    return RunRequest(
        "independent",
        "E0-A",
        day,
        day,
        42,
        8,
        region=region,
        experiment=Experiment(lead_minutes=2),
        device="cpu",
    )


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_e0a_training_from_calendar(tmp_path, monkeypatch, region):
    pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    from ai_backend.rebalancing.policy_checkpoints import load_recorded_policy
    from ai_backend.rebalancing.regions import get_region
    from ai_backend.rebalancing.version import check_checkpoint

    monkeypatch.chdir(tmp_path)
    req = fixture_inputs(monkeypatch, tmp_path, region)
    for invalid in [
        {"model_id": "model-" + "a" * 64},
        {"intercept": -0.5},
        {"experiment": Experiment()},
    ]:
        with pytest.raises(ValueError, match="E0-A"):
            replace(req, **invalid)
    history = []
    train_region(tmp_path, req, lambda **row: history.append(row), Event())
    run = get_region(region).run_path(req.run_id)
    saved = read_latest(run, region=region)
    assert saved.steps == 8 and saved.policy == "E0-A"
    assert "월 예산표" in saved.budget_label
    assert saved.spec["independent"]["simulated_fleet"]
    model, manifest = load_recorded_policy(req.run_id, region=region)
    assert model.width == 26
    with pytest.raises(ValueError, match="지역"):
        check_checkpoint(manifest, "daejeon" if region == "seoul" else "seoul")
    manifest["spec"]["policy"]["version"] = 3
    with pytest.raises(ValueError, match="판본"):
        check_checkpoint(manifest, region)
    train_region(tmp_path, saved.request(12, device="cpu"), lambda **row: None, Event())
    assert read_latest(run, region=region).steps == 12
    assert any("검산" in row.get("stage", "") for row in history)


@pytest.mark.parametrize("region", ["daejeon", "seoul"])
def test_extended_independent_training(tmp_path, monkeypatch, region):
    """실자료 접근 없이 장시간 연결을 따로 실행한다."""
    import os

    if os.environ.get("MODUTA_EXTENDED_RL_TEST") != "1":
        pytest.skip("MODUTA_EXTENDED_RL_TEST=1로 5,184단계 연결 검증")
    from time import perf_counter

    import torch

    from ai_backend.rebalancing.policy_checkpoints import load_recorded_policy
    from ai_backend.rebalancing.regions import get_region

    monkeypatch.chdir(tmp_path)
    req = fixture_inputs(monkeypatch, tmp_path, region)

    def execute(name, steps, resume=False):
        folder = get_region(region).run_path(name)
        request = (
            read_latest(folder, region=region).request(steps, device="cpu")
            if resume
            else replace(req, run_id=name, steps=steps)
        )
        begin = perf_counter()
        rss = 0

        def report(**row):
            nonlocal rss
            rss = max(rss, row.get("rss_bytes", 0))

        train_region(tmp_path, request, report, Event())
        model, manifest = load_recorded_policy(name, region=region)
        assert manifest["steps"] == steps
        print(
            region,
            name,
            steps,
            round(perf_counter() - begin, 2),
            rss,
            manifest["updates"][-1]["policy_loss"],
            flush=True,
        )
        return model.state_dict()

    execute("partial", 144)
    initial = execute("resumed", 288)
    resumed = execute("resumed", 1440, True)
    direct = execute("direct", 1440)
    assert all(torch.equal(value, direct[key]) for key, value in resumed.items())
    final = execute("resumed", 5184, True)
    assert any(
        not torch.equal(initial[key], value)
        for key, value in final.items()
        if "weight" in key
    )
