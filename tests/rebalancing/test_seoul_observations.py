from dataclasses import replace

import pytest
from test_truck_policy import state

from ai_backend.rebalancing.evaluation.seoul_observations import SeoulObservations


def test_active_and_free_observations_are_distinct():
    audit = SeoulObservations(())
    audit.collect(state(4))
    audit.collect(replace(state(6), dispatch_due=False))
    rows = {(r["policy"], r["scope"], r["column"]): r for r in audit.rows()}
    inv = rows["T", "active", "inventory"]
    assert (inv["mean"], inv["variance"], inv["constant"]) == (5, 1, False)
    assert rows["T", "choice", "inventory"]["samples"] == 1
    assert rows["T", "choice", "eta_minutes"]["valid"] == 0
    assert rows["E0-A", "choice", "inventory"]["samples"] == 2
    assert rows["E0-A", "active", "nearest_station_distance"]["mean"] is None
    with pytest.raises(ValueError, match="서울"):
        audit.collect(replace(state(), region="daejeon"))


def test_radius_caps_skip_unknown_keep_empty():
    from types import SimpleNamespace

    from ai_backend.rebalancing.evaluation.seoul_observations import Neighborhood

    snapshot = state().snapshot
    stations = tuple(
        replace(
            snapshot.stations[0], station_no=str(i), inventory=None if i == 6 else 0
        )
        for i in range(8)
    )
    neighbors = Neighborhood()
    neighbors.options = {
        "0": tuple(
            SimpleNamespace(station_no=str(i), meters=d)
            for i, d in enumerate((0, 200, 250, 260, 300, 500, 10))
        )
    }
    neighbors.collect(replace(snapshot, stations=stations))
    rows = list(neighbors.rows())
    assert [r["mean_selected"] for r in rows] == [1, 1, 3, 4, 3, 5]
    assert [r["truncated_slots"] for r in rows] == [0, 0, 1, 0, 1, 0]
    assert all(r["missing_location_slots"] == 6 for r in rows)


def test_execution_keeps_units_and_includes_settlement():
    from collections import Counter
    from types import SimpleNamespace

    from ai_backend.rebalancing.contracts import Mileage
    from ai_backend.rebalancing.engine import EventKind
    from ai_backend.rebalancing.evaluation.seoul_rewards import (
        SeoulRewardAudit,
        distribution,
    )

    audit = SeoulRewardAudit()
    audit.payments(
        [SimpleNamespace(kind=EventKind.RENTAL, approved=100, route="diverted")]
    )
    audit.payments(
        [SimpleNamespace(kind=EventKind.RETURN, approved=200, route="original")]
    )
    offer = next(m for m in Mileage if m.rental_points)
    report = {
        "seoul_reward": {"actions": distribution(Counter({offer.value: 3, 0: 2}))},
        "mileage": {"episode_approved_points": 300},
        "dispatch": {
            "fieldops_checks": {"requested_delivery": 6},
            "assigned_delivery": 5,
            "delivered": 4,
            "picked_up": 0,
        },
        "citizens": {
            "rental": Counter(offers=8, accepted=2, completed=1),
            "return": Counter(),
        },
    }
    rows = audit.execution(report)
    assert rows["rental"]["proposal_slots"] == 3
    assert rows["rental"]["offers"] == 8
    assert rows["rental"]["diverted_points"] == 100
    assert rows["return"]["approved_points"] == 200
    assert rows["return"]["diverted_points"] == 0
    assert rows["truck"]["intervention_slots"]["0"] == 2
    assert rows["truck"]["delivery"] == {
        "requested_at_checks": 6,
        "newly_assigned": 5,
        "completed": 4,
    }


def test_history_distinguishes_missing_and_zero_no_truck():
    import numpy as np

    from ai_backend.rebalancing.contracts import Demand, StationForecast
    from ai_backend.rebalancing.contracts.independent import (
        HistoricalMileageView,
        MileageView,
    )
    from ai_backend.rebalancing.observations import SlotLayout, encode_mileage

    obs = state()
    layout = SlotLayout.union([obs.snapshot])
    original = encode_mileage(MileageView.from_input(obs), layout)

    def encode(source):
        return encode_mileage(HistoricalMileageView.from_input(source), layout).joined()

    values = encode(obs)
    np.testing.assert_equal(values[:, :24], original.joined())
    np.testing.assert_allclose(values[0, 24:], np.log1p([3, 0, 0, 2]))
    missing = encode(replace(obs, forecasts={}))
    assert list(missing[0, 24:]) == [-1] * 4
    changed = replace(
        obs,
        forecasts={"a": StationForecast(Demand(3, 0), Demand(0, 2), Demand(99, 100))},
        rostered_trucks={"c": 0},
        dispatch_due=False,
    )
    np.testing.assert_equal(encode(changed), values)
    opening = replace(obs.snapshot, at=obs.snapshot.at.replace(day=1, hour=0))
    assert list(encode(replace(obs, snapshot=opening))[0, 24:]) == [-1] * 4
    with pytest.raises(ValueError, match="서울"):
        encode(replace(obs, region="daejeon"))


def test_history_checkpoint_and_resume(tmp_path, monkeypatch):
    from threading import Event

    pytest.importorskip("gymnasium")
    pytest.importorskip("torch")
    from test_independent_training import fixture_inputs, read_latest, train_region

    from ai_backend.rebalancing.contracts.independent import HistoricalMileageView
    from ai_backend.rebalancing.joint_policy import IndependentPolicy
    from ai_backend.rebalancing.policy_checkpoints import load_recorded_policy
    from ai_backend.rebalancing.regions import get_region
    from ai_backend.rebalancing.version import check_checkpoint

    monkeypatch.chdir(tmp_path)
    req = replace(fixture_inputs(monkeypatch, tmp_path, "seoul"), mileage_history=True)
    with pytest.raises(ValueError, match="서울"):
        replace(req, region="daejeon")
    train_region(tmp_path, req, lambda **kw: None, Event())
    root = get_region("seoul").run_path(req.run_id)
    saved = read_latest(root, region="seoul")
    resumed = saved.request(12, device="cpu")
    assert resumed.mileage_history and resumed.budget is None
    train_region(tmp_path, resumed, lambda **kw: None, Event())
    model, manifest = load_recorded_policy(req.run_id, region="seoul")
    assert (
        model.width == 28
        and model.critic[0].in_features == 29
        and manifest["steps"] == 12
    )
    assert manifest["spec"]["policy"]["version"] == 8
    source = state()
    row = replace(
        source.snapshot.stations[0],
        station_no="0",
        center_id=model.layout.center_ids[0],
    )
    obs = replace(
        source,
        snapshot=replace(
            source.snapshot,
            stations=(row,),
            centers=(replace(source.snapshot.centers[0], center_id=row.center_id),),
        ),
        rostered_trucks=None,
        forecasts={"0": source.forecasts["a"]},
        ranges={},
        projections={},
        range_status={},
        range_plans={},
    )
    assert IndependentPolicy.from_model(model).evaluate(obs).offers == model.offers(
        HistoricalMileageView.from_input(obs)
    )
    assert "0" in model.offers(HistoricalMileageView.from_input(obs))
    manifest["spec"]["policy"]["version"] = 7
    with pytest.raises(ValueError, match="판본"):
        check_checkpoint(manifest, "seoul")


def test_training_day_cli_runs_both_policies(tmp_path, monkeypatch):
    import csv
    import sys

    from test_independent_training import fixture_inputs

    from ai_backend.rebalancing.evaluation import day_conditions
    from ai_backend.rebalancing.evaluation import seoul_mileage as cli

    monkeypatch.chdir(tmp_path)
    day = fixture_inputs(monkeypatch, tmp_path, "seoul").first
    monkeypatch.setattr(cli, "with_opening", lambda data, *_: data)
    monkeypatch.setattr(cli, "seoul_fleet_path", lambda *_: None)
    monkeypatch.setattr(
        cli.FleetPlan, "from_manifest", lambda data, _: cli.FleetPlan.synthetic(data)
    )
    monkeypatch.setattr(day_conditions, "_holidays", lambda *_: (set(), True))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "diag",
            str(tmp_path),
            "--days",
            day.isoformat(),
            "--cases",
            "C",
            "--cadence",
            "R4",
            "--observations",
            "--out",
            "reports",
        ],
    )
    cli.main()

    def rows(name):
        with (tmp_path / "reports" / name).open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    obs = rows("observations.csv")
    assert len(obs) == 2 * 2 * (24 + 28 + 57)
    assert all(int(r["slots"]) == 11 * 144 for r in obs)
    assert len(rows("neighbors.csv")) == 2 * 3 * 2
    effects = rows("effects.csv")
    assert [r["case"] for r in effects] == ["B", "C"]
    for r in effects:
        assert int(r["rental_approved_points"]) + int(
            r["return_approved_points"]
        ) == int(r["approved"])
        assert r["balance_error"] == "0" and r["cadence"] == "R4"


def test_history_replay_version(tmp_path, monkeypatch):
    from threading import Event

    pytest.importorskip("gymnasium")
    pytest.importorskip("torch")
    from test_independent_training import fixture_inputs, read_latest, train_region

    from ai_backend.rebalancing.evaluation import independent_comparison as compare
    from ai_backend.rebalancing.evaluation.recording import read_report
    from ai_backend.rebalancing.regions import get_region

    monkeypatch.chdir(tmp_path)
    req = replace(fixture_inputs(monkeypatch, tmp_path, "seoul"), mileage_history=True)
    train_region(tmp_path, req, lambda **kw: None, Event())
    saved = read_latest(get_region("seoul").run_path(req.run_id), region="seoul")
    dates = compare.validation_days("seoul")[:1]
    monkeypatch.setattr(compare, "validation_days", lambda _: dates)
    batch = compare.compare_independent(
        tmp_path, "seoul", req.run_id, req.steps, saved.checksum, purpose="development"
    )
    rows = compare.read_batch("seoul", batch)["rows"]
    row = next(r for r in rows if r["policy"] == "E0-A")
    meta, report = read_report(row["replay_id"], "seoul")
    assert meta["execution"]["observation_schema_version"] == "seoul-mileage-28-v1"
    assert report["balance_error"] == 0
    assert "execution" in report["seoul_reward"]
