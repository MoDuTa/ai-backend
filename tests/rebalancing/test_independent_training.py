"""공유 날짜표부터 실제 CPU PPO 저장·재개까지, 합성 대여소만 사용한다."""

import json
from dataclasses import replace
from datetime import date, datetime, time, timedelta
from hashlib import sha256
from threading import Event

import pytest

from ai_backend.rebalancing.experiment_settings import Experiment
from ai_backend.ui.rl_runs import RunRequest, read_latest
from ai_backend.ui.rl_training import train_region


def fixture_inputs(monkeypatch, drive, region, *, station_key=str):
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
        station_key(i): (37.5, 127.0 + i * 0.001)
        for i in range(11 if region == "seoul" else 2)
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
                    f"{d}-success",
                    at + timedelta(minutes=15),
                    at + timedelta(minutes=23),
                    station_key(0),
                    station_key(1),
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
    for month in (1, 2, 8, 9):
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


def test_seoul_dispatch_benchmark_saves_real_ppo_update(tmp_path, monkeypatch):
    from pathlib import Path

    pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import benchmark_dispatch_pair as pair

    monkeypatch.chdir(tmp_path)
    fixture_inputs(monkeypatch, tmp_path, "seoul")
    result = pair.run_training(tmp_path, "R4")
    assert result["steps"] == 144
    assert result["updates"] >= 1
    assert result["training_steps_per_second"] > 0
    assert 0 < result["training_seconds"] <= result["elapsed_seconds"]


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
@pytest.mark.parametrize("training", [True, False], ids=["e0a", "limited-budget"])
def test_independent_training_and_baselines_share_dispatch(
    tmp_path, monkeypatch, region, training
):
    from ai_backend.rebalancing.day_cache import DayCache
    from ai_backend.rebalancing.fieldops.routing_settings import DispatchSettings
    from ai_backend.rebalancing.independent_run import IndependentDays
    from ai_backend.rebalancing.regions import get_region

    monkeypatch.chdir(tmp_path)
    req = fixture_inputs(monkeypatch, tmp_path, region)
    area = get_region(region)
    inputs = area.inputs()
    day = req.days[0]
    config = DispatchSettings("R10", "R5")
    with DayCache(req.days) as store:
        prepared = IndependentDays(
            tmp_path,
            area,
            req.days,
            req.purpose,
            store,
            req.experiment,
            training=training,
            dispatch=config,
        )
        assert bool(prepared.plans) is not training
        prepared.add(
            day,
            inputs.load_day(tmp_path, day, area.directory("cache")),
            inputs.load_average(tmp_path, day),
        )
        routes = prepared.engine(day, req.seed).input_signature()["routes"]
        assert routes["cadence"] == "R5"
        assert routes["routing"]["full_ms"] == 300
        assert routes["routing"]["candidate_limit"] == 144
        for baseline in ("B", "C"):
            engine, fleet, _ = prepared.build(day, req.seed, baseline)
            signature = engine.input_signature()
            assert signature["routes"] == routes
            if region == "seoul":
                assert signature["seoul_inventory"] == "I02-v1"
                assert not signature["shorten_ranges"]
            else:
                assert (
                    "seoul_inventory" not in signature and signature["shorten_ranges"]
                )
            for _ in range(144):
                engine.step()
            assert fleet.dispatch_rounds["scheduled"] == (
                8 if region == "seoul" else 12
            )


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
@pytest.mark.parametrize("preset", ["R10", "T08"])
def test_e0a_training_from_calendar(tmp_path, monkeypatch, region, preset):
    pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    from ai_backend.rebalancing.fieldops.routing_settings import DispatchSettings
    from ai_backend.rebalancing.policy_checkpoints import load_recorded_policy
    from ai_backend.rebalancing.regions import get_region
    from ai_backend.rebalancing.version import check_checkpoint

    monkeypatch.chdir(tmp_path)
    req = replace(
        fixture_inputs(monkeypatch, tmp_path, region),
        dispatch=DispatchSettings(preset, "R5"),
    )
    for invalid in [
        {"model_id": "model-" + "a" * 64},
        {"intercept": -0.5},
        {"experiment": Experiment()},
    ]:
        with pytest.raises(ValueError, match="E0-A"):
            replace(req, **invalid)
    monkeypatch.setattr(
        "ai_backend.rebalancing.independent_run.load_plan",
        lambda *_: pytest.fail("학습·재개 중 월 예산표 접근"),
    )
    history = []
    train_region(tmp_path, req, lambda **row: history.append(row), Event())
    run = get_region(region).run_path(req.run_id)
    saved = read_latest(run, region=region)
    assert saved.steps == 8 and saved.policy == "E0-A"
    assert req.budget is saved.budget is saved.request(12).budget is None
    assert "지자체 예산 제한 없음" in saved.budget_label
    assert saved.spec["independent"]["budget_mode"] == "uncapped-training"
    for day in saved.spec["inputs"]["days"].values():
        limits = day["limits"]
        assert limits["city_monthly"] is None
        assert (limits["per_trip"], limits["daily"], limits["monthly"]) == (
            300,
            600,
            6000,
        )
    assert saved.request(12).dispatch == req.dispatch
    from ai_backend.ui.independent_workspace import _dispatch_label

    assert f"{preset} · R5" in _dispatch_label(saved)
    days = saved.spec["inputs"]["days"]
    other = {"routes": {**next(iter(days.values()))["routes"], "cadence": "R2"}}
    with pytest.raises(ValueError, match="날짜별 배차"):
        DispatchSettings.from_training_days({**days, "other": other})
    with pytest.raises(ValueError, match="배차 조건"):
        DispatchSettings.from_training_days({"day": {}})
    assert saved.spec["dispatch"]["routing_preset"] == preset
    if preset == "T08":
        for day in days.values():
            actual = day["routes"]["routing"]
            assert actual["split_mode"] == "fixed" and actual["split"] == 5
            assert (actual["candidate_limit"], actual["partial_candidate_limit"]) == (
                432,
                108,
            )
            assert actual["full_ms"] == actual["partial_ms"] == 100
            assert actual["solution_limit"] == 5
    assert saved.spec["dispatch"]["cadence"] == "R5"
    assert saved.spec["inputs"]["days"][str(req.first)]["routes"]["cadence"] == "R5"
    assert saved.spec["independent"]["simulated_fleet"]
    model, manifest = load_recorded_policy(req.run_id, region=region)
    assert model.width == model.encoder[0].in_features == 24
    assert model.critic[0].in_features == 25
    assert model.actor[-1].out_features == 5
    policy = manifest["spec"]["policy"]
    policy["columns"].reverse()
    with pytest.raises(ValueError, match="판본"):
        check_checkpoint(manifest, region)
    policy["columns"].reverse()
    with pytest.raises(ValueError, match="지역"):
        check_checkpoint(manifest, "daejeon" if region == "seoul" else "seoul")
    policy["version"] = 5
    policy["columns"].extend(["monthly_budget_ratio", "remaining_month_ratio"])
    with pytest.raises(ValueError, match="판본"):
        check_checkpoint(manifest, region)
    train_region(tmp_path, saved.request(12, device="cpu"), lambda **row: None, Event())
    resumed = read_latest(run, region=region)
    assert resumed.steps == 12
    assert resumed.spec["dispatch"] == saved.spec["dispatch"]
    stages = [row["stage"] for row in history if "stage" in row]
    ready = max(i for i, stage in enumerate(stages) if "자료와 권역 준비" in stage)
    assert stages[ready + 1] == "B·C 학습일 보상 검산 0/2"
    assert stages.index("B·C 학습일 보상 검산 1/2") > ready + 1
    for policy in ("B", "C"):
        rows = [
            r
            for r in history
            if r.get("stage", "").startswith(f"정책 {policy} 검산") and "at" in r
        ]
        assert [r["diagnostic_fraction"] for r in rows] == [i / 144 for i in range(144)]
        assert rows[0]["at"] == f"{req.first} 00:00"
        assert rows[-1]["at"] == f"{req.first} 23:50"
        assert all("collected" not in r for r in rows)
    assert any("탐색 완료" in stage for stage in stages)


@pytest.mark.parametrize("region", ["daejeon", "seoul"])
def test_truck_training_from_calendar(tmp_path, monkeypatch, region):
    pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    from ai_backend.rebalancing.experiment_settings import TRUCK_EXPERIMENT
    from ai_backend.rebalancing.fieldops.routing_settings import DispatchSettings
    from ai_backend.rebalancing.policy_checkpoints import load_recorded_policy
    from ai_backend.rebalancing.regions import get_region
    from ai_backend.rebalancing.truck_partner import MileageReference

    monkeypatch.chdir(tmp_path)
    req = replace(
        fixture_inputs(monkeypatch, tmp_path, region),
        dispatch=DispatchSettings("R10", "R1"),
    )
    path = get_region(region).run_path

    def train(request):
        train_region(tmp_path, request, lambda **row: None, Event())
        return read_latest(path(request.run_id), region=region)

    e = train(req)
    ref = MileageReference(e.run_id, e.steps, e.checksum)
    partner = ref if region == "daejeon" else None
    truck = replace(
        req,
        policy="T",
        run_id="truck",
        experiment=TRUCK_EXPERIMENT,
        mileage_partner=partner,
    )
    if partner:
        with pytest.raises(ValueError, match="고정 E0-A"):
            train(replace(truck, mileage_partner=replace(partner, checksum="0" * 64)))
    saved = train(truck)
    assert saved.policy == "T" and "월 예산표" in saved.budget_label
    assert saved.spec["mileage_partner"] == (
        partner.metadata() if partner else {"policy": "C"}
    )
    resume = saved.request(146, device="cpu")
    assert saved.spec["dispatch"] == e.spec["dispatch"]
    assert resume.dispatch == truck.dispatch
    assert resume.mileage_partner == partner
    if partner:
        train(e.request(12, device="cpu"))
        with pytest.raises(ValueError, match="학습 조건"):
            train(replace(resume, mileage_partner=None))
    final = train(resume)
    assert final.steps == 146
    assert sum(u["terminated"] for u in final.updates) == 1
    model, record = load_recorded_policy("truck", region=region)
    assert model.width == 57 and len(record["updates"][-1]["actions"]) == 3
    check_truck_pair(tmp_path, region, req, ref, final, e.spec["dispatch"])
    check_matrix(tmp_path, monkeypatch, region, ref, final)
    check_legacy_truck(record, region)


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
@pytest.mark.parametrize("policy", ["E0-A", "T"])
@pytest.mark.parametrize(
    "source",
    ["before-selection", "develop-1f921747", "ppo-2bbbdaaf", "develop-e5c6abd3"],
)
def test_resume_after_ppo_and_truck_selection_integration(
    tmp_path, monkeypatch, region, policy, source
):
    torch = pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    from ai_backend.rebalancing import policy_checkpoints, regions, version
    from ai_backend.rebalancing.experiment_settings import TRUCK_EXPERIMENT
    from ai_backend.rebalancing.fieldops.routing_settings import DispatchSettings
    from ai_backend.rebalancing.resume_compatibility import _PPO_OPTIMIZATION_HASHES

    monkeypatch.chdir(tmp_path)
    request = replace(
        fixture_inputs(monkeypatch, tmp_path, region),
        policy=policy,
        run_id="before-ppo",
        dispatch=DispatchSettings("R10", "R1"),
        experiment=TRUCK_EXPERIMENT if policy == "T" else Experiment(lead_minutes=2),
    )

    def train(run):
        train_region(tmp_path, run, lambda **_: None, Event())
        return read_latest(
            regions.get_region(region).run_path(run.run_id), region=region
        )

    train(request)
    folder = regions.get_region(region).run_path(request.run_id) / "step-000000008"
    manifest = folder / "manifest.json"
    previous = json.loads(manifest.read_bytes())
    # 이전 저장본의 지문만 재현한다. 재개 시에는 실제 소스에서 두 해시를 계산한다.
    if source == "develop-1f921747":
        previous["spec"].update(
            code_sha256="76d969d549980a96c855191100017756e4bc3e413269256669441ecc38f43f9e",
            training_sha256="14493402884d272b011d3e96bb9df1f6795c9652c77125b17a8cc0827b68908e",
        )
    elif source == "ppo-2bbbdaaf":
        previous["spec"].update(
            code_sha256="fad16b4aee428cfde218770255f19ddfdcb280c4e5fddd6547acfcadccbb6701",
            training_sha256="dddda91b967e4fd38ba6105b35a29c6e7cf8deddcc4fd00f92c268a6bc6e46b9",
        )
    elif source == "develop-e5c6abd3":
        previous["spec"].update(
            code_sha256="37b9cbfec90c8cdaf972453c62f05c926378ad73ec29e3fe2dbad9810f2e7b83",
            training_sha256="ead81cf23e4d2a6a67132010e70a2340eee64e7b10495b362455f52b3c97fd79",
        )
    else:
        previous["spec"]["training_sha256"] = _PPO_OPTIMIZATION_HASHES[0]
    original = json.dumps(previous).encode()
    manifest.write_bytes(original)
    (folder / "COMPLETE").write_text(sha256(original).hexdigest(), encoding="ascii")
    resume = read_latest(folder.parent, region=region).request(12, device="cpu")

    with pytest.raises(ValueError, match="학습 조건"):
        train(replace(resume, dispatch=DispatchSettings("R10", "R2")))
    area = regions.get_region(region)
    altered_inputs = replace(area.inputs(), average_version="changed-average")
    with monkeypatch.context() as changed:
        changed.setitem(
            regions._REGIONS, region, replace(area, inputs=lambda: altered_inputs)
        )
        with pytest.raises(ValueError, match="training_sha256"):
            train(resume)
    assert read_latest(folder.parent, region=region).steps == 8
    restore = policy_checkpoints.CheckpointRun.restore
    saved = torch.load(folder / "resume.pt", weights_only=True)

    def check_restore(self, spec, env, model, optimizer, rng, steps):
        result = restore(self, spec, env, model, optimizer, rng, steps)
        assert env.episode_schedule == previous["date_schedule"]
        assert torch.equal(rng.get_state(), saved["rng"])
        return result

    monkeypatch.setattr(policy_checkpoints.CheckpointRun, "restore", check_restore)
    resumed = train(resume)
    assert resumed.steps == 12
    assert resumed.updates[:-1] == previous["updates"]
    assert resumed.spec["training_sha256"] == version.code_hash(training_only=True)
    assert resumed.spec["code_sha256"] == version.code_hash()
    assert manifest.read_bytes() == original


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
@pytest.mark.parametrize("policy", ["E0-A", "T"])
def test_validation_excludes_damaged_policy_weights(
    tmp_path, monkeypatch, region, policy
):
    pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    from ai_backend.rebalancing.evaluation import independent_comparison as comparison
    from ai_backend.rebalancing.experiment_settings import TRUCK_EXPERIMENT
    from ai_backend.rebalancing.fieldops.routing_settings import DispatchSettings
    from ai_backend.rebalancing.regions import get_region
    from ai_backend.rebalancing.resource_scenario import ResourceScenario
    from ai_backend.ui import rl_runs, rl_trends

    monkeypatch.chdir(tmp_path)
    request = fixture_inputs(monkeypatch, tmp_path, region)
    request = replace(
        request,
        policy=policy,
        experiment=TRUCK_EXPERIMENT if policy == "T" else request.experiment,
        dispatch=DispatchSettings("R10", "R1"),
    )
    folder = get_region(region).run_path(request.run_id)
    train_region(tmp_path, request, lambda **_: None, Event())
    checkpoint = read_latest(folder, region=region)
    if policy == "E0-A":
        train_region(
            tmp_path, checkpoint.request(12, device="cpu"), lambda **_: None, Event()
        )
    latest = read_latest(folder, region=region)

    def batch(saved):
        return {
            "region": region,
            "purpose": saved.spec["purpose"],
            "phase": "validation",
            "schema": comparison.MATRIX_SCHEMA,
            "split": saved.spec["date_split"],
            "model_id": saved.run_id,
            "model_steps": saved.steps,
            "policy_sha256": saved.checksum,
            "truck_model": {
                "run_id": saved.run_id,
                "steps": saved.steps,
                "checksum": saved.checksum,
            },
            "seed": 42,
            "created": "2026-12-01",
            "matrix": {},
            "reports": {
                ResourceScenario(region).label: {
                    "metrics": {
                        policy: {
                            "rental_rate": 0.1,
                            "return_rate": None,
                            "approved_points": 0,
                            "distance_m": 1000,
                        }
                    }
                }
            },
        }

    batches = {"first": batch(checkpoint), "second": batch(checkpoint)}
    remaining = []
    if policy == "E0-A":
        assert latest.steps > checkpoint.steps
        batches["latest"] = batch(latest)
        remaining = ["latest"]
    monkeypatch.setattr(comparison, "list_batches", lambda _: list(batches))
    monkeypatch.setattr(
        comparison, "read_batch", lambda region, key, verify=True: batches[key]
    )

    saved_step = folder / f"step-{checkpoint.steps:09d}"
    weights = saved_step / "policy.pt"
    latest_weights = folder / f"step-{latest.steps:09d}" / "policy.pt"
    original = weights.read_bytes()
    metadata = [saved_step / "manifest.json", saved_step / "COMPLETE"]
    before = [path.read_bytes() for path in metadata]
    hashed = []
    checksum = rl_runs.checksum

    def track_checksum(path):
        hashed.append(path)
        return checksum(path)

    monkeypatch.setattr(rl_runs, "checksum", track_checksum)
    assert read_latest(folder, region=region).steps == latest.steps
    assert not hashed
    expected_reads = list(dict.fromkeys((weights, latest_weights)))

    def check_records(expected, failures):
        hashed.clear()
        records, skipped = rl_trends.validation_points(latest)
        assert ([row["id"] for row in records], skipped) == (expected, failures)
        assert hashed == expected_reads

    check_records(["first", "second", *remaining], 0)
    weights.write_bytes(bytes([original[0] ^ 1]) + original[1:])
    assert [path.read_bytes() for path in metadata] == before
    check_records(remaining, 2)
    weights.write_bytes(original)
    check_records(["first", "second", *remaining], 0)


def check_matrix(tmp_path, monkeypatch, region, ref, truck):
    import os

    from ai_backend.rebalancing.evaluation import independent_comparison as compare
    from ai_backend.rebalancing.evaluation.recording import read_manifest
    from ai_backend.rebalancing.resource_scenario import ResourceScenario

    days = compare.validation_days(region)
    count = 14 if os.environ.get("MODUTA_MATRIX_14_DAYS") == "1" else 2
    monkeypatch.setattr(compare, "validation_days", lambda area: days[:count])
    target = ResourceScenario(region, 80 if region == "seoul" else 100, 0.5)
    key = compare.compare_independent(
        tmp_path,
        region,
        ref.run_id,
        ref.steps,
        ref.checksum,
        purpose="development",
        resources=target,
        sweep="selected"
        if count == 14
        else "staffing"
        if region == "seoul"
        else "response",
        truck={
            "run_id": truck.run_id,
            "steps": truck.steps,
            "checksum": truck.checksum,
        },
    )
    batch = compare.read_batch(region, key)
    assert batch["dispatch"]["routing_preset"] == "R10"
    assert batch["dispatch"]["cadence"] == "R1"
    assert key in compare.list_batches(region)
    analysis = batch["analysis"]
    assert len(analysis["summary"]) == 6 * len(batch["matrix"])
    assert len(batch["citizen_summary"]) == 18 * len(batch["matrix"])
    if count < 14:
        assert all(p["screen"] == "보류" for p in analysis["pairs"])
    assert any(
        p["base"] == "C"
        and p["policy"] == "T+E0-A"
        and p["condition"]
        == (
            ResourceScenario(region, 80).label
            if count < 14 and region == "seoul"
            else target.label
        )
        and p["base_condition"] != target.label
        for p in analysis["pairs"]
    )
    assert len(batch["rows"]) == 6 * count * (
        (3 if region == "seoul" else 2) + int(count < 14)
    )
    assert len(batch["costs"]) == len(batch["matrix"]) * len(compare.PAIRS) * (
        4 if region == "seoul" else 1
    )
    for row in batch["rows"]:
        record = read_manifest(row["replay_id"], region)
        assert record["dispatch"] == batch["dispatch"]
        assert record["signature"]["routes"]["routing"] == batch["dispatch"]["routing"]
        if row["policy"] == "T0":
            assert row["approved_points"] == 0 and record["policy"]["mileage"] == {
                "policy": "B"
            }
        if row["policy"] == "T+E0-A":
            assert record["policy"]["mileage"] == ref.metadata()
            assert record["policy"]["checksum"] == truck.checksum
        assert row["active_peak"] >= 0
    check_matrix_screen(batch)
    if count < 14 and region == "seoul":
        monkeypatch.setattr(compare, "validation_days", lambda area: days[:1])
        retry_key = compare.compare_independent(
            tmp_path,
            region,
            ref.run_id,
            ref.steps,
            ref.checksum,
            purpose="development",
            sweep="retry",
            truck={
                "run_id": truck.run_id,
                "steps": truck.steps,
                "checksum": truck.checksum,
            },
        )
        retry_batch = compare.read_batch(region, retry_key)
        assert len(retry_batch["rows"]) == 24
        assert {r["retry_profile"] for r in retry_batch["citizen_summary"]} == {
            "distance_v1",
            "off",
            "half_v1",
            "nearby",
        }
        monkeypatch.setattr(compare, "validation_days", lambda area: days[:count])
    if count < 14 and region == "daejeon":
        # 실제 가중치를 다시 쓰되 기울기와 수락 배율만 바꿔 기록·재열기까지 확인한다.
        monkeypatch.setattr(compare, "validation_days", lambda area: days[:1])
        extra = compare.compare_independent(
            tmp_path,
            region,
            ref.run_id,
            ref.steps,
            ref.checksum,
            purpose="development",
            sweep="sensitivity",
            truck={
                "run_id": truck.run_id,
                "steps": truck.steps,
                "checksum": truck.checksum,
            },
        )
        alternate = compare.read_batch(region, extra)
        assert len(alternate["rows"]) == 30
        assert len(alternate["citizen_summary"]) == 90
        assert len({r["response"] for r in alternate["citizen_summary"]}) == 3
        monkeypatch.setattr(compare, "validation_days", lambda area: days[:count])
    path = compare._root(compare.get_region(region)) / key / "pairs.csv"
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="정책 차이 CSV"):
        compare.read_batch(region, key)


@pytest.mark.parametrize(
    "routing, expected",
    [
        (None, "차량 여력 기반"),
        ({}, "차량 여력 기반"),
        ({"split_mode": "adaptive"}, "차량 여력 기반"),
        ({"split_mode": "fixed"}, "고정 5대"),
    ],
)
def test_daily_dispatch_split_label(routing, expected):
    import csv
    from io import StringIO

    from ai_backend.ui.independent_workspace import (
        _dispatch_summary,
        daily_csv,
        daily_rows,
    )

    row = {"terminal": False, "overlap": {}}
    if routing is None:
        config = {"preset": "R02", "cadence": "R1"}
    else:
        config = {"routing_preset": "R02", "cadence": "R1", "routing": routing}
        row["dispatch_rounds"] = {"scheduled": 8}
    batch = {"dispatch": config, "rows": [row]}
    [display] = daily_rows(batch)
    [export] = csv.DictReader(StringIO(daily_csv(batch)))
    assert display["split_mode"] == export["작업 분할 방식"] == expected
    assert _dispatch_summary(config) == f"학습·평가 배차 R02 · R1 · {expected} 분할"
    assert ("정기 배차 회차" in export) == (routing is not None)


def test_daily_dispatch_and_budget_in_table_and_csv():
    import csv
    from io import StringIO

    from ai_backend.ui.independent_workspace import daily_csv, daily_rows

    batch = {
        "dispatch": {
            "routing_preset": "T08",
            "cadence": "R2",
            "routing": {"split_mode": "fixed"},
        },
        "daily_budget": True,
        "rows": [
            {
                "terminal": False,
                "overlap": {},
                "dispatch_rounds": {"scheduled": 8, "emergency": 3},
                "daily": {
                    "limit": 200,
                    "approved_points": 200,
                    "closing_remaining": 0,
                    "below_100_at": "08:30",
                    "denied": 4,
                },
            }
        ],
    }
    [display] = daily_rows(batch)
    [export] = csv.DictReader(StringIO(daily_csv(batch)))
    for key, label, value in (
        ("routing_preset", "배차 알고리즘", "T08"),
        ("cadence", "배차 주기", "R2"),
        ("split_mode", "작업 분할 방식", "고정 5대"),
        ("scheduled", "정기 배차 회차", 8),
        ("emergency", "긴급 후보 회차", 3),
        ("day_limit", "일일 한도(P)", 200),
        ("day_paid", "자정 전 승인(P)", 200),
        ("day_remaining", "일일 잔액(P)", 0),
        ("day_below_100_at", "일일 잔액 100P 미만 시각", "08:30"),
        ("day_denied", "일일 한도 거절(건)", 4),
    ):
        assert display[key] == value
        assert export[label] == str(value)


def check_matrix_screen(batch):
    import asyncio

    from nicegui import ui
    from nicegui.testing import user_simulation

    from ai_backend.ui.independent_workspace import _report, daily_csv

    opened = []

    async def open_saved(key):
        opened.append(key)

    async def check():
        async with user_simulation(lambda: _report(batch, open_saved)) as user:
            await user.open("/")
            await user.should_see("6개 정책 성능 분석")
            await user.should_see("시민 반응과 마일리지 효율")
            await user.should_see("학습·평가 배차 R10 · R1 · 차량 여력 기반 분할")
            await user.should_see("기본 편성의 규칙 C 대비 T+E0-A")
            user.find(kind=ui.button, content="선택한 하루 지도 재생").click()
            await asyncio.sleep(0.1)
            assert opened == [batch["rows"][0]["replay_id"]]

    asyncio.run(check())
    assert "최대 동시 가동" in daily_csv(batch)
    assert "정기 배차 회차" in daily_csv(batch)
    assert "T+E0-A" in daily_csv(batch)
    if batch["region"] == "seoul":
        assert "400% 이상(대여소·분)" in daily_csv(batch)
        assert all(
            0 <= r["above_400_minutes"] <= r["excess_minutes"] + 1e-6
            for r in batch["rows"]
        )


def check_legacy_truck(record, region):
    from ai_backend.rebalancing.version import check_checkpoint

    record["spec"]["execution"]["mask_version"] = "truck-dispatch-v1"
    if region == "seoul":
        with pytest.raises(ValueError, match="판본"):
            check_checkpoint(record, region)
        return
    check_checkpoint(record, region)  # 구판 R1은 매번 배차하므로 동일
    with pytest.raises(ValueError, match="날짜별 학습 입력"):
        check_checkpoint({**record, "spec": {**record["spec"], "inputs": {}}}, region)
    first = next(iter(record["spec"]["inputs"]["days"].values()))
    first["routes"]["cadence"] = "R4"
    with pytest.raises(ValueError, match="판본"):
        check_checkpoint(record, region)


def check_truck_pair(drive, region, req, partner, saved, dispatch_meta):
    from ai_backend.rebalancing.day_cache import DayCache
    from ai_backend.rebalancing.independent_run import IndependentDays
    from ai_backend.rebalancing.regions import get_region
    from ai_backend.rebalancing.truck_inference import TruckInference

    def load(ref, dispatch=dispatch_meta):
        return TruckInference.load(
            drive,
            expected_dispatch=dispatch,
            region=region,
            purpose=req.purpose,
            run_id=saved.run_id,
            steps=saved.steps,
            checksum=saved.checksum,
            mileage=ref,
        )

    with pytest.raises(ValueError, match="E0-A"):
        load(replace(partner, checksum="0" * 64))
    with pytest.raises(ValueError, match="학습 배차"):
        load(partner, dict(dispatch_meta, cadence="R4"))
    for change in ({"speed_kmh": 30}, {"service_seconds": 90}):
        altered = dict(dispatch_meta, routing=dispatch_meta["routing"] | change)
        with pytest.raises(ValueError, match="학습 배차"):
            load(partner, altered)
    rule = load(None)
    pair = load(partner)
    area = get_region(region)
    inputs = area.inputs()
    with DayCache(req.days) as store:
        prepared = IndependentDays(
            drive,
            area,
            req.days,
            req.purpose,
            store,
            req.experiment,
            dispatch=req.dispatch,
        )
        day = req.days[0]
        prepared.add(
            day,
            inputs.load_day(drive, day, area.directory("cache")),
            inputs.load_average(drive, day),
        )
        with pytest.raises(ValueError, match="조합"):
            prepared.build(day, req.seed, "T+E0-A", model=rule)
        engines = [
            prepared.build(day, req.seed, p.name, model=p)[0] for p in (rule, pair)
        ]
        saw_truck_output = False
        for _ in range(60 if region == "seoul" else 4):
            for engine in engines:
                before = engine.snapshot.at
                plan = engine.plan()
                if engine is engines[1]:
                    state = plan.decision.observation
                    saw_truck_output |= bool(plan.independent.interventions)
                    reverse = replace(pair.policy, truck_first=True)
                    reordered = replace(
                        state,
                        snapshot=replace(
                            state.snapshot, stations=state.snapshot.stations[::-1]
                        ),
                    )
                    assert pair.policy.evaluate(reordered) == plan.independent
                    assert reverse.evaluate(state) == plan.independent
                    assert (
                        rule.policy.evaluate(state).interventions
                        == plan.independent.interventions
                    )
                    assert (
                        reverse.evaluate(state).interventions
                        == plan.independent.interventions
                    )
                assert engine.step().plan is plan
                assert engine.snapshot.at == before + timedelta(minutes=10)
        assert saw_truck_output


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


@pytest.mark.parametrize("region", ["daejeon", "seoul"])
@pytest.mark.parametrize("daily_budget", [False, True])
def test_independent_comparison_and_replay(tmp_path, monkeypatch, region, daily_budget):
    import os

    pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    from ai_backend.rebalancing.evaluation import independent_comparison as compare
    from ai_backend.rebalancing.evaluation.recording import read_replay, root
    from ai_backend.rebalancing.fieldops.routing_settings import DispatchSettings
    from ai_backend.rebalancing.regions import get_region

    monkeypatch.chdir(tmp_path)
    req = replace(
        fixture_inputs(monkeypatch, tmp_path, region),
        dispatch=DispatchSettings("R06", "R5"),
    )
    train_region(tmp_path, req, lambda **row: None, Event())
    run = get_region(region).run_path(req.run_id)
    saved = read_latest(run, region=region)
    days = compare.validation_days(region)
    assert len(set(days)) == 14
    extended = os.environ.get("MODUTA_EXTENDED_RL_TEST") == "1"
    if not extended:
        monkeypatch.setattr(compare, "validation_days", lambda area: days[:2])
    key = compare.compare_independent(
        tmp_path,
        region,
        req.run_id,
        req.steps,
        saved.checksum,
        purpose="development",
        stress=extended,
        daily_budget=daily_budget,
    )
    assert key in compare.list_batches(region)
    batch = compare.read_batch(region, key)
    assert batch["daily_budget"] is daily_budget
    for row in batch["rows"]:
        assert ("daily" in row) == daily_budget
        if daily_budget:
            cap = row["daily"]
            assert (
                0 <= cap["approved_points"] == cap["limit"] - cap["closing_remaining"]
            )
    assert batch["dispatch"] == saved.spec["dispatch"]
    assert batch["minutes"] == 120
    for totals in batch["citizen_summary"]:
        if totals["direction"] == "all":
            metric = batch["reports"][totals["condition"]]["metrics"][totals["policy"]]
            assert totals["approved_points"] == metric["approved_points"]
    assert "R06 · R5" in compare.list_batches(region)[key]
    assert len(batch["rows"]) == (
        {"seoul": 126, "daejeon": 98}[region] if extended else 6
    )
    assert batch["sensitivity"]["complete"] == extended
    assert batch["reports"]["baseline"]["judgment"]["verdict"] == "보류"
    assert batch["costs"]
    expected_pairs = {("baseline", "B", "C"), ("baseline", "B", "E0-A")}
    expected_pairs.update((case, "C", "E0-A") for case in batch["reports"])
    assert {
        (r["condition"], r["baseline_id"], r["candidate_id"]) for r in batch["costs"]
    } == expected_pairs
    assert len(batch["costs"]) == len(expected_pairs) * (4 if region == "seoul" else 1)
    baseline = batch["reports"]["baseline"]["metrics"]
    for r in batch["costs"]:
        if r["candidate_id"] == "C":
            assert r["baseline_points"] == baseline["B"]["approved_points"] == 0
            assert r["candidate_points"] == baseline["C"]["approved_points"]
            assert r["candidate_m"] == baseline["C"]["distance_m"]
            assert r["candidate_model"] is None
            assert r["service_result"] == "무지급 대비 참고"
    check_table(batch, region, scheduled=8 if region == "seoul" else 12)
    from ai_backend.rebalancing.evaluation.replay_comparison import compare_replays

    pairs = {
        r["policy"]: r["replay_id"]
        for r in batch["rows"]
        if r["day"] == days[1].isoformat() and r["condition"] == "baseline"
    }
    assert len(compare_replays(pairs["C"], pairs["E0-A"], region)["maps"]) == 2
    for item in batch["rows"]:
        replay = item["replay_id"]
        meta, report, _, output = read_replay(replay, region)
        assert meta["dispatch"] == saved.spec["dispatch"]
        assert meta["signature"]["routes"]["cadence"] == "R5"
        assert meta["signature"]["routes"]["routing"]["candidate_limit"] == 144
        assert "R06 · R5 · 120분 배차 + 10분마다 긴급 점검" in output["caption"]
        assert report["dispatch_rounds"] == item["dispatch_rounds"]
        assert item["dispatch_rounds"]["scheduled"] == (8 if region == "seoul" else 12)
        rounds = item["dispatch_rounds"]
        assert f"정기 배차 {rounds['scheduled']}회" in output["caption"]
        assert f"긴급 후보 {rounds.get('emergency', 0)}회" in output["caption"]
        assert meta["scenario"] == item["policy"] and output["region"] == region
        routes = meta["signature"]["routes"]
        assert routes["cadence"] == "R5"
        assert routes["routing"]["candidate_limit"] == 144
        assert routes["routing"]["full_ms"] == 100
        assert report["mileage"]["episode_approved_points"] == item["approved_points"]
    read_original = compare.read_manifest

    def different_cadence(*args):
        record = read_original(*args)
        record["dispatch"]["cadence"] = "R4"
        return record

    with monkeypatch.context() as changed:
        changed.setattr(compare, "read_manifest", different_cadence)
        with pytest.raises(ValueError, match="배차 설정"):
            compare.read_batch(region, key)
    timeline = root(region) / replay / "timeline.jsonl.gz"
    original = timeline.read_bytes()
    timeline.write_bytes(original[:-1])
    assert key in compare.list_batches(region)
    with pytest.raises(ValueError, match="지도 기록"):
        compare.read_batch(region, key)
    timeline.write_bytes(original)
    (root(region) / replay / "report.json").write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="지도 기록"):
        compare.read_batch(region, key)


@pytest.mark.parametrize(
    "region,percent,peak", [("seoul", 80, 52), ("daejeon", 100, 1)]
)
def test_resource_comparison_replays_identical_conditions(
    tmp_path, monkeypatch, region, percent, peak
):
    import os
    from dataclasses import asdict

    pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    from ai_backend.rebalancing.evaluation import independent_comparison as compare
    from ai_backend.rebalancing.evaluation.independent_review import review_template
    from ai_backend.rebalancing.evaluation.recording import read_manifest
    from ai_backend.rebalancing.fieldops.routing_settings import DispatchSettings
    from ai_backend.rebalancing.regions import get_region
    from ai_backend.rebalancing.resource_scenario import ResourceScenario
    from ai_backend.ui.independent_workspace import daily_rows

    monkeypatch.chdir(tmp_path)
    req = replace(
        fixture_inputs(monkeypatch, tmp_path, region),
        dispatch=DispatchSettings("R10", "R2"),
    )
    train_region(tmp_path, req, lambda **row: None, Event())
    saved = read_latest(get_region(region).run_path(req.run_id), region=region)
    days = compare.validation_days(region)
    if os.environ.get("MODUTA_EXTENDED_RL_TEST") != "1":
        days = days[:2]
        monkeypatch.setattr(compare, "validation_days", lambda area: days)
    scenario = ResourceScenario(region, percent, 0.5)

    def execute(config):
        key = compare.compare_independent(
            tmp_path,
            region,
            req.run_id,
            req.steps,
            saved.checksum,
            purpose="development",
            resources=config,
        )
        assert config.label in compare.list_batches(region)[key]
        return compare.read_batch(region, key)

    batch = execute(scenario)
    assert batch["minutes"] == 30
    assert batch["dispatch"] == saved.spec["dispatch"]
    assert batch["dispatch"]["routing_preset"] == "R10"
    assert batch["resources"] == asdict(scenario)
    assert len(batch["citizen_summary"]) == 9
    assert all(r["condition"] == scenario.label for r in batch["citizen_summary"])
    assert len(batch["rows"]) == len(days) * 3
    assert all(item["response_multiplier"] == 0.5 for item in batch["costs"])
    with pytest.raises(ValueError, match="공식 채택"):
        review_template(batch)
    for row in daily_rows(batch):
        assert row["available_peak"] == (
            82 if region == "seoul" and row["day"][5:7] == "09" else peak
        )
        assert row["staffing_percent"] == percent
        assert row["response_multiplier"] == 0.5
    replay = read_manifest(batch["rows"][0]["replay_id"], region)
    assert replay["resources"] == batch["resources"]
    assert replay["signature"]["citizen_response"]["response_multiplier"] == 0.5
    with pytest.raises(ValueError, match="입력"):
        replace(scenario, response_multiplier=0).verify(
            replay["day"], replay["signature"]
        )
    # R2는 30분 주기다. 서울 07~22시, 대전 모의 근무 24시간.
    check_table(batch, region, scheduled=30 if region == "seoul" else 48)
    repeated = execute(ResourceScenario.restore(region, batch["resources"]))
    assert batch["batch_id"] != repeated["batch_id"]
    assert [r["input_hash"] for r in batch["rows"]] == [
        r["input_hash"] for r in repeated["rows"]
    ]
    assert batch["reports"] == repeated["reports"]


def test_resource_scenarios_reject_invalid_and_mixed_conditions():
    from ai_backend.rebalancing.evaluation.independent_comparison import (
        compare_independent,
    )
    from ai_backend.rebalancing.resource_scenario import ResourceScenario

    scenario = ResourceScenario("seoul", 80, 0)
    for region, stress in [("daejeon", False), ("seoul", True)]:
        with pytest.raises(ValueError, match="운영 자원 진단"):
            compare_independent(
                None,
                region,
                "unused",
                1,
                "unused",
                purpose="development",
                stress=stress,
                resources=scenario,
            )
    for invalid in [
        {"region": "seoul", "staffing_percent": 80},
        {"region": "seoul", "staffing_percent": 80, "response_multiplier": False},
        {"region": "seoul", "staffing_percent": 100, "response_multiplier": 0.8},
        {"region": "daejeon", "staffing_percent": 80, "response_multiplier": 1},
        {"region": "seoul", "staffing_percent": True, "response_multiplier": 0.5},
    ]:
        with pytest.raises(ValueError):
            ResourceScenario.restore(invalid["region"], invalid)


def test_reset_discards_late_comparison_progress(monkeypatch):
    import asyncio
    from queue import SimpleQueue
    from threading import Lock

    from nicegui import ui
    from nicegui.testing import user_simulation

    from ai_backend.ui import independent_workspace as workspace

    queues = []
    timers = []
    resets = []

    def new_queue():
        queues.append(SimpleQueue())
        return queues[-1]

    def page():
        resets.append(
            workspace.independent_workspace("seoul", lambda: None, None, Lock(), None)
        )

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            previous = queues[-1]
            resets[-1]()
            previous.put("이전 작업의 늦은 진행 메시지")
            waiting = asyncio.Event()
            resume = asyncio.Event()

            async def pause_refresh(fn, *args):
                waiting.set()
                await resume.wait()
                return ([], []) if fn is workspace.list_runs else {}

            monkeypatch.setattr(workspace.run, "io_bound", pause_refresh)
            user.find(kind=ui.button, content="독립 정책·결과 불러오기").click()
            await asyncio.wait_for(waiting.wait(), timeout=5)
            try:
                timers[-1]()
                await user.should_see("지역별 E0-A 기록 확인 중")
            finally:
                resume.set()
            await user.should_see("정책 0개")

    monkeypatch.setattr(workspace, "SimpleQueue", new_queue)
    monkeypatch.setattr(ui, "timer", lambda interval, callback: timers.append(callback))
    asyncio.run(check())


def check_table(batch, region, *, scheduled):
    import asyncio
    import csv
    from io import StringIO
    from threading import Lock

    from nicegui import ui
    from nicegui.testing import user_simulation

    from ai_backend.rebalancing.evaluation.economics import costs_csv
    from ai_backend.ui.independent_workspace import daily_csv, independent_workspace

    replay_ids = []

    async def open_saved(key):
        replay_ids.append(key)

    def page():
        independent_workspace(region, lambda: None, open_saved, Lock(), lambda: None)

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            user.find(kind=ui.button, content="독립 정책·결과 불러오기").click()
            await user.should_see("비교 1건", retries=50)
            user.find(kind=ui.button, content="비교표 열기").click()
            await user.should_see("선택한 하루 지도 재생", retries=60)
            await user.should_see(batch["batch_id"])
            await user.should_see("시민 반응과 마일리지 효율")
            await user.should_see(
                f"배차 알고리즘 {batch['dispatch']['routing_preset']} · 배차 주기 {batch['dispatch']['cadence']}"
            )
            if "resources" in batch:
                await user.should_see("공식 채택 제외")
                user.find(
                    kind=ui.button, content="이 모델과 진단 설정 다시 사용"
                ).click()
                await user.should_see("실험 설정을 복사했습니다")
            await user.should_see("자정을 넘긴 대여 재시도의 최종 결과는 제외합니다.")
            await user.should_see("이월 재시도는 결과가 확정된 날 한 번만 포함")
            await user.should_see("두 포기율을 직접 비교하지 마세요.")
            assert any(
                c["label"] == "포기율(공통 요청)"
                for table in user.find(kind=ui.table).elements
                for c in table.columns
            )
            assert any(
                {
                    "10분 내 QR 처리 회차",
                    "10분 내 작업 완료(건)",
                    "작업 상태 미확인 회차",
                    "작업 상태 미확인 승인액(P)",
                }
                <= {c["label"] for c in table.columns}
                for table in user.find(kind=ui.table).elements
            )
            assert any(
                row.get("pair") == "기본 · B → C"
                for table in user.find(kind=ui.table).elements
                for row in table.rows
            )
            user.find(kind=ui.button, content="선택한 하루 지도 재생").click()
            await asyncio.sleep(0.05)
            assert replay_ids == [batch["rows"][0]["replay_id"]]

    asyncio.run(check())
    costs = list(csv.DictReader(StringIO(costs_csv(batch["costs"]))))
    assert {(r["baseline_id"], r["candidate_id"]) for r in costs} == {
        ("B", "C"),
        ("B", "E0-A"),
        ("C", "E0-A"),
    }
    csv_rows = list(csv.DictReader(StringIO(daily_csv(batch))))
    assert len(csv_rows) == len(batch["rows"])
    for csv_row, r in zip(csv_rows, batch["rows"], strict=True):
        assert csv_row["재생 ID"] == r["replay_id"]
        assert csv_row["배차 알고리즘"] == batch["dispatch"]["routing_preset"]
        assert csv_row["배차 주기"] == batch["dispatch"]["cadence"]
        assert csv_row["작업 분할 방식"] == "차량 여력 기반"
        assert (
            int(csv_row["정기 배차 회차"])
            == r["dispatch_rounds"]["scheduled"]
            == scheduled
        )
        assert int(csv_row["승인(P)"]) == r["approved_points"]
        assert int(csv_row["잠재 지급(P)"]) >= r["approved_points"]
        assert (
            int(csv_row["정산 후 잔액(P)"])
            == r["opening_remaining"] - r["approved_points"]
        )
        assert csv_row["잔액 0P 최초 관측(KST)"] == (r["exhausted_at"] or "")
        assert int(csv_row["실주행(m)"]) == r["distance_m"]
        assert int(csv_row["10분 내 QR 처리 회차"]) == r["overlap"]["matched_qr_slots"]
        assert int(csv_row["10분 내 작업 완료(건)"]) == r["overlap"]["completed_visits"]
        assert int(csv_row["작업 상태 미확인 회차"]) == r["overlap"]["unknown_slots"]
        assert (
            int(csv_row["작업 상태 미확인 승인액(P)"])
            == r["overlap"]["unknown_approved_points"]
        )
        assert csv_row["정산 상태"] == ("정산 완료" if r["terminal"] else "이월")
        assert csv_row["마감 미결(건)"] == ("0" if r["terminal"] else "")


@pytest.mark.parametrize("budget_setting", [{}, {"daily_budget": True}])
def test_matrix_cancel_during_preparation(monkeypatch, budget_setting):
    from contextlib import nullcontext
    from dataclasses import asdict
    from types import SimpleNamespace

    from ai_backend.rebalancing.evaluation import independent_comparison as compare
    from ai_backend.rebalancing.resource_scenario import ResourceScenario

    days = compare.validation_days("seoul")
    scenario = ResourceScenario("seoul")
    added, loaded, messages, closed = [], [], [], []

    class Cache(nullcontext):
        def __exit__(self, *args):
            closed.append(True)

    def load(day):
        loaded.append(day)
        return (None, None)

    def progress(message):
        messages.append(message)
        if added:
            raise InterruptedError("비교 중단")

    prepared = SimpleNamespace(holidays=(), add=lambda day, *_: added.append(day))

    def prepare(*args, daily_budget, **kwargs):
        assert daily_budget is budget_setting.get("daily_budget", False)
        return prepared

    monkeypatch.setattr(compare, "DayCache", lambda _: Cache())
    monkeypatch.setattr(compare, "IndependentDays", prepare)
    with pytest.raises(InterruptedError, match="비교 중단"):
        compare._matrix(
            SimpleNamespace(get=load),
            None,
            SimpleNamespace(id="seoul"),
            days,
            None,
            None,
            {"T": prepared},
            {
                "matrix": {scenario.label: asdict(scenario)},
                "purpose": "development",
                **budget_setting,
            },
            progress,
            dispatch=None,
        )
    assert loaded == added == [days[0]]
    assert closed == [True]
    assert messages[-1] == f"{scenario.label} · {days[1]} · 입력 준비 2/14"


def test_truck_sweeps_and_selector(tmp_path, monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from nicegui import ui
    from nicegui.testing import user_simulation

    from ai_backend.rebalancing.evaluation import independent_comparison as compare
    from ai_backend.rebalancing.fieldops.routing_settings import DispatchSettings
    from ai_backend.rebalancing.resource_scenario import (
        ResourceScenario,
        comparison_scenarios,
    )
    from ai_backend.ui import independent_workspace as workspace
    from ai_backend.ui.scenario_workspace import scenario_workspace

    target = ResourceScenario("seoul", 80, 0.5)
    assert [r.staffing_percent for r in comparison_scenarios(target, "staffing")] == [
        100,
        90,
        80,
        70,
    ]
    assert [
        (r.staffing_percent, r.response_multiplier)
        for r in comparison_scenarios(target, "response")
    ] == [(100, 1), (80, 1), (80, 0.5), (80, 0)]
    with pytest.raises(ValueError):
        comparison_scenarios(ResourceScenario("daejeon"), "staffing")
    monkeypatch.chdir(tmp_path)
    runs = [
        SimpleNamespace(
            run_id=p,
            policy=p,
            steps=144,
            dispatch=DispatchSettings("R10", "R1" if p == "E0-A" else "R4"),
            spec={"purpose": "development"},
            checksum="a" * 64,
        )
        for p in ("E0-A", "T")
    ]
    monkeypatch.setattr(workspace, "list_runs", lambda region: (runs, []))
    models_dir = tmp_path / "custom-models"

    def capture(*args, **kwargs):
        assert kwargs["models_dir"] == models_dir
        assert kwargs["truck"] == {"run_id": "T", "steps": 144, "checksum": "a" * 64}
        assert kwargs["campaign_source"] == "estimate"
        assert kwargs["sweep"] == "staffing" and not kwargs["stress"]
        raise ValueError("일괄 설정 전달 완료")

    monkeypatch.setattr(compare, "compare_independent", capture)

    def page():
        scenario_workspace(lambda: tmp_path, models_dir, None, region="seoul")

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            user.find(kind=ui.button, content="독립 정책·결과 불러오기").click()
            await user.should_see("정책 2개")
            [model] = user.find(kind=ui.select, content="이 지역의 E0-A 모델").elements
            [truck] = user.find(kind=ui.select, content="트럭 T 모델").elements
            with user:
                model.set_value("E0-A")
                truck.set_value("T")
            await user.should_see("총 98건")
            [campaign] = user.find(
                kind=ui.select, content="서울시 시민참여 마일리지"
            ).elements
            with user:
                campaign.set_value("off")
            await user.should_see("총 84건")
            [sweep] = user.find(kind=ui.select, content="정책 실험 범위").elements
            with user:
                sweep.set_value("staffing")
            await user.should_see("총 336건")
            with user:
                campaign.set_value("estimate")
            await user.should_see("총 392건")
            user.find(kind=ui.button, content="14일 비교 시작").click()
            await user.should_see("학습 배차 알고리즘·주기를 맞추세요.")
            runs[1].dispatch = runs[0].dispatch
            user.find(kind=ui.button, content="14일 비교 시작").click()
            await user.should_see("일괄 설정 전달 완료")

    asyncio.run(check())


def _synthetic_precompute_worker(drive, request, report, stop, **options):
    # spawn에서는 부모가 설정한 지역 입력이 상속되지 않는다. 자료 공급만 교체한다.
    with pytest.MonkeyPatch.context() as patch:
        fixture_inputs(patch, drive, request.region)
        train_region(drive, request, report, stop, **options)


def test_precompute_stop_in_spawned_worker(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    from ai_backend.rebalancing.experiment_settings import TRUCK_EXPERIMENT
    from ai_backend.ui import rl_training

    drive = tmp_path / "drive"
    drive.mkdir()
    monkeypatch.chdir(tmp_path)
    req = replace(
        fixture_inputs(monkeypatch, drive, "daejeon"),
        policy="T",
        experiment=TRUCK_EXPERIMENT,
        precompute_only=True,
    )
    monkeypatch.setattr(rl_training, "train_region", _synthetic_precompute_worker)

    def execute(request, *, cancel=False):
        job = rl_training.PolicyJob()
        job._status = rl_training.Status(request)
        progress = []
        report = job.report

        def capture(**row):
            report(**row)
            progress.append(row.get("stage", ""))
            if cancel and row.get("stage") == "관측 통계 준비":
                assert job.request_stop(job.status.attempt_id)

        job.report = capture
        job._execute(drive, request)
        result = job.status
        assert not result.running and result.diagnostic_fraction is None
        assert result.collected == result.saved == 0
        assert result.stage == ("사전 계산 중단" if cancel else "표준화 통계 준비 완료")
        assert result.stopping == cancel
        return result, progress

    first, stages = execute(req)
    assert first.calibration_steps == 144
    assert "표준화 통계 계산" in stages
    for policy in ("B", "C"):
        assert any(s.startswith(f"정책 {policy} 검산") and "회차" in s for s in stages)
    assert any("탐색 완료" in s for s in stages)
    share = replace(req, share_statistics=True)
    cache = share.statistics_cache(drive, None)
    [local] = cache.local.rglob("*.json")
    original = local.read_bytes()
    execute(share, cancel=True)
    assert not cache.drive.exists() and local.read_bytes() == original

    reused, _ = execute(share)
    assert reused.calibration_steps == 0
    assert "로컬 · Drive 저장" in reused.normalization
    [shared] = cache.drive.rglob("*.json")
    assert shared.read_bytes() == original

    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(other)
    execute(share, cancel=True)
    assert not share.statistics_cache(drive, None).local.exists()
    assert shared.read_bytes() == original


@pytest.mark.parametrize("stage", ["관측 통계 준비", "표준화 통계 계산"])
def test_precompute_stop_before_cache_or_during_calibration(
    tmp_path, monkeypatch, stage
):
    pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    from ai_backend.ui.rl_worker import TrainingPaused

    monkeypatch.chdir(tmp_path)
    drive = tmp_path / "drive"
    drive.mkdir()
    req = replace(
        fixture_inputs(monkeypatch, drive, "daejeon"),
        precompute_only=True,
        share_statistics=True,
    )
    cache = req.statistics_cache(drive, None)
    stop = Event()

    def report(**row):
        if row.get("stage") == stage:
            stop.set()

    with pytest.raises(TrainingPaused):
        train_region(drive, req, report, stop)
    assert stop.is_set()
    assert not cache.local.exists() and not cache.drive.exists()


@pytest.mark.parametrize("region,policy", [("seoul", "E0-A"), ("daejeon", "T")])
def test_calibrate_then_train_from_drive_and_local(
    tmp_path, monkeypatch, region, policy
):
    pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    from ai_backend.rebalancing import mileage_training
    from ai_backend.rebalancing.experiment_settings import TRUCK_EXPERIMENT
    from ai_backend.rebalancing.regions import get_region

    drive = tmp_path / "drive"
    drive.mkdir()
    monkeypatch.chdir(tmp_path)
    req = fixture_inputs(monkeypatch, drive, region)
    if policy == "T":
        req = replace(req, policy=policy, experiment=TRUCK_EXPERIMENT)
    req = replace(req, precompute_only=True, share_statistics=True)
    history = []

    def report(**row):
        history.append(row)

    train_region(drive, req, report, Event())
    assert not get_region(region).run_path(req.run_id).exists()
    assert max(row.get("calibration_steps", 0) for row in history) == 144
    assert not any(row.get("collected") for row in history)
    assert "Drive 저장" in history[-1]["normalization"]

    # 다른 PC를 모의한다. 드라이브와 시드만 같고 로컬 폴더·목표·실행 ID는 다르다.
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(other)

    def forbidden(*args):
        pytest.fail("기존 표준화 통계를 재계산함")

    monkeypatch.setattr(mileage_training, "_calibrate", forbidden)
    request = replace(req, precompute_only=False, share_statistics=False, steps=4)
    assert "Drive" in request.statistics_cache(drive, report).candidates()
    for source in ("Drive", "로컬"):
        history.clear()
        trial = replace(request, run_id="trial1" if source == "Drive" else "trial2")
        train_region(drive, trial, report, Event())
        assert any(
            "캐시 사용 가능 · " + source in row.get("normalization", "")
            for row in history
        )
        assert not any(row.get("calibration_steps") for row in history)
        assert (
            read_latest(get_region(region).run_path(trial.run_id), region=region).steps
            == 4
        )


def test_seoul_overflow_display_keeps_unknown_separate_from_zero():
    from ai_backend.ui.independent_workspace import _exposure

    row = {
        "condition": "baseline",
        "policy": "C",
        "empty_minutes": 1,
        "excess_minutes": 4,
    }
    batch = {"region": "seoul", "rows": [row, dict(row, above_400_minutes=0)]}
    assert _exposure(batch, "baseline", "C")["above_400_minutes"] == "미기록"
    row["above_400_minutes"] = 0
    assert _exposure(batch, "baseline", "C") == {
        "empty_minutes": 2,
        "excess_minutes": 8,
        "above_400_minutes": 0,
    }
    assert not _exposure(dict(batch, region="daejeon"), "baseline", "C")


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_truck_dynamic_training_and_matrix(
    tmp_path, monkeypatch, monthly_model, region
):
    """실제 Parquet 조회, 동적 예측과 CPU PPO를 연결한다. 6개 회귀 출력만 고정한다."""
    import json
    import os

    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    pytest.importorskip("gymnasium")
    pytest.importorskip("torch")
    from ai_backend.rebalancing import regions
    from ai_backend.rebalancing.evaluation import independent_comparison as compare
    from ai_backend.rebalancing.evaluation import supervised
    from ai_backend.rebalancing.experiment_settings import TRUCK_EXPERIMENT
    from ai_backend.training import model_catalog
    from ai_backend.training.model_c_metrics import ScoringFeatures
    from ai_backend.ui import rl_training

    monkeypatch.chdir(tmp_path)

    def key(index):
        return str(index + 1) if region == "seoul" else f"ST{index + 100:04d}"

    req = fixture_inputs(monkeypatch, tmp_path, region, station_key=key)
    area = regions.get_region(region)
    inputs = replace(area.inputs(), training_sets=lambda _: tmp_path)
    monkeypatch.setitem(regions._REGIONS, region, replace(area, inputs=lambda: inputs))
    period_evidence = {
        "schema_version": 1,
        "artifact_available_at": "2026-12-10T00:00:00+09:00",
        "targets": [
            {
                "partition": partition,
                "kind": "transactions",
                "minutes": 120,
                "prediction_at": f"{month}-15T12:00:00+09:00",
                "target_end": f"{month}-15T14:00:00+09:00",
                "split_end": f"{following}-01T00:00:00+09:00",
            }
            for partition, month, following in [
                ("training", "2024-10", "2024-11"),
                ("validation", "2024-11", "2024-12"),
            ]
        ],
    }
    selected = replace(
        monthly_model,
        training_months=("2024-10",),
        validation_months=("2024-11",),
        manifest={
            "region": region,
            "max_minutes": 120,
            "category_values": {},
            "period_evidence": period_evidence,
        },
    )
    mid = "model-" + "a" * 64
    monkeypatch.setattr(type(selected), "identity", mid)
    monkeypatch.setattr(supervised, "read_model_run", lambda *args: selected)
    monkeypatch.setattr(supervised, "snapshot_model", lambda *args: selected)
    models_dir = tmp_path / "custom-models"

    def training_models(folder, drive, region):
        return {}, {mid: selected.folder} if folder == models_dir else {}

    monkeypatch.setattr(rl_training, "prediction_models", training_models)
    days = compare.validation_days(region)
    if os.environ.get("MODUTA_MATRIX_14_DAYS") != "1":
        days = days[0], days[-1]
        monkeypatch.setattr(compare, "validation_days", lambda region: days)
    for month in sorted({d.strftime("%Y-%m") for d in (req.first, *days)}):
        folder = selected.horizon.dataset_root(tmp_path) / selected.profile / month
        folder.mkdir(parents=True)
        (folder / "manifest.json").write_text(
            json.dumps(
                {
                    "region": region,
                    "month": folder.name,
                    "max_minutes": 120,
                    "dataset_id": "sample",
                }
            )
        )
        numbers = [key(i) for i in range(11 if region == "seoul" else 2)]
        stamps = [
            datetime.combine(day, time()) + timedelta(minutes=10 * i)
            for day in (req.first, *days)
            if day.strftime("%Y-%m") == month
            for i in range(144)
        ]
        pq.write_table(
            pa.table(
                {
                    "station_no": numbers * len(stamps),
                    "prediction_at_kst": [at for at in stamps for _ in numbers],
                }
            ),
            folder / "features.parquet",
        )
    scorer = ScoringFeatures(
        "x.station_no",
        "",
        1,
        lambda batch: {k: np.zeros(batch.num_rows) for k in selected.horizon.targets},
    )
    monkeypatch.setattr(supervised, "restore_lightgbm", lambda *args: scorer)

    def train(request):
        train_region(tmp_path, request, lambda **row: None, Event())
        return read_latest(area.run_path(request.run_id), region=region)

    mileage = train(replace(req, mileage_history=region == "seoul"))
    truck = replace(
        req,
        policy="T",
        run_id="truck",
        experiment=TRUCK_EXPERIMENT,
        model_id=mid,
        models_dir=models_dir,
        mileage_rule="C2" if region == "seoul" else "C1",
    )
    assert not truck.shared_statistics_allowed
    saved = train(truck)
    resume = saved.request(146, device="cpu", models_dir=truck.models_dir)
    assert resume.model_id == mid and resume.mileage_rule == truck.mileage_rule
    with pytest.raises(ValueError, match="학습 조건"):
        train(replace(resume, model_id=None))
    final = train(resume)
    assert final.steps == 146
    assert final.spec["inputs"]["days"][str(req.first)]["forecast_model"] == mid
    assert final.spec["execution"]["model_period_mode"] == "retrospective-targets-v1"

    def compare_pair(**options):
        return compare.compare_independent(
            tmp_path,
            region,
            mileage.run_id,
            mileage.steps,
            mileage.checksum,
            purpose="development",
            truck={
                "run_id": final.run_id,
                "steps": final.steps,
                "checksum": final.checksum,
            },
            **options,
        )

    def local_models(folder, drive, *, region):
        return ([selected] if folder == truck.models_dir else []), []

    monkeypatch.setattr(model_catalog, "list_model_runs", local_models)
    with pytest.raises(ValueError, match="모델 C를 찾지"):
        compare_pair()
    from ai_backend.rebalancing.evaluation import input_versions
    from ai_backend.rebalancing.evaluation.periods import KST

    period_hash = saved.spec["model_period_sha256"]
    assert period_hash == final.spec["model_period_sha256"]
    # 같은 가중치와 ID를 가진 사본이 검증일 기준으로는 미래가 아니어도,
    # 학습 시각보다 1초 늦은 근거로 변경되면 피처를 읽기 전에 막는다.
    period_evidence["available_at"] = (
        datetime.combine(req.first, time(), KST) - timedelta(seconds=119)
    ).isoformat()
    assert selected.identity == mid
    with monkeypatch.context() as guard:
        guard.setattr(
            input_versions,
            "check_feature_periods",
            lambda *args, **kwargs: pytest.fail("바뀐 기간 근거에서 검증 피처를 읽음"),
        )
        with pytest.raises(ValueError, match="T 학습 당시의 모델 C 기간 근거"):
            compare_pair(models_dir=truck.models_dir)
    del period_evidence["available_at"]
    period_evidence["artifact_available_at"] = "2026-12-11T00:00:00+09:00"
    period_evidence["targets"].reverse()
    batch = compare.read_batch(region, compare_pair(models_dir=truck.models_dir))
    assert batch["forecast"]["model"] == mid
    assert batch["forecast"]["model_period_sha256"] == period_hash
    assert len(batch["rows"]) == 6 * len(days)


@pytest.mark.parametrize("rule", ["C0", "C2", "C3"])
def test_truck_seoul_rules(tmp_path, monkeypatch, rule):
    pytest.importorskip("gymnasium")
    pytest.importorskip("torch")
    from ai_backend.rebalancing.experiment_settings import TRUCK_EXPERIMENT
    from ai_backend.rebalancing.regions import get_region

    monkeypatch.chdir(tmp_path)
    req = fixture_inputs(monkeypatch, tmp_path, "seoul")
    truck = replace(req, policy="T", mileage_rule=rule, experiment=TRUCK_EXPERIMENT)
    with pytest.raises(ValueError, match="마일리지 규칙"):
        replace(truck, region="daejeon")
    assert (
        truck.statistics_cache(tmp_path, None).selection
        != replace(truck, mileage_rule="C1").statistics_cache(tmp_path, None).selection
    )
    train_region(tmp_path, truck, lambda **row: None, Event())
    record = read_latest(get_region("seoul").run_path(truck.run_id), region="seoul")
    assert record.request(20).mileage_rule == rule
    if rule == "C0":
        assert "서울 C0" in record.budget_label
        assert (
            record.spec["inputs"]["days"][str(req.first)]["seoul_campaign"]["source"]
            == "inactive"
        )
