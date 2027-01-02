"""임시 상태 폴더와 합성 요청만으로 01시 비교·재생 대조."""

from dataclasses import asdict, replace
from datetime import datetime, time, timedelta
from queue import SimpleQueue
from threading import Event, Lock
from types import SimpleNamespace

import pytest
from test_independent_training import fixture_inputs
from test_tashu_operating_day import FIXED, make, ride

from ai_backend.rebalancing.contracts import Mileage
from ai_backend.rebalancing.date_split import load_registered_split
from ai_backend.rebalancing.engine.budget import KST, allocate_month, save_plan
from ai_backend.rebalancing.evaluation import independent_comparison as runner
from ai_backend.rebalancing.evaluation import independent_preflight as pre
from ai_backend.rebalancing.evaluation import tashu_comparison as tc
from ai_backend.rebalancing.evaluation.independent_decisions import application
from ai_backend.rebalancing.evaluation.recording import read_replay
from ai_backend.rebalancing.independent_run import TASHU_DISPATCH
from ai_backend.rebalancing.regions import TASHU_GATE, get_region

REGION = "daejeon"
OPTIONS = {
    "truck": False,
    "roster": "TRK-02",
    "stress": False,
    "sweep": "selected",
    "carry_mode": "full",
    "candidate": "E0-A",
    "daily_budget": False,
    "budget_pair": True,
}


class Model:
    width = 24

    def offers(self, view):
        return {
            s.station_no: Mileage.NONE for s in view.stations if s.inventory is not None
        }


def test_groups():
    for candidate, stock, other in [("E0-A", 2, 2), ("T", 3, 2), (tc.JOINT, 4, 4)]:
        plan = tc.schedule(
            **{
                **OPTIONS,
                "candidate": candidate,
                "stress": True,
                "truck": True,
                "sweep": "tashu_factors",
            }
        )
        assert (
            len(plan["baseline"]["policies"]) == len(plan["limit_on"]["policies"]) == 6
        )
        for k in ("DJ-A", "DJ-C"):
            assert len(plan[k]["policies"]) == stock
        for k in ("full", "alternate_return", "tashu_reference", "tashu_nearby"):
            assert len(plan[k]["policies"]) == other
    with pytest.raises(ValueError):
        tc.schedule(**{**OPTIONS, "candidate": "T"})
    assert application({"delegated": 2, "forced_zero": 3})["status"] == "hold"
    assert application({"forced_zero": 3}, peak=True)["status"] == "not_applicable"
    assert (
        application({"voluntary_zero": 4, "deferred": 1, "forced_zero": 5})["rate"]
        == 0.8
    )
    assert application({"offer": 3, "deferred": 1}, peak=True)["status"] == "hold"


def city(day):
    at = datetime.combine(day, time(1), KST)
    x, y = TASHU_GATE
    trips = (
        ride(str(day), at + timedelta(hours=6)),
        ride("pm" + str(day), at + timedelta(hours=16)),
    )
    return replace(
        make(at=at, trips=trips),
        basis_month=day.strftime("%Y-%m"),
        locations={"A": (x + 0.03, y), "B": (x - 0.03, y)},
        districts={"A": "동구", "B": "서구"},
    )


@pytest.mark.parametrize("truck", [False, True])
def test_two_weeks(tmp_path, monkeypatch, truck):
    from ai_backend.rebalancing.joint_policy import ActionSpace
    from ai_backend.rebalancing.observations import encode_observation

    def route(obs):
        city_view = encode_observation(obs, state_width=57)
        return {
            k: a.intervention
            for k, a in ActionSpace.TRUCK.decode(city_view, [0, 0]).items()
        }

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MODUTA_RL_STATE_DIR", str(tmp_path / "runs"))
    fixture_inputs(monkeypatch, tmp_path, REGION)
    area = get_region(REGION)
    split = load_registered_split(REGION, "v002")
    days = split.comparison_days()
    for month in {
        d.replace(day=1)
        for day in days
        for d in (day, day + timedelta(days=1))
        if d.month not in (1, 2, 8, 9)
    }:
        save_plan(
            tmp_path / "config" / "rebalancing" / "budgets",
            allocate_month(
                month.strftime("%Y-%m"),
                {REGION: 2},
                source="fixture",
                as_of=datetime.combine(month, time(), KST),
            ),
        )
    exp = runner.Experiment(lead_minutes=2)
    model = Model()
    seed = 42
    from ai_backend.rebalancing import policy_checkpoints
    from ai_backend.rebalancing.adapters import daejeon
    from ai_backend.rebalancing.date_split_sharing import publish_date_split
    from ai_backend.rebalancing.evaluation.calibrate import selected
    from ai_backend.ui.independent_workspace import _execute

    publish_date_split(tmp_path, split)
    training = selected(split)[0]
    # 두 주의 지점 수는 같고 두 번째 주에 B가 빠지고 C가 들어온다.
    import json

    import pandas as pd

    table = (
        {
            str(d)[:7]: {"id-A": 10, "id-C": 12}
            if d in days[7:]
            else {"id-A": 10, "id-B": 10}
            for d in (training, *days)
        }
        if truck
        else {"A": 10, "B": 10}
    )

    def load_day(root, day, cache, *, capacities, dj):
        assert capacities == table and dj == 5
        raw = city(day)
        if not truck:
            return raw
        other = "C" if day in days[7:] else "B"
        locations = {"A": raw.locations["A"], other: raw.locations["B"]}
        points = pd.DataFrame.from_dict(
            locations, orient="index", columns=["latitude", "longitude"]
        )
        sizes, evidence = daejeon.operating_capacities(
            day, points, {k: "id-" + k for k in locations}, capacities
        )
        stations = tuple(
            replace(s, station_no=k, capacity=sizes[k])
            for s, k in zip(raw.initial.stations, locations, strict=True)
        )
        return replace(
            raw,
            locations=locations,
            capacity_evidence=evidence,
            initial=replace(raw.initial, stations=stations),
            districts={"A": "동구", other: "서구"},
            trips=tuple(replace(t, destination=other) for t in raw.trips),
        )

    opts = (
        {
            **OPTIONS,
            "truck": True,
            "candidate": tc.JOINT,
            "stress": True,
            "budget_pair": False,
        }
        if truck
        else OPTIONS
    )
    cases = tc.schedule(**opts)
    with runner.DayCache(days) as cache:
        prepared = runner.IndependentDays(
            tmp_path, area, days, "development", cache, exp, date_split=split
        )
        model.holidays = prepared.holidays
        first = days[0]
        prepared.add(first, city(first), FIXED)
        for name in ("B", "C"):
            engine = prepared.engine(first, seed, name)
            signature = engine.input_signature()
            result = pre._baseline(engine, name)
            pre._check_saved_row(result, signature)
            assert result["signals"]["new_approved"] == 0
    with runner.DayCache([training]) as cache:
        learner = runner.IndependentDays(
            tmp_path,
            area,
            [training],
            "development",
            cache,
            exp,
            date_split=split,
            training=True,
            training_policy="E0-A",
        )
        learner.add(
            training, load_day(tmp_path, training, None, capacities=table, dj=5), FIXED
        )
        train_input = learner.engine(training, seed, "C").input_signature()
    inputs = {str(training): train_input}
    criteria = asdict(runner.Criteria(1000, 0.8, 0.9, 0.8, 10, 1, 10000, 100))
    spec = {
        "policy": {"policy": "E0-A"},
        "purpose": "development",
        "date_split": split.identity(),
        "inputs": {"days": inputs},
        "dispatch": runner.dispatch_record(inputs, TASHU_DISPATCH),
        "seed": seed,
        "predictor_version": area.inputs().average_version,
        "experiment": asdict(exp),
        "independent": {
            "criteria": criteria,
            "preflight_sha256": "c" * 64,
            "input_sha256": "d" * 64,
        },
    }
    saved_model = SimpleNamespace(
        spec=spec, run_id="synthetic", steps=1, checksum="a" * 64
    )

    def registration(path, *, expected_digest, **kwargs):
        row = dict(train_input)
        if expected_digest == "e" * 64:
            row["operating_day"] = {**row["operating_day"], "history": "U2"}
        return {
            "split": split.identity(),
            "purpose": "development",
            "criteria": criteria,
            "seed": seed,
            "sha256": expected_digest,
            "input_sha256": "d" * 64,
            "inputs": {str(training): row},
        }

    monkeypatch.setattr(daejeon, "load_operating_day", load_day)
    from ai_backend.rebalancing import regions

    monkeypatch.setattr(regions, "average_for_split", lambda *a: FIXED)
    monkeypatch.setattr(
        runner.Preflight, "inspect", lambda self, data, **kw: self._check_start(data)
    )
    monkeypatch.setattr(runner, "load_independent_preflight", registration)
    model.requires_grad_ = lambda flag: None
    model.layout = SimpleNamespace(station_ids=("A", "B"), center_ids=("oesam",))
    model.interventions = route
    truck_spec = {
        **spec,
        "policy": {"policy": "T"},
        "mileage_partner": {"policy": "C"},
        "independent": {**spec["independent"], "preflight_sha256": "e" * 64},
    }

    def load_policy(run_id, **kwargs):
        if run_id == "truck":
            return model, {
                "spec": truck_spec,
                "sha256": {"policy.pt": "b" * 64},
                "updates": [{"actions": [0, 1, 0], "forced_actions": 0}],
            }
        assert run_id == saved_model.run_id
        return model, {"spec": spec, "sha256": {"policy.pt": saved_model.checksum}}

    monkeypatch.setattr(policy_checkpoints, "load_recorded_policy", load_policy)
    reference = None
    if truck:
        reference = {"run_id": "truck", "steps": 1, "checksum": "b" * 64}
        changed = {**train_input, "operating_basis_sha256": "0" * 64}
        truck_spec["inputs"] = {"days": {str(training): changed}}
        with pytest.raises(ValueError, match="편성·충돌 조건·K"):
            runner.TruckInference.load(
                tmp_path,
                region=REGION,
                purpose="development",
                **reference,
                mileage=runner.MileageReference("synthetic", 1, "a" * 64),
            )
        truck_spec["inputs"] = spec["inputs"]
    key = _execute(
        Lock(),
        tmp_path,
        REGION,
        saved_model,
        opts["stress"],
        Event(),
        SimpleQueue(),
        truck=reference,
        models_dir=tmp_path / "custom-models",
        capacity_json=json.dumps(table),
        carry_mode=opts["carry_mode"],
        candidate=opts["candidate"],
        budget_pair=opts["budget_pair"],
    )
    saved = runner.read_batch(REGION, key)
    assert saved["options"] == opts and saved["cases"] == cases
    if truck:
        jan, aug = (saved["capacity_months"][str(d)[:7]] for d in (days[0], days[7]))
        assert jan["plan"] == aug["plan"] == saved["operating_basis"]
        assert jan["snapshot"] != aug["snapshot"]
        assert jan["stations"] != aug["stations"]
        _check_validation_points(monkeypatch, key, saved, spec, truck_spec)
    batch = saved
    rows = saved["rows"]
    assert len(rows) == 14 * (22 if truck else 8)
    summary = tc.results(batch, days)
    assert saved["analysis"] == summary["analysis"]
    from ai_backend.rebalancing.evaluation.replay_comparison import compare_replays
    from ai_backend.ui.independent_workspace import daily_csv

    csv = daily_csv(saved)
    assert "T 오전 정상 판단" in csv and "01시 미결" in csv

    def replay_id(policy):
        return next(
            r["replay_id"]
            for r in rows
            if r["condition"] == "full"
            and r["policy"] == policy
            and r["day"] == str(days[5])
        )

    comparison = compare_replays(
        replay_id("E0-A"), replay_id("T+E0-A" if truck else "C"), REGION
    )
    assert all(m["start_hour"] == 1 for m in comparison["maps"])
    assert len(saved["analysis"]["budget_comparison"]) == (0 if truck else 42)
    assert (
        sum(
            p["base"] == "B" and p["policy"] == "C"
            for p in summary["analysis"]["pairs"]
        )
        >= 1
    )
    assert saved["analysis"]["summary"]["verdict"] == "보류"
    for label, case in cases.items():
        subset = [r for r in rows if r["condition"] == label and r["policy"] == "E0-A"]
        assert [i for i, r in enumerate(subset) if r["terminal"]] == [6, 13]
        assert [i for i, r in enumerate(subset) if not r["previous_replay"]] == [0, 7]
        assert all(("daily" in r) == case["daily_budget"] for r in subset)
        assert subset[0]["by_district"]["동구"]["rental_attempts"] == 2
        assert subset[0]["peaks"]["pm"]["return_attempts"] == 1
        _, report, _, payload = read_replay(
            subset[-1]["replay_id"], REGION, comparison=True
        )
        assert report["policy_decisions"] == subset[-1]["policy_decisions"]
        assert payload["start_hour"] == 1
        assert len(payload["decision_frames"]) == 144
    if truck:
        for name in ("T0", "T", "T+E0-A"):
            row = next(r for r in rows if r["policy"] == name)
            assert "T" in row["policy_decisions"]["components"]
            read_replay(row["replay_id"], REGION)
    from copy import deepcopy

    for label in ("baseline", "limit_on") if not truck else ("full",):
        series = [r for r in rows if r["condition"] == label and r["policy"] == "C"]
        bad = deepcopy(series[1])
        first = bad["calendar_days"][0]
        if label == "limit_on":
            first["daily"]["opening_remaining"] -= 100
        else:
            first["opening_remaining"] -= 100
            bad["opening_remaining"] -= 100
        with pytest.raises(ValueError, match="잔액 인계"):
            tc._check_day(bad, series[0])
        bad = deepcopy(series[1])
        bad["calendar_days"][0]["date"] = series[0]["day"]
        with pytest.raises(ValueError, match="원장 경계"):
            tc._check_day(bad, series[0])
    changed = deepcopy(cases)
    changed["full"]["policies"].remove("C")
    with pytest.raises(ValueError):
        tc.results({**batch, "cases": changed}, days)
    for field, group in (("by_district", "동구"), ("peaks", "am")):
        badrow = deepcopy(rows[0])
        badrow[field][group]["rental_attempts"] += 1
        with pytest.raises(ValueError, match="구별·피크별"):
            tc.results({**batch, "rows": [badrow, *rows[1:]]}, days)
    for change in (
        {"common_extra_seconds": float("nan")},
        {"movement_histogram": {"inf": 1}},
    ):
        with pytest.raises(ValueError, match="이동"):
            tc.results({**batch, "rows": [{**rows[0], **change}, *rows[1:]]}, days)
    for bad in (rows[1:], rows + [rows[0]]):
        with pytest.raises(ValueError):
            tc.results({**batch, "rows": bad}, days)

    # 요약과 CSV까지 같은 잘못된 시간으로 재집계해도 원본의 업무량과 달라야 한다.
    if not truck:
        rows[0]["work_seconds"] += 60
        batch.update(tc.results(batch, days))
        folder = runner._root(area) / key
        (folder / "summary.json").write_text(runner.encode(batch), encoding="utf8")
        (folder / "pairs.csv").write_text(
            runner.pairs_csv(batch["analysis"]), encoding="utf-8-sig", newline=""
        )
        (folder / "COMPLETE").write_text(
            runner.checksum(folder / "summary.json"), encoding="ascii"
        )
        with pytest.raises(ValueError, match="운영 근거"):
            runner.read_batch(REGION, key)


def _check_validation_points(monkeypatch, key, saved, spec, truck_spec):
    from ai_backend.ui import rl_trends
    from ai_backend.ui.rl_runs import SavedRun

    # 위 합성 모델의 저장 단계만 대역으로 제공하고 비교표와 재생은 실제로 읽는다.
    for run_id, config, checksum in (
        ("synthetic", spec, "a" * 64),
        ("truck", truck_spec, "b" * 64),
    ):
        model = SavedRun(run_id, 1, dict(config, region=REGION), [], checksum, 0)

        def read_checkpoint(folder, step, *, region, verify_policy, current=model):
            assert verify_policy and region == REGION
            assert folder.name == current.run_id and step == current.steps
            return current

        monkeypatch.setattr(rl_trends, "read_step", read_checkpoint)
        rows, skipped = rl_trends.validation_points(model)
        assert skipped == 0 and len(rows) == 1
        row = rows[0]
        assert (row["id"], row["kind"], row["case"]) == (key, "6정책", "baseline")
        metrics = saved["reports"]["baseline"]["metrics"][model.policy]
        assert row["km"] == metrics["distance_m"] / 1000
        assert row["approved_points"] == metrics["approved_points"]


def test_direction_and_tie():
    key = "full/C/E0-A"

    def row(n):
        return {
            "matched": {
                key: {
                    "requests": 1000,
                    "abandonments": 0,
                    "rental_attempts": 1000,
                    "rental_failures": n,
                    "return_attempts": 1000,
                    "return_failures": 0,
                }
            },
            "distance_m": 0,
            "approved_points": 0,
            "full": {d: {"original": 1250} for d in ("rental", "return")},
        }

    rows = {
        ("baseline", "C"): [row(2)],
        ("baseline", "E0-A"): [row(1)],
        ("full", "C"): [row(2)],
        ("full", "E0-A"): [row(3)],
    }
    assert tc._direction(rows, "full", ("C", "E0-A"))["reversed"] == ["rental_failures"]
    rows["full", "E0-A"] = [row(2)]
    assert not tc._direction(rows, "full", ("C", "E0-A"))["reversed"]


def test_limits_and_zeroes():
    from copy import deepcopy

    from ai_backend.rebalancing.evaluation.request_samples import DISTRICTS

    bucket = {
        "rental_attempts": 1000,
        "rental_failures": 0,
        "return_attempts": 1000,
        "return_failures": 0,
    }
    metric = {
        **bucket,
        "rental_attempts": 5000,
        "return_attempts": 5000,
        "requests": 5000,
        "abandonments": 0,
        "approved_points": 0,
        "distance_m": 100,
        "full": {d: {"original": 6250} for d in ("rental", "return")},
        "by_district": {
            k: dict(bucket) if k != "unknown" else dict.fromkeys(bucket, 0)
            for k in DISTRICTS
        },
        "peaks": {"am": dict(bucket), "pm": dict(bucket)},
    }
    base = deepcopy(metric)
    day = {
        "policy": "C",
        "data_coverage": 0.9,
        "operations_measured": True,
        "terminal": True,
        "unsettled_trips": 0,
        "unsettled_points": 0,
        "return_limit": "unlimited",
        "common_extra_seconds": 0,
        "approved_points": 0,
        "distance_m": 100,
    }
    other = {**day, "policy": "E0-A", "common_extra_seconds": 50000}

    def screen():
        return tc.tashu_screen(
            base,
            metric,
            [day],
            [other],
            runner.Criteria(1000, 0.8, 0.9, 0.8, 10, 1, 10000, 100),
        )["screen"]

    assert screen() == "보류"
    metric.update(distance_m=90, rental_failures=5)
    assert screen() == "사람 검토"
    metric["approved_points"] = 1
    assert screen() == "보류"
    metric.update(approved_points=0, distance_m=110, rental_failures=95)
    base.update(rental_failures=100)
    assert screen() == "사람 검토"
    other["unsettled_trips"] = 1
    assert screen() == "보류"
    other.update(unsettled_trips=0, common_extra_seconds=50001)
    assert screen() == "보류"
    other["common_extra_seconds"] = 0
    metric["peaks"]["pm"]["return_failures"] = 2
    assert screen() == "보류"
    metric["peaks"]["pm"]["return_failures"] = 1
    metric["by_district"]["동구"]["rental_failures"] = 11
    assert screen() == "보류"


def test_preflight_ledgers():
    settings = {"split": {}, "purpose": "main", "seed": 42, "criteria": {}}
    sig = dict.fromkeys(
        (
            "operating_basis_sha256",
            "trips_sha256",
            "profiles_sha256",
            "citizen_response",
            "routes",
            "opening_sha256",
            "network_sha256",
            "carry_in_sha256",
        ),
        "same",
    )

    def record(history):
        return {
            **settings,
            "inputs": {
                "day": {**sig, "operating_day": {"history": history, "conflict": "I00"}}
            },
        }

    a, b = record("U0"), record("U2")
    pre.check_paired_ledgers(a, b)
    b["inputs"]["day"]["trips_sha256"] = "other"
    with pytest.raises(ValueError, match="U0"):
        pre.check_paired_ledgers(a, b)

    def result(n):
        return {
            "signals": {"offers": n, "new_approved": n},
            "first_rental": {"attempts": 1000},
            "step_stddev": 1,
            "terms": {"distance_km": 1, "approved_points": 100},
        }

    pair = {"B": result(0), "C": result(0)}
    criteria = runner.Criteria(1000, 0.8, 0.9, 0.8, 10, 1, 10000, 100)
    with pytest.raises(ValueError, match="신규"):
        pre._check_signals({"day": pair}, criteria)
    pair["C"] = result(100)
    pre._check_signals({"day": pair}, criteria)


@pytest.mark.parametrize("policy", ["E0-A", "T"])
def test_month_end_registration(tmp_path, monkeypatch, policy):
    from datetime import date

    from test_daejeon_operating_inputs import SITE, publish

    from ai_backend.rebalancing.adapters.daejeon_average import OperatingAverage
    from ai_backend.rebalancing.adapters.opening import operating_opening

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MODUTA_RL_STATE_DIR", str(tmp_path / "runs"))
    day = date(2026, 1, 31)
    publish(tmp_path, day)
    fixture_inputs(monkeypatch, tmp_path, REGION)
    area = get_region(REGION)
    split = load_registered_split(REGION, "v002")
    raw = city(day)
    raw = replace(
        raw,
        initial=replace(raw.initial, stations=(*raw.initial.stations, SITE)),
        locations={**raw.locations, SITE.station_no: TASHU_GATE},
        districts={**raw.districts, SITE.station_no: "동구"},
        opening=operating_opening(raw.initial.at, None),
    )
    avg = OperatingAverage(tmp_path, day)
    assert avg.covered_slots(raw.initial.by_station)[0] > 0
    assert set(avg.evidence) == {"2026-01"}
    with runner.DayCache([day]) as store:
        prepared = runner.IndependentDays(
            tmp_path,
            area,
            [day],
            "development",
            store,
            runner.Experiment(lead_minutes=2),
            training=policy == "E0-A",
            training_policy=policy,
            date_split=split,
        )
        prepared.add(day, raw, avg)
        request = SimpleNamespace(
            policy=policy,
            split_version=split.version,
            days=(day,),
            seed=42,
            run_id="monthly",
        )
        report = prepared.register(request, None, None)
        assert set(avg.evidence) == {"2026-01", "2026-02"}
        saved = SimpleNamespace(spec={"independent": report})
        assert prepared.register(request, None, saved) == report
        record = pre.load_independent_preflight(
            runner.preregistration(area, request.run_id),
            region=REGION,
            expected_digest=report["preflight_sha256"],
            require_main=False,
        )
        assert (
            record["inputs"][str(day)]["profiles_sha256"]
            == avg.training_profiles_sha256()
        )


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "[]",
        "{}",
        '{"A":true}',
        '{"A":1,"A":2}',
        '{"A":0}',
        '{" A":10}',
        '{"A":1.5}',
        '{"2026-13":{"a":10}}',
        '{"2026-01":{"a":10,"a":12}}',
        '{"2026-01":{"a":0}}',
        '{"2026-01":{"a":10},"2026-08":10}',
    ],
)
def test_tashu_capacity_rejected(bad):
    from ai_backend.rebalancing.regions import parse_tashu_capacities

    with pytest.raises(ValueError):
        parse_tashu_capacities(bad)


def test_tashu_options():
    from ai_backend.ui.rl_workspace import _training_options

    r = SimpleNamespace(region=REGION, split_version="v002")
    a = {
        "routes": {"schedule": {"roster": "TRK-01"}},
        "operating_day": {"conflict": "I02"},
        "operating_basis_sha256": "d" * 64,
    }
    days = {"2026-01-03": a}
    saved = SimpleNamespace(spec={"inputs": {"days": days}})
    raw = '{"ST0002":12}'
    assert _training_options(r, raw, "TRK-02", "I00", saved) == {
        "capacities": {"ST0002": 12},
        "roster": "TRK-01",
        "conflict": "I02",
    }
    with pytest.raises(ValueError):
        _training_options(r, raw, None, None)
    days["2026-01-04"] = {**a, "operating_basis_sha256": "f" * 64}
    with pytest.raises(ValueError):
        _training_options(r, raw, "TRK-01", "I02", saved)
    r.split_version = "v001"
    assert _training_options(r, raw, "TRK-01", "I02") == {}


def test_operating_selector(tmp_path, monkeypatch):
    import asyncio

    from nicegui import ui
    from nicegui.testing import user_simulation

    from ai_backend.ui import independent_workspace as workspace

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MODUTA_RL_STATE_DIR", str(tmp_path / "runs"))
    basis = {
        "routes": {"schedule": {"roster": "TRK-01"}},
        "operating_day": {"conflict": "I02"},
        "operating_basis_sha256": "d" * 64,
    }
    spec = {
        "purpose": "development",
        "date_split": load_registered_split(REGION, "v002").identity(),
        "inputs": {"days": {"2026-01-01": basis}},
    }
    runs = [
        SimpleNamespace(
            run_id=name,
            policy=name,
            steps=144,
            dispatch=TASHU_DISPATCH,
            spec=spec,
            checksum="a" * 64,
        )
        for name in ("E0-A", "T")
    ]
    monkeypatch.setattr(workspace, "list_runs", lambda region: (runs, []))
    captured = []

    def capture(*a, **kw):
        captured.append(kw)
        raise ValueError("합성 설정 전달 완료")

    monkeypatch.setattr(runner, "compare_independent", capture)

    def page():
        workspace.independent_workspace(
            REGION,
            lambda: tmp_path,
            None,
            Lock(),
            None,
            models_dir=tmp_path / "models-t",
        )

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
            await user.should_see("TRK-01 · I02")
            [capacities] = user.find(
                kind=ui.textarea, content="학습과 동일한 지점별 K"
            ).elements
            [stock] = user.find(kind=ui.checkbox, content="DJ-A·C").elements
            [pair] = user.find(kind=ui.checkbox, content="일 한도 ON·OFF").elements
            [sweep] = user.find(kind=ui.select, content="추가 민감도").elements
            with user:
                capacities.set_value('{"ST0002":12}')
                stock.set_value(True)
                pair.set_value(True)
                sweep.set_value("tashu_factors")
            await user.should_see("총 504건")
            user.find(kind=ui.button, content="14일 비교 시작").click()
            await user.should_see("합성 설정 전달 완료")
            [options] = captured
            assert options["models_dir"] == tmp_path / "models-t"
            assert (
                options["stress"]
                and options["budget_pair"]
                and options["truck"]["run_id"] == "T"
            )
            assert (
                options["candidate"] == "T+E0-A" and options["sweep"] == "tashu_factors"
            )
            assert (
                options["capacities"] == {"ST0002": 12} and options["resources"] is None
            )

    asyncio.run(check())


def _matched_day(day, key, n):
    return {
        "day": day,
        "matched": {
            key: {
                "requests": n,
                "abandonments": 0,
                "rental_attempts": n,
                "rental_failures": 0,
                "return_attempts": n,
                "return_failures": 0,
            }
        },
        "full": {d: {"original": 1200} for d in ("rental", "return")},
        "approved_points": 0,
        "distance_m": 0,
        "potential_points": 0,
        "remaining_after_settlement": 1000,
        "exhausted_at": None,
    }


@pytest.mark.parametrize(
    "fault", ["day_shift", "negative", "bool", "overflow", "above_original"]
)
def test_matched_direction_rejects_invalid_daily_sample(fault):
    key = "full/C/E0-A"
    pair = ("C", "E0-A")
    rows = {
        (case, p): [_matched_day(i, key, 1000) for i in range(2)]
        for case in ("baseline", "full")
        for p in pair
    }
    if fault == "day_shift":
        for p in pair:
            for i, n in enumerate((999, 1001)):
                rows["full", p][i]["matched"][key]["rental_attempts"] = n
    elif fault == "above_original":
        for series in rows.values():
            series[0]["matched"][key]["rental_attempts"] = 1201
    else:
        rows["full", "C"][0]["matched"][key]["rental_failures"] = {
            "negative": -1,
            "bool": True,
            "overflow": 1001,
        }[fault]
    with pytest.raises(ValueError, match="공통"):
        tc._direction(rows, "full", pair)


def test_budget_pair_requires_same_sample_across_policies():
    cases = tc.schedule(**OPTIONS)
    rows = {
        (case, p): [_matched_day(1, "limits", 999 if p == "B" else 1000)]
        for case in ("baseline", "limit_on")
        for p in cases["baseline"]["policies"]
    }
    with pytest.raises(ValueError, match="공통"):
        tc._budget_comparison(rows, cases)
