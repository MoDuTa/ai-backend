"""합성 학습일만 사용해 A07 판정표의 재현성과 중단 조건을 확인한다."""

import json
from dataclasses import replace
from datetime import date, datetime, time, timedelta

import pytest

from ai_backend.rebalancing.contracts import Demand, NetworkSnapshot, StationState
from ai_backend.rebalancing.engine import (
    EventKind,
    Opening,
    SimulationEngine,
    Trip,
)
from ai_backend.rebalancing.engine.budget import KST, allocate_month
from ai_backend.rebalancing.engine.citizens import M0, M1, CitizenResponse
from ai_backend.rebalancing.engine.mileage import planned_limits
from ai_backend.rebalancing.evaluation.independent_preflight import (
    _check_inputs,
    _digest,
    load_independent_preflight,
    run_independent_preflight,
)
from ai_backend.rebalancing.evaluation.p68 import Criteria
from ai_backend.rebalancing.policies import ForecastMileage, NoMileage
from ai_backend.rebalancing.predictors import HistoricalAveragePredictor
from ai_backend.rebalancing.resource_scenario import ResourceScenario

CRITERIA = Criteria(1, 0.9, 0.9, 0.9, 30, 1, 10000, 300)
DAY = date(2025, 1, 2)


def build(
    day,
    seed,
    policy,
    *,
    region="seoul",
    stock=10,
    plan=True,
    no_trips=False,
    opening=None,
    late_trip=False,
    next_budget=84000000,
):
    at = datetime.combine(day, time(), KST)
    initial = NetworkSnapshot(
        at,
        (
            StationState("A", None, 10, stock, True),
            StationState("B", None, 10, 0, True),
        ),
    )
    month = allocate_month(
        day.strftime("%Y-%m"), {region: 2}, source="synthetic", as_of=at.replace(day=1)
    )
    predictor = HistoricalAveragePredictor(
        day,
        (
            (station, weekday, index, Demand(0, 0))
            for station in ("A", "B")
            for weekday in (day.isoweekday(), day.isoweekday() % 7 + 1)
            for index in range(144)
        ),
    )
    trips = (
        []
        if no_trips
        else [
            Trip(
                "fail", at + timedelta(minutes=1), at + timedelta(minutes=7), "B", "A"
            ),
            Trip(
                "success",
                at + timedelta(minutes=15),
                at + timedelta(minutes=22),
                "A",
                "B",
            ),
        ]
    )
    plans = [month]
    if late_trip:
        midnight = at + timedelta(days=1)
        trips = [
            Trip(
                "late",
                midnight - timedelta(minutes=5),
                midnight + timedelta(minutes=5),
                "A",
                "B",
            )
        ]
        if midnight.day == 1:
            plans.append(
                allocate_month(
                    midnight.strftime("%Y-%m"),
                    {region: 2},
                    source="synthetic",
                    as_of=midnight,
                    annual_budget=next_budget,
                )
            )
    return SimulationEngine(
        initial,
        trips,
        lead_minutes=2 if opening else 0,
        opening=opening,
        response=ResourceScenario(region).response(seed),
        mileage_limits=planned_limits(region, at, plans) if plan else None,
        predictor=predictor,
        policy=NoMileage() if policy == "B" else ForecastMileage(),
    )


@pytest.mark.parametrize(
    "day,budget,approved", [(2, 12000, 200), (31, 12000, 200), (31, 0, 0)]
)
def test_settlement_potential_is_separate_from_approval(
    tmp_path, day, budget, approved
):
    path = tmp_path / "baseline.json"
    when = DAY.replace(day=day)
    report = run_independent_preflight(
        lambda *args: build(*args, late_trip=True, next_budget=budget),
        [when],
        17,
        region="seoul",
        criteria=CRITERIA,
        registration=path,
    )
    pair = report["results"][str(when)]
    assert pair["B"]["episode_potential_points"] == 0
    row = pair["C"]
    assert row["potential_points"] == 0
    assert row["episode_potential_points"] == row["settlement_potential"] == 200
    assert row["terms"]["approved_points"] == row["settlement_approved"] == approved
    report.pop("sha256")
    row["episode_potential_points"] += 1
    path.write_text(json.dumps({**report, "sha256": _digest(report)}), encoding="utf8")
    with pytest.raises(ValueError, match="잠재 지급액"):
        load_independent_preflight(path, region="seoul", require_main=False)


def test_previous_development_report_keeps_unknown_settlement(tmp_path):
    path = tmp_path / "v1.json"
    report = run_independent_preflight(
        build,
        [DAY],
        17,
        region="seoul",
        criteria=CRITERIA,
        registration=path,
    )
    report.pop("sha256")
    report["version"] = "independent-baseline-v1"
    for row in report["results"][str(DAY)].values():
        row.pop("settlement_potential")
        row.pop("episode_potential_points")
    report["sha256"] = _digest(report)
    path.write_text(json.dumps(report), encoding="utf8")
    assert (
        load_independent_preflight(path, region="seoul", require_main=False) == report
    )
    with pytest.raises(ValueError):
        load_independent_preflight(path, region="seoul")


def test_main_checks_observed_stock_and_receipt_before_baselines(tmp_path):
    days = [date(2026, 1, d) for d in range(2, 9)]
    path = tmp_path / "registration.json"
    cutoff = datetime.combine(days[0], time(), KST) - timedelta(minutes=2)
    opening = Opening(
        observed_at=cutoff,
        received_at=cutoff,
        stations=(StationState("A", None, 10, 0, True),),
    )

    def factory(day, seed, policy):
        return build(day, seed, policy, region="daejeon", opening=current)

    current = opening
    signature = factory(days[0], 17, "B").input_signature(include_opening_evidence=True)
    signature["routes"] = {"schedule": {"region": "daejeon", "day": str(days[0])}}
    _check_inputs(signature, "daejeon", days[0], 17, True)
    with pytest.raises(ValueError, match="자정 보류"):
        _check_inputs(signature, "daejeon", days[0], 17, True, historical=True)
    from ai_backend.rebalancing.engine import EventKind, PriorTrade

    replay = Opening(
        trades=(PriorTrade("A", EventKind.RENTAL, cutoff, cutoff),),
        assumed_receipt=True,
        replay_cutoff=cutoff,
    )
    signature["opening_evidence"] = replay.evidence()
    _check_inputs(signature, "daejeon", days[0], 17, True, historical=True)
    with pytest.raises(ValueError, match="전날"):
        _check_inputs(signature, "daejeon", days[0], 17, True)
    signature["opening_evidence"]["prior_trade_count"] = 0
    with pytest.raises(ValueError, match="자정 보류"):
        _check_inputs(signature, "daejeon", days[0], 17, True, historical=True)
    for current in (
        replace(opening, assumed_receipt=True),
        replace(opening, stations=(replace(opening.stations[0], inventory=None),)),
        Opening(assumed_receipt=True),
    ):
        with pytest.raises(ValueError, match="전날"):
            run_independent_preflight(
                factory,
                days,
                17,
                region="daejeon",
                criteria=CRITERIA,
                registration=path,
                purpose="main",
            )
        assert not path.exists()
    report = run_independent_preflight(
        factory, days[:1], 17, region="daejeon", criteria=CRITERIA, registration=path
    )
    assert not report["main_ready"]


def test_reload_rejects_missing_or_assumed_opening_even_with_matching_hash(tmp_path):
    path = tmp_path / "registration.json"
    days = [date(2025, 1, d) for d in range(2, 9)]
    record = run_independent_preflight(
        build, days, 17, region="seoul", criteria=CRITERIA, registration=path
    )
    # 개발 판정표를 본 진단으로 바꿔 해시까지 다시 계산해도 근거를 검사한다.
    record.update(purpose="main", main_ready=True)
    record.pop("sha256")
    data = record["inputs"][str(days[0])]
    data.update(lead_minutes=2, opening_sha256="a" * 64)
    cutoff = "2025-01-01T23:58:00+09:00"
    evidence = Opening(
        observed_at=datetime.fromisoformat(cutoff),
        received_at=datetime.fromisoformat(cutoff),
        stations=(StationState("A", None, 10, 0, True),),
    ).evidence()
    for invalid in (
        None,
        dict(evidence, first_stock_count=0),
        dict(evidence, assumed_receipt=True),
        dict(evidence, observed_at=None),
        dict(evidence, received_at="2025-01-01T23:59:00+09:00"),
    ):
        data["opening_evidence"] = invalid
        record["input_sha256"] = _digest(record["inputs"])
        path.write_text(
            json.dumps({**record, "sha256": _digest(record)}), encoding="utf8"
        )
        with pytest.raises(ValueError, match="전날"):
            load_independent_preflight(path, region="seoul")


@pytest.mark.parametrize("region,day", [("seoul", DAY), ("daejeon", date(2026, 1, 2))])
def test_paired_baselines_freeze_criteria_without_runtime_metadata(
    tmp_path, region, day
):
    path = tmp_path / "trial" / "registration.json"

    def run(criteria=CRITERIA):
        progress = []
        report = run_independent_preflight(
            lambda *args: build(*args, region=region),
            [day],
            17,
            region=region,
            criteria=criteria,
            registration=path,
            progress=lambda *t: progress.append(t),
        )
        assert progress == [(1, 2), (2, 2)]
        return report

    record = run()
    assert record == run()
    pair = record["results"][day.isoformat()]
    assert len(record["weights"]) == 8
    assert not record["main_ready"]
    assert pair["B"]["terms"]["approved_points"] == 0
    assert pair["C"]["terms"]["approved_points"] == 300
    for baseline in pair.values():
        assert baseline["steps"] == 144
        assert baseline["terms"]["failures"] == baseline["terms"]["abandonments"] == 1
        assert baseline["score"] == pytest.approx(-sum(baseline["losses"].values()))
        assert baseline["step_stddev"] > 0
    with pytest.raises(ValueError):
        run(replace(CRITERIA, min_count=7))
    assert record == load_independent_preflight(
        path, region=region, require_main=False, expected_digest=record["sha256"]
    )
    with pytest.raises(ValueError):
        load_independent_preflight(path, region=region)
    with pytest.raises(ValueError):
        load_independent_preflight(
            path, region=region, require_main=False, expected_digest="f" * 64
        )
    record["criteria"]["max_center_pp"] = 77
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="해시"):
        load_independent_preflight(path, region=region, require_main=False)


@pytest.mark.parametrize(
    "day,purpose",
    [
        (date(2025, 1, 13), "development"),
        (date(2025, 11, 1), "development"),
        (DAY, "main"),
    ],
)
def test_unavailable_days_blocked_before_engine_start(tmp_path, day, purpose):
    with pytest.raises(ValueError):
        run_independent_preflight(
            lambda *args: pytest.fail("호출 금지"),
            [day],
            0,
            region="seoul",
            criteria=CRITERIA,
            registration=tmp_path / "bad",
            purpose=purpose,
        )


@pytest.mark.parametrize(
    "change,reason",
    [
        ("plan", "예산표"),
        ("stock", "입력"),
        ("no_trips", "표본"),
        ("policy", "기준선"),
        ("seed", "시드"),
    ],
)
def test_no_publication_on_missing_or_mismatched_evidence(tmp_path, change, reason):
    def factory(day, seed, policy):
        return build(
            day,
            seed + int(change == "seed"),
            "B" if change == "policy" else policy,
            stock=9 if change == "stock" and policy == "C" else 10,
            plan=change != "plan",
            no_trips=change == "no_trips",
        )

    path = tmp_path / "bad"
    with pytest.raises(ValueError, match=reason):
        run_independent_preflight(
            factory, [DAY], 0, region="seoul", criteria=CRITERIA, registration=path
        )
    assert not path.exists()


def test_region_response_is_direction_specific_and_preflight_checks_both():
    seoul = ResourceScenario("seoul").response(17)
    daejeon = ResourceScenario("daejeon").response(17)
    assert seoul.rental_sensitivity == daejeon.rental_sensitivity == M0
    assert seoul.return_sensitivity == M1
    assert daejeon.return_sensitivity == M0
    assert seoul.probability(100, 100, EventKind.RETURN) == pytest.approx(
        0.154465, abs=1e-6
    )
    assert seoul.probability(100, 100) == pytest.approx(0.214165, abs=1e-6)
    assert seoul.awareness_rate == daejeon.awareness_rate == 0.3
    assert CitizenResponse().return_sensitivity == M0
    wrong = {
        "citizen_seed": 17,
        "citizen_response": CitizenResponse(seed=17).settings(),
    }
    with pytest.raises(ValueError, match="지역별 R2"):
        _check_inputs(wrong, "seoul", DAY, 17, False)


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_candidate_sweep_only_changes_candidate_rule(region):
    from ai_backend.rebalancing.resource_scenario import comparison_scenarios

    target = ResourceScenario(region, 80 if region == "seoul" else 100, 0.5)
    scenarios = comparison_scenarios(target, "candidate")
    primary, control = scenarios[-2:]
    assert primary.response(3).maximize_utility
    assert primary.response_multiplier == control.response_multiplier == 1
    assert replace(primary.response(3), maximize_utility=False) == control.response(3)
    assert primary.label != control.label
    with pytest.raises(ValueError):
        ResourceScenario(region, behavior="unsupported")
    legacy = {"region": region, "staffing_percent": 100, "response_multiplier": 1.0}
    assert ResourceScenario.restore(region, legacy, legacy=True) == ResourceScenario(
        region
    )
    with pytest.raises(ValueError):
        ResourceScenario.restore(region, legacy)


def test_replay_checks_actual_candidate_rule_and_directional_slopes():
    scenario = ResourceScenario("daejeon")
    day = DAY.isoformat()
    signature = {
        "routes": {
            "schedule": {
                "day": day,
                "region": "daejeon",
                "delay_percent": 0,
                "owned": {"mock-1": 1},
                "schedules": {},
                "supply_percent": None,
            }
        },
        "citizen_response": scenario.response(1).settings(),
    }
    assert scenario.verify(day, signature) == 1
    for field, invalid in (
        ("maximize_utility", False),
        ("return", {"per_point": 0.002, "per_meter": 0.004}),
    ):
        with pytest.raises(ValueError, match="실제 시뮬레이션"):
            scenario.verify(
                day,
                {
                    **signature,
                    "citizen_response": {
                        **signature["citizen_response"],
                        field: invalid,
                    },
                },
            )
    signature["citizen_response"] = CitizenResponse(region="daejeon").settings()
    assert scenario.verify(day, signature, legacy=True) == 1


def test_operating_calendar_rejects_midnight_and_invalid_dates_before_simulation(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)

    def run(day):
        return run_independent_preflight(
            lambda *args: build(*args, region="daejeon"),
            [day],
            17,
            region="daejeon",
            criteria=CRITERIA,
            registration=tmp_path / "report.json",
            split_version="v002",
        )

    with pytest.raises(ValueError, match="직전일"):
        run(date(2026, 8, 31))
    with pytest.raises(ValueError, match="초기 재고 시각"):
        run(date(2026, 1, 2))
    assert not (tmp_path / "report.json").exists()
