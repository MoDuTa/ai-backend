"""합성 학습일만 사용해 A07 판정표의 재현성과 중단 조건을 확인한다."""

import json
from dataclasses import replace
from datetime import date, datetime, time, timedelta

import pytest

from ai_backend.rebalancing.contracts import Demand, NetworkSnapshot, StationState
from ai_backend.rebalancing.engine import CitizenResponse, SimulationEngine, Trip
from ai_backend.rebalancing.engine.budget import KST, allocate_month
from ai_backend.rebalancing.engine.mileage import planned_limits
from ai_backend.rebalancing.evaluation.independent_preflight import (
    load_independent_preflight,
    run_independent_preflight,
)
from ai_backend.rebalancing.evaluation.p68 import Criteria
from ai_backend.rebalancing.policies import ForecastMileage, NoMileage
from ai_backend.rebalancing.predictors import HistoricalAveragePredictor

CRITERIA = Criteria(1, 0.9, 0.9, 0.9, 30, 1, 10000, 300)
DAY = date(2025, 1, 2)


def build(day, seed, policy, *, region="seoul", stock=10, plan=True, no_trips=False):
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
    return SimulationEngine(
        initial,
        trips,
        response=CitizenResponse(region=region, seed=seed),
        mileage_limits=planned_limits(region, at, [month]) if plan else None,
        predictor=predictor,
        policy=NoMileage() if policy == "B" else ForecastMileage(),
    )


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
