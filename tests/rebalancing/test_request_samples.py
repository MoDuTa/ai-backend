"""정책별로 관측 가능한 시도가 달라져도 같은 요청을 짝지어 비교한다."""

import json
from dataclasses import asdict, replace
from datetime import date, datetime, timedelta
from types import SimpleNamespace as NS

import pytest

from ai_backend.rebalancing.contracts import CenterState, NetworkSnapshot, StationState
from ai_backend.rebalancing.engine import EventKind, Outcome, Trip
from ai_backend.rebalancing.engine.events import EventResult
from ai_backend.rebalancing.evaluation import p68
from ai_backend.rebalancing.evaluation.comparison import _paired
from ai_backend.rebalancing.evaluation.request_samples import (
    RequestIndex,
    RequestSample,
    matched,
)

AT = datetime(2025, 10, 1, tzinfo=p68.KST)
RENT, RETURN = EventKind.RENTAL, EventKind.RETURN
OK, UNKNOWN = Outcome.APPLIED, Outcome.UNKNOWN_INVENTORY
CITY = NetworkSnapshot(
    AT,
    (StationState("A", "west", 10, 1, True), StationState("B", "east", 10, 1, True)),
    (CenterState("west"), CenterState("east")),
)


def source(*ids):
    return RequestIndex(
        NS(
            initial=CITY,
            trips=tuple(
                Trip(key, AT, AT + timedelta(minutes=5), "A", "B") for key in ids
            ),
            carry_in=(),
        )
    )


def event(key, result=OK, kind=RENT, *, retry=False, station="A"):
    return EventResult(AT, kind, key, station, 1, 0, result, retry=retry)


def step(*events, choices=(), payments=()):
    return NS(
        plan=NS(decision=NS(actions={"A": 0})),
        snapshot=CITY,
        choices=choices,
        events=events,
        payments=payments,
    )


def test_intersection_uses_original_direction_and_center_not_order_or_retry():
    ids = source("extra-trip", "redirected", "lost", "other")
    base, new = RequestSample(ids), RequestSample(ids)
    base.collect(
        step(
            event("extra-trip", Outcome.EMPTY),
            event("redirected"),
            event("lost"),
            event("other", UNKNOWN),
            event("redirected", OK, RETURN),
            event("lost", OK, RETURN),
        )
    )
    new.collect(
        step(
            event("lost", UNKNOWN),
            event("other"),
            event("redirected", Outcome.EMPTY, station="B"),
            event("redirected", retry=True),
            event("extra-trip"),
            event("extra-trip", OK, RETURN),
            event("redirected", OK, RETURN),
            payments=[NS(trip_id="extra-trip", approved=100)],
        )
    )
    pair = _paired([matched(new, base)])
    assert pair["rental"]["count"] == 2
    assert pair["rental"]["candidate_only"] == pair["rental"]["baseline_only"] == 1
    assert pair["rental"]["candidate_rate"] == pair["rental"]["baseline_rate"] == 0.5
    assert pair["return"]["count"] == 1
    assert pair["by_center"]["west"]["rental"]["count"] == 2
    assert pair["by_center"]["east"]["return"]["count"] == 1
    assert pair["abandonment"] == {"candidate_rate": 0, "baseline_rate": 0.5}
    assert pair["extra_completed"] == 1 and pair["points_per_extra_completion"] == 100
    assert "extra-trip" not in json.dumps(pair)
    assert _paired([matched(base, new)])["points_per_extra_completion"] is None
    with pytest.raises(ValueError, match="인덱스"):
        matched(new, RequestSample(source("extra-trip")))


def test_pending_unknown_and_missing_returns_do_not_masquerade_as_success():
    ids = source("unseen", "unknown", "retry", "late")
    new, base = RequestSample(ids), RequestSample(ids)
    late = NS(
        accepted=True,
        kind=RENT,
        trip_id="late",
        retry=False,
        at=ids.end - timedelta(seconds=5),
        alternative=NS(delay=timedelta(seconds=10), meters=20),
    )
    new.collect(
        step(
            event("unknown", UNKNOWN),
            event("retry", Outcome.EMPTY),
            event("retry", UNKNOWN, retry=True),
            choices=[late],
        )
    )
    base.collect(step(event("unknown", Outcome.EMPTY), event("retry"), event("late")))
    summary = new.summary(
        {
            "first_rental": {"attempts": 1, "failures": 1, "unknown_attempts": 1},
            "first_return": {"attempts": 0, "failures": 0, "unknown_attempts": 0},
            "reward": {"seoul": {"abandonments": 0}},
        }
    )
    assert summary["rental"] == {
        "original": 4,
        "known": 1,
        "unknown": 1,
        "failures": 1,
        "coverage": 0.25,
        "failure_rate": 1,
        "pending": 1,
        "not_attempted": 1,
    }
    assert summary["return"]["not_attempted"] == 4
    assert summary["application_rate"] == 0.5
    assert summary["extra_meters"] == 10 and summary["mover_seconds_p95"] == 5
    pair = _paired([matched(new, base)])
    assert pair["rental"]["coverage_reduced"] and pair["rental"]["neither"] == 1
    assert pair["return"]["candidate_rate"] is None
    assert pair["abandonment"]["candidate_rate"] is None


def test_carry_in_and_weighted_rates_use_directional_denominators():
    carry = Trip("prior", AT - timedelta(minutes=1), AT, "A", "B")
    ids = RequestIndex(NS(initial=CITY, trips=(), carry_in=(carry,)))
    x, y = RequestSample(ids), RequestSample(ids)
    x.collect(step(event("prior", Outcome.FULL, RETURN)))
    y.collect(step(event("prior", OK, RETURN)))
    one = matched(x, y)
    assert one["counts"]["rental_original"] == 0
    z = RequestSample(source("a", "b"))
    z.collect(step(event("a", OK, RETURN), event("b", OK, RETURN)))
    assert _paired([one, matched(z, z)])["return"]["candidate_rate"] == pytest.approx(
        1 / 3
    )


RULES = p68.Criteria(10, 0.8, 0.8, 0.5, 10, 1, 1100, 2)
CHECKS = {"no_leakage": True, "legal_actions": True, "payment_integrity": True}


def test_p68_registers_distinct_verified_rule_days_before_test(tmp_path, monkeypatch):
    settings = {
        "purpose": "development",
        "experiment": {},
        "budget": 1200,
        "intercept": -1.5,
        "code_sha256": "abc",
        "model": "model-id",
    }
    meta = dict(
        settings,
        phase="validation",
        preset="D",
        predictor="model-c",
        minutes=10,
        execution={"environment_version": p68.ENVIRONMENT_VERSION},
        policy={"kind": "rule"},
        seed=101,
        forecast={"model": settings["model"]},
        files={"report.json": "digest"},
    )

    def read(key, region):
        report = {
            "requests": {
                "rental": {"failure_rate": int(key) / 100},
                "return": {"failure_rate": 0},
                "abandonment_rate": 0,
                "seconds_per_request": 3,
            },
            "reward": {"seoul": {"distance_km": 1}},
            "mileage": {"episode_approved_points": 800},
        }
        return dict(meta, day=f"2025-10-0{key}"), report

    monkeypatch.setattr(p68, "read_report", read)
    config = tmp_path / "criteria.json"
    config.write_text(
        json.dumps(
            {"baseline_ids": ["1", "2"], "criteria": asdict(RULES), "checks": CHECKS}
        )
    )
    record = p68.register(config, settings, [date(2025, 11, 1)])
    assert record["baseline"]["spread"]["rental"]["std"] == pytest.approx(0.005)
    assert record["baseline"]["rows"][0]["sha256"] == "digest"
    assert record["criteria"] == asdict(RULES)
    assert "checks" not in record  # 구형 공통값은 확인 근거로 승격하지 않는다.
    with pytest.raises(ValueError, match="중복"):
        p68.baseline(["1", "1"])
    with pytest.raises(ValueError, match="기간"):
        p68.register(config, settings, [date(2025, 10, 2)])
    with pytest.raises(ValueError, match="조건"):
        p68.register(config, dict(settings, budget=2000), [])
    meta["preset"] = "E"
    with pytest.raises(ValueError, match="검증 기록"):
        p68.baseline(["1", "2"])
    with pytest.raises(ValueError):
        replace(RULES, min_count=0)


def evaluate(
    failures=38, points=1100, seconds=10, worst=1, resolved=900, checks=CHECKS, base=40
):
    pair = {
        "rental": {
            "count": 1000,
            "coverage": 1,
            "baseline_rate": base / 1000,
            "candidate_rate": failures / 1000,
            "change_pp": (failures - base) / 10,
        },
        "return": {"count": 900, "coverage": 0.9, "change_pp": 0.1},
        "abandonment": {"candidate_rate": 0.01, "baseline_rate": 0.01},
        "worst_center": {"change_pp": worst},
        "counts": {"resolved_rentals": resolved, "rental_original": 1000},
    }
    metrics = {
        k: {
            "approved_points": p,
            "distance_m": 1000,
            "requests": {"seconds_per_request": s, "application_rate": 0.6},
        }
        for k, p, s in (("D", 1000, 0), ("F", points, seconds))
    }
    row = {
        "data_coverage": 0.9,
        "forecast_ready": True,
        "totals": metrics,
        "requests": {k: v["requests"] for k, v in metrics.items()},
    }
    return p68.judge(
        {"matched": {"F-D": pair}, "metrics": metrics}, [row], "F", RULES, checks
    )


def test_p68_service_efficiency_and_guardrails():
    assert evaluate()["A"] and not evaluate()["B"]
    assert evaluate()["points_delta"] == 100 and evaluate()["km_delta"] == 0
    assert evaluate(failures=41, points=900)["B"]
    for change in (
        {"seconds": 11},
        {"worst": 1.1},
        {"points": 1101},
        {"checks": dict(CHECKS, no_leakage=False)},
    ):
        assert evaluate(**change)["verdict"] == "미통과"
    assert evaluate(resolved=799)["verdict"] == "보류"
    assert evaluate(failures=0, base=0, points=1000)["verdict"] == "보류"


def test_p68_checks_bind_policy_and_exact_phase_before_trial(tmp_path):
    path = tmp_path / "checks.json"
    conditions = {
        "model": "model-id",
        "code_sha256": "version",
        "purpose": "main",
        "budget": 1000,
    }
    registration = {"baseline": {"conditions": conditions}}
    records = {
        7: {"E": {"run_id": "e1", "steps": 144, "sha256": {"policy.pt": "weights"}}}
    }
    kwargs = {"days": [AT.date()], "seeds": [11, 10], "records": records}
    spec = {
        **conditions,
        "phase": "validation",
        "validation_id": None,
        "dates": [AT.date().isoformat()],
        "citizen_seeds": [10, 11],
        "candidates": {
            "G": {
                "reference": "audit-1",
                "policies": {
                    "7": {"run_id": "e1", "steps": 144, "policy_sha256": "weights"}
                },
                "checks": CHECKS,
            }
        },
    }

    spec["monthly_budget"] = spec.pop("budget")

    def read(data, trial=None):
        path.write_text(json.dumps(data))
        return p68.read_checks(path, registration, validation_id=trial, **kwargs)

    assert read(spec) == spec
    with pytest.raises(ValueError, match="실행 범위"):
        read(spec, "trial")
    final = dict(spec, phase="final", validation_id="trial")
    assert read(final, "trial") == final
    for change in (
        {"validation_id": "wrong"},
        {"monthly_budget": 500},
        {"purpose": "development"},
        {"dates": []},
        {"citizen_seeds": [10]},
        {"model": "other"},
        {"code_sha256": "old"},
    ):
        with pytest.raises(ValueError, match="실행 범위"):
            read({**final, **change}, "trial")
    candidate = spec["candidates"]["G"]
    for change in (
        {"policies": {}},
        {"reference": " "},
        {"checks": dict(CHECKS, legal_actions=1)},
    ):
        with pytest.raises(ValueError, match="P68"):
            read(dict(spec, candidates={"G": {**candidate, **change}}))
    records[7]["E"]["sha256"]["policy.pt"] = "different"
    with pytest.raises(ValueError, match="정책 판본"):
        read(spec)
