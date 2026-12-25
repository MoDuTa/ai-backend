"""학습·검증 월의 마지막 표본, 초기 공급량과 독립 시험 제외 사유."""

import json
from datetime import datetime, timedelta

import pytest

from ai_backend.rebalancing.adapters.base import CityDay
from ai_backend.rebalancing.contracts import Demand, NetworkSnapshot, StationState
from ai_backend.rebalancing.engine import Trip
from ai_backend.rebalancing.evaluation import holdout
from ai_backend.rebalancing.evaluation.periods import (
    KST,
    InsufficientInput,
    PeriodConflict,
    check_evidence,
    check_model_period,
    check_target,
    feature_period,
)
from ai_backend.rebalancing.evaluation.preflight import Preflight, coverage
from ai_backend.rebalancing.predictors import HistoricalAveragePredictor
from ai_backend.rebalancing.regions import get_region

START = datetime(2025, 4, 1, tzinfo=KST)
DAY = START.date()


def test_midnight_transactions_inventory_and_shorter_horizons():
    last = START - timedelta(hours=2)
    check_target(last, START)
    with pytest.raises(PeriodConflict):
        check_target(last, START, inventory=True)
    later = last + timedelta(minutes=10)
    for minutes in (30, 60):
        check_target(later, START, minutes)
    with pytest.raises(PeriodConflict):
        check_target(later, START)


def test_only_estimates_needing_future_evidence_wait_28_days():
    actual = {"event_time": START.isoformat(), "available_at": START.isoformat()}
    check_evidence(actual, START)
    estimate = {"event_time": START.isoformat(), "quality_flag": "estimated_zero"}
    with pytest.raises(InsufficientInput):
        check_evidence(estimate, START)
    future = {**estimate, "estimation_method": "future_28d"}
    verified = START + timedelta(days=28)
    with pytest.raises(PeriodConflict):
        check_evidence(future, verified - timedelta(seconds=1))
    with pytest.raises(InsufficientInput):
        check_evidence(future, verified)
    check_evidence({**future, "available_at": verified.isoformat()}, verified)
    check_evidence({**estimate, **actual}, START)


def test_model_versions_and_cutoffs():
    model = {"training_months": ["2025-02"], "validation_months": ["2025-03"]}
    for field in ("refit_months", "feature_selection_months", "tuning_months"):
        with pytest.raises(PeriodConflict):
            check_model_period({**model, field: ["2025-04"]}, DAY, "정책")
    targets = [
        {
            "kind": "transactions",
            "minutes": 120,
            "prediction_at": (end - timedelta(hours=2)).isoformat(),
            "split_end": end.isoformat(),
        }
        for end in (START.replace(month=3), START)
    ]
    model["period_evidence"] = {"targets": targets, "available_at": START.isoformat()}
    assert check_model_period(model, DAY, "정책") == []
    targets[0]["include_estimated_zeros"] = True
    assert check_model_period(model, DAY, "정책") == ["추정 0건 근거"]
    targets[0]["estimated_zero"] = {
        "event_time": targets[0]["prediction_at"],
        "estimation_method": "future_28d",
    }
    with pytest.raises(PeriodConflict, match="확인 가능"):
        check_model_period(model, DAY, "정책")


@pytest.mark.parametrize("minute", [0, 510])
def test_observation_deadline_midnight_and_0830(minute):
    at = START + timedelta(minutes=minute)
    cutoff = at - timedelta(minutes=2)
    row = {
        "decision_at": at.isoformat(),
        "source": "weather",
        "event_time": (at - timedelta(hours=1)).isoformat(),
        "available_at": cutoff.isoformat(),
    }
    manifest = {"period_evidence": {str(DAY): [row]}}
    result = feature_period(manifest, DAY, ["temperature_c"], lead_minutes=2)
    assert result["checks"]["weather"] == 1 and result["missing"]
    row["available_at"] = (cutoff + timedelta(seconds=1)).isoformat()
    with pytest.raises(PeriodConflict, match="weather"):
        feature_period(manifest, DAY, ["temperature_c"], lead_minutes=2)


def test_profile_and_neighbor_versions():
    base = {"end_exclusive": str(DAY)}
    manifest = {"rental_profile": base, "usual_pf": base}
    columns = ["pf_avg_return_10min", "nd_sd_active_neighbors_10m", "od_x", "dc_x"]
    rows = [
        {
            "source": source,
            "event_time": START.isoformat(),
            "available_at": START.isoformat(),
        }
        for source in ("sd", "od", "dc")
    ]
    manifest["period_evidence"] = {str(DAY): rows}
    assert not feature_period(manifest, DAY, columns)["missing"]
    rows[2]["available_at"] = (START + timedelta(days=1)).isoformat()
    with pytest.raises(PeriodConflict, match="dc"):
        feature_period(manifest, DAY, columns)
    base["end_exclusive"] = "2025-04-02"
    with pytest.raises(PeriodConflict, match="이용량"):
        feature_period(manifest, DAY, columns)


def sample():
    initial = NetworkSnapshot(START, (StationState("A", None, 10, 5, True),))
    trip = Trip("1", START, START + timedelta(minutes=2), "A", "A")
    return CityDay("2025-03", initial, {}, (trip,), (), frozenset(), {}, {}, 0, ())


def test_regional_audit_preserves_failures_and_unread_dates(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    area = get_region("daejeon")
    data = sample()
    assert coverage(data, "daejeon")["measured"] is None
    days = [DAY, DAY + timedelta(days=1)]
    forecast = HistoricalAveragePredictor(
        DAY, [("A", DAY.isoweekday(), i, Demand(0, 0)) for i in range(6)]
    )
    audit = Preflight(area, days, "training", "main", "trial")
    with pytest.raises(InsufficientInput), audit:
        audit.begin(DAY)
        audit.inspect(data, average=forecast)
    report = json.loads(audit.path.read_bytes())
    rows = report["months"]["2025-04"]
    assert rows[str(DAY)]["status"] == "insufficient"
    assert rows[str(DAY)]["synthetic"]["trips"]["rate"] == 1
    assert rows[str(DAY)]["forecasts"]["average"]["through_60m"]["count"] == 1
    assert rows[str(days[1])]["status"] == "pending"
    assert not get_region("seoul").directory("preflight").exists()


def test_period_failure_before_loading_and_team_exclusions(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    area = get_region("seoul")
    audit = Preflight(area, [DAY], "training", "development", "trial")
    with pytest.raises(PeriodConflict), audit:
        audit.model({"training_months": ["2025-04"]}, DAY, "정책")
    assert json.loads(audit.path.read_bytes())["failure"]["status"] == "conflict"
    monkeypatch.setattr(holdout, "_ledgers", lambda region: [tmp_path])
    (tmp_path / "usage.json").write_text(json.dumps({str(DAY): ["training"]}))
    assert holdout.exclusion_reasons("seoul", [DAY]) == {
        str(DAY): ["training", "팀 제외일"]
    }


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_registered_validation_can_precede_a_later_training_day(tmp_path, region):
    from ai_backend.rebalancing.date_split import DateRole, load_registered_split
    from ai_backend.rebalancing.date_split_sharing import publish_date_split
    from ai_backend.rebalancing.evaluation.periods import check_policy_evaluation

    split = load_registered_split(region)
    publish_date_split(tmp_path, split)
    training = split.dates(DateRole.TRAIN)
    validation = split.dates(DateRole.VALIDATION)
    test = split.dates(DateRole.TEST)
    days = (validation[0], validation[-1])
    assert days[0].month != days[-1].month and days[0] < training[-1] < test[0]
    spec = {"inputs": {"days": [str(training[-1])]}, "date_split": split.identity()}
    assert (
        check_policy_evaluation(
            tmp_path, region, spec, validation_days=days, test_days=test[:1]
        )
        == split.identity()
    )

    audit = Preflight(get_region(region), days, "validation", "main", "dispersed")
    audit.policy(spec["inputs"]["days"], [42])
    with pytest.raises(PeriodConflict, match="겹칩니다"):
        audit.policy([str(days[0])], [42])
    with pytest.raises(PeriodConflict, match="겹칩니다"):
        check_policy_evaluation(tmp_path, region, spec, validation_days=(training[-1],))
    with pytest.raises(ValueError, match="검증에 사용할 수 없습니다"):
        check_policy_evaluation(tmp_path, region, spec, validation_days=test[:1])
    with pytest.raises(PeriodConflict, match="최종 시험일은 모든 학습일과 검증일 이후"):
        check_policy_evaluation(
            tmp_path, region, spec, validation_days=days, test_days=days[:1]
        )
    with pytest.raises(PeriodConflict, match="판본 또는 내용"):
        check_policy_evaluation(
            tmp_path,
            region,
            {**spec, "date_split": {**split.identity(), "split_id": "other"}},
            validation_days=days,
        )
