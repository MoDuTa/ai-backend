"""서울 보상 진단의 경계 사례."""

from types import SimpleNamespace as Item

import pytest

from ai_backend.rebalancing.contracts import Mileage, StationAction, TruckIntervention
from ai_backend.rebalancing.evaluation.seoul_rewards import SeoulRewardAudit, shares


def test_offers_ignore_withheld():
    stations = {
        k: Item(center_id="1", capacity=10, inventory=v)
        for k, v in zip("abcd", [0, 20, 3, 0], strict=True)
    }
    decision = Item(
        observation=Item(snapshot=Item(by_station=stations)),
        actions={
            "a": StationAction(Mileage.RENTAL_100),
            "b": StationAction(Mileage.RETURN_200),
            "c": StationAction(Mileage.NONE),
            "d": StationAction(Mileage.NONE, TruckIntervention.NONE),
        },
    )
    audit = SeoulRewardAudit()
    from dataclasses import asdict

    from ai_backend.rebalancing.engine.rewards import RewardTerms

    audit.decisions(Item(decision=decision, independent=Item(offers={"a", "b", "c"})))
    report = audit.summary(
        {
            "by_center": [
                {"center_id": "1", "failures": 1},
                {"center_id": "2", "failures": 0},
            ],
            "seoul": asdict(RewardTerms(failures=1)),
            "weights": {"failures": 1},
        }
    )
    assert report["actions"]["no_offer_rate"] == pytest.approx(1 / 3)
    assert report["actions"]["opposite_offers"] == 2
    assert report["actions"]["truck_actions"]["0"] == 1
    assert report["centers"][1]["no_offer_rate"] is None
    assert shares({"x": 0}, {"x": 1}) == {"x": None}


def test_reward_replays_do_not_change_terms_or_weights():
    from dataclasses import asdict

    from ai_backend.rebalancing.engine.rewards import REWARD_WEIGHTS, RewardTerms
    from ai_backend.rebalancing.evaluation.seoul_rewards import crossing, rescore

    baseline = asdict(RewardTerms(failures=10))
    terms = asdict(RewardTerms(failures=9, approved_points=100000))
    scores = rescore(terms)
    assert len(scores) == 9 and scores["W0-B"] == -10
    assert scores["W4"] == -29 and scores["cost_B"] == -11
    assert crossing(baseline, terms) == pytest.approx(1e-5)
    assert crossing(baseline, baseline) is None
    assert crossing(baseline, dict(terms, failures=11)) is None
    assert (
        terms["approved_points"] == 100000
        and REWARD_WEIGHTS["approved_points"] == 0.0002
    )
    with pytest.raises(ValueError):
        rescore(dict(terms, distance_km=float("nan")))


def test_interval_severity_and_retry_are_separate():
    from dataclasses import asdict
    from datetime import datetime, timedelta

    from ai_backend.rebalancing.engine.events import Outcome
    from ai_backend.rebalancing.engine.rewards import RewardTerms

    start = datetime(2025, 1, 1)
    s = Item(station_no="a", capacity=10, operating=True, inventory=20)
    actual = Item(at=start, stations=[s], by_station={"a": s})

    def change(m, before, after):
        return Item(
            at=start + timedelta(minutes=m),
            station_no="a",
            outcome=Outcome.APPLIED,
            before=before,
            after=after,
        )

    audit = SeoulRewardAudit()
    audit.inventory(
        actual,
        start + timedelta(minutes=10),
        [change(2, 20, 30), change(5, 30, 40), change(9, 40, 19)],
    )
    terms = RewardTerms(excess_minutes=9, retry_minutes=3)
    d = audit.sensitivity(asdict(terms))
    assert [d[f"above_{k}00_minutes"] for k in (2, 3, 4)] == [9, 7, 4]
    assert d["excess_bike_minutes"] == 110
    assert d["with_severity"] == pytest.approx(terms.score() - 0.0055)
    assert d["with_retry"] == pytest.approx(terms.score() - 0.03)


def _batch():
    from dataclasses import asdict

    from test_independent_metrics import CRITERIA, _period

    rows, expected = _period("seoul")
    for row in rows:
        row["condition"] = "baseline"
        # 둘째 주는 반대 방향의 운행이 출근 피크에 성공한 경우다.
        if row["day"] >= expected[7][0]:
            centers = row["by_center"]
            centers["1"], centers["2"] = centers["2"], centers["1"]
            row["peak"] = centers["1"].copy()
            row["peak"]["return_attempts"] = 1
        if row["policy"] == "E0-A":
            row["approved_points"] = 0
    return {
        "rows": rows,
        "criteria": asdict(CRITERIA),
        "phase": "validation",
        "region": "seoul",
        "seed": expected[0][1],
    }


def test_noop_cannot_claim_service_improvement_over_b():
    from ai_backend.rebalancing.evaluation.seoul_policy_report import comparisons

    pairs = comparisons(_batch())
    b, c = [p for p in pairs if p["policy"] == "E0-A"]
    assert b["incremental_effect"] == "추가 효과 미확인"
    assert c["improved_metrics"] == ["approved_points"]
    assert c["points_per_avoided_rental_failures"] is None
    assert c["points_per_saved_km"] is None


def test_incremental_points_need_positive_gains_and_settlement():
    from test_independent_metrics import CRITERIA

    from ai_backend.rebalancing.evaluation.seoul_policy_report import efficiency

    base = {
        "rental_failures": 100,
        "return_failures": 3,
        "abandonments": 8,
        "distance_m": 10000,
        "approved_points": 0,
    }
    other = dict(
        base,
        rental_failures=95,
        return_failures=4,
        abandonments=6,
        distance_m=8000,
        approved_points=600,
    )
    pair = {"km_saved": 2, "approved_delta": 600, "screen": "허용 범위"}
    result = efficiency(base, other, pair, CRITERIA)
    assert result["points_per_avoided_rental_failures"] == 120
    assert (
        result["points_per_avoided_abandonments"]
        == result["points_per_saved_km"]
        == 300
    )
    assert result["points_per_avoided_return_failures"] is None
    assert (
        efficiency(base, other, dict(pair, screen="보류"), CRITERIA)[
            "points_per_saved_km"
        ]
        is None
    )


def test_evaluation_seed_scope():
    from ai_backend.rebalancing.evaluation.independent_comparison import (
        _evaluation_seed,
    )

    assert _evaluation_seed("seoul", "main", 7, None) == 7
    assert _evaluation_seed("seoul", "development", 7, 0) == 0
    for region, purpose, seed in (
        ("seoul", "main", 8),
        ("daejeon", "development", 8),
        ("seoul", "development", True),
    ):
        with pytest.raises(ValueError):
            _evaluation_seed(region, purpose, 7, seed)


def _evaluation_batch(seed):
    batch = _batch()
    batch.update(
        batch_id=str(seed),
        model_id="m",
        seed=seed,
        evaluation_seed=seed,
        training_seed=17,
    )
    for row in batch["rows"]:
        row.update(seed=seed, replay_id=f"{seed}/{row['day']}")
    return batch


def test_frozen_policy_dispersion(monkeypatch):
    from ai_backend.rebalancing.evaluation import seoul_policy_report as diag

    monkeypatch.setattr(
        diag,
        "read_manifest",
        lambda key, region: {
            "signature": {
                "citizen_seed": int(key.split("/")[0]),
                "trips_sha256": "same",
                "carry_in_sha256": "same",
            }
        },
    )

    a, b = _evaluation_batch(1), _evaluation_batch(2)
    assert diag.spread([None, 1])["sample_sd"] is None
    report = diag.repeated([a, b])
    assert report["runs"][0]["training_seed"] == 17
    assert report["runs"][0]["pairs"][0]["daily_spread"]["rental_rate_pp"]["n"] == 14
    pair = report["by_evaluation_seed"][0]
    assert pair["centers"]["1"]["rental_rate_pp"]["sample_sd"] == 0
    assert pair["spread"]["approved_delta"]["n"] == 2
    with pytest.raises(ValueError, match="시드"):
        diag.repeated([a, a])
    b["fixed"] = {"plans": "different"}
    with pytest.raises(ValueError, match="조건"):
        diag.repeated([a, b])


@pytest.mark.parametrize(
    "changed_day, allowed",
    [("2025-01-13", False), ("2025-09-04", False), ("2025-09-05", True)],
)
def test_repeated_checks_initial_carry_each_week(monkeypatch, changed_day, allowed):
    from ai_backend.rebalancing.evaluation import seoul_policy_report as diag

    def manifest(key, region):
        seed, day = key.split("/")
        return {
            "signature": {
                "citizen_seed": int(seed),
                "trips_sha256": day,
                "carry_in_sha256": "changed" if key == f"202/{changed_day}" else "same",
            }
        }

    monkeypatch.setattr(diag, "read_manifest", manifest)
    batches = [_evaluation_batch(101), _evaluation_batch(202)]
    if allowed:
        assert len(diag.repeated(batches)["runs"]) == 2
    else:
        with pytest.raises(ValueError, match="입력 자료"):
            diag.repeated(batches)


def test_repeated_requires_initial_carry_digest(monkeypatch):
    from ai_backend.rebalancing.evaluation import seoul_policy_report as diag

    monkeypatch.setattr(diag, "read_manifest", lambda key, region: {"signature": {}})
    with pytest.raises(ValueError, match="이월 운행"):
        diag.repeated([_evaluation_batch(101), _evaluation_batch(202)])


def test_seoul_train_once_compare_twice(tmp_path, monkeypatch):
    """작은 서울 합성망에서 모델 동결, 검증·게시, 재조회와 재채점까지 확인한다."""
    import json
    import sys
    from threading import Event

    pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    from test_independent_training import fixture_inputs, read_latest, train_region

    from ai_backend.rebalancing.evaluation import independent_comparison as compare
    from ai_backend.rebalancing.evaluation import seoul_policy_report as diag
    from ai_backend.rebalancing.evaluation.seoul_rewards import replay_scores
    from ai_backend.rebalancing.regions import get_region

    monkeypatch.chdir(tmp_path)
    req = fixture_inputs(monkeypatch, tmp_path, "seoul")
    train_region(tmp_path, req, lambda **row: None, Event())
    saved = read_latest(get_region("seoul").run_path(req.run_id), region="seoul")
    days = compare.validation_days("seoul")[:2]
    for module in (compare, diag):
        monkeypatch.setattr(module, "validation_days", lambda region: days)
    keys = [
        compare.compare_independent(
            tmp_path,
            "seoul",
            req.run_id,
            req.steps,
            saved.checksum,
            purpose="development",
            evaluation_seed=seed,
        )
        for seed in (101, 202)
    ]
    batch = compare.read_batch("seoul", keys[0])
    assert batch["training_seed"] == req.seed and batch["evaluation_seed"] == 101
    scores = replay_scores(batch["rows"][0]["replay_id"])
    assert scores["W0"] == scores["W4"]
    monkeypatch.setattr(sys, "argv", ["diag", *keys, "--out", "check.json"])
    diag.main()
    result = json.loads((tmp_path / "check.json").read_text(encoding="utf-8"))
    assert [run["evaluation_seed"] for run in result["runs"]] == [101, 202]
    assert all(pair["held"] == 2 for pair in result["by_evaluation_seed"])
    with pytest.raises(FileExistsError):
        diag.main()


def test_seoul_fourteen_day_matrix_preserves_paired_denominators():
    from copy import deepcopy
    from dataclasses import asdict

    from test_independent_metrics import CRITERIA, _day, _expected_dates

    from ai_backend.rebalancing.evaluation.independent_metrics import (
        MATRIX_POLICIES,
        common_matrix,
    )
    from ai_backend.rebalancing.evaluation.seoul_policy_report import comparisons
    from ai_backend.rebalancing.resource_scenario import ResourceScenario

    scenario = ResourceScenario("seoul")
    samples = [_day(name, region="seoul", stock=3) for name in MATRIX_POLICIES]
    templates = list(common_matrix({scenario.label: samples}))
    rows = []
    for i, (day, seed) in enumerate(_expected_dates("seoul")):
        for template in templates:
            row = deepcopy(template)
            row.update(
                day=day, seed=seed, terminal=i % 7 == 6, operations_measured=True
            )
            rows.append(row)
    batch = {
        "region": "seoul",
        "phase": "validation",
        "criteria": asdict(CRITERIA),
        "seed": 1,
        "matrix": {scenario.label: asdict(scenario)},
        "rows": rows,
    }
    pairs = comparisons(batch)
    assert len(pairs) == 12
    assert all(p["movement_basis"] == "common" for p in pairs)
    assert any(p["base"] == "T0" and p["policy"] == "T+E0-A" for p in pairs)
    rows.pop()
    with pytest.raises(ValueError):
        comparisons(batch)
