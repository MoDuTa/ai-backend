"""학습일 전용 기준 보정과 Drive 재게시 경계."""

import json
from dataclasses import asdict
from datetime import date

import pytest

from ai_backend.rebalancing.date_split import DateRole, load_registered_split
from ai_backend.rebalancing.evaluation import calibrate
from ai_backend.rebalancing.evaluation.p68 import Criteria


def samples(split):
    return [
        (
            {
                "date": str(day),
                "region": split.region,
                "seed": 42,
                "version": "criteria-c-v1",
                "split": split.identity(),
                "input_sha256": str(i),
                **(
                    {
                        "basis": {
                            "roster": "TRK-02",
                            "conflict": "I00",
                            "capacity_sha256": "a" * 64,
                            "dispatch": "T08/R1/fixed",
                        }
                    }
                    if split.calendar
                    else {}
                ),
            },
            {
                "terms": {
                    "approved_points": (i + 1) * 100,
                    "distance_km": 10.124 - i / 10,
                },
                "first_rental": {"attempts": 100},
                "budget": {"exhausted_at": "11:30" if i == 2 else None},
            },
        )
        for i, day in enumerate(calibrate.selected(split))
    ]


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_calibration_freezes_separate_maxima(region, tmp_path, monkeypatch):
    split = load_registered_split(region)
    days = calibrate.selected(split)
    assert len(set(days)) == 14
    assert {d.weekday() < 5 for d in days} == {True, False}
    assert set(days) <= set(split.dates(DateRole.TRAIN))
    report = calibrate.summarize(split, samples(split))
    assert report["criteria"] == asdict(
        Criteria(1000, 0.8, 0.9, 0.8, 10, 1, 1540, 11.1364)
    )
    assert sum(r["budget_exhausted"] for r in report["days"]) == 1
    monkeypatch.setattr(calibrate, "verify_registered_split", lambda *_: split)
    for _ in range(2):
        calibrate.publish(tmp_path, region, report)
    folder = tmp_path / "config/rebalancing" / region
    assert json.loads((folder / "criteria.json").read_bytes()) == report["criteria"]
    assert json.loads((folder / "criteria-c-v1.json").read_bytes()) == report
    (folder / "criteria.json").write_bytes(b"old")
    with pytest.raises(ValueError, match="기존"):
        calibrate.publish(tmp_path, region, report)
    assert (folder / "criteria.json").read_bytes() == b"old"


def test_distance_uses_decimal_threshold_in_both_judgments():
    split = load_registered_split("seoul")
    rows = samples(split)
    rows[0][1]["terms"]["distance_km"] = 116.4
    criteria = Criteria(**calibrate.summarize(split, rows)["criteria"])
    assert criteria.allows_distance(128040)
    assert not criteria.allows_distance(128041)
    fractional = Criteria(**calibrate.summarize(split, samples(split))["criteria"])
    assert fractional.allows_distance(11136)
    assert not fractional.allows_distance(11137)


@pytest.mark.parametrize("day,opening", [(1, 2900), (15, 1500), (29, 100)])
@pytest.mark.parametrize("closing", [0, 9, 10, 75, 100])
def test_elapsed_budget_evidence(day, opening, closing):
    when = date(2024, 2, day)
    budget = {
        "limit": 2900,
        "opening_remaining": opening,
        "closing_remaining": closing,
        "offer_unavailable_at": "10:00" if closing < 10 else None,
        "exhausted_at": "11:00" if closing == 0 else None,
    }
    result = calibrate.budget_evidence(when, budget)
    assert result["below_100_at_close"] == (closing < 100)
    assert bool(result["offer_unavailable_at"]) == (closing < 10)
    assert bool(result["exhausted_at"]) == (closing == 0)
    with pytest.raises(ValueError, match="기초 잔액"):
        calibrate.budget_evidence(when, dict(budget, opening_remaining=opening - 1))


def test_calibration_rejects_partial_mixed_or_absent_signal():
    split = load_registered_split("seoul")
    rows = samples(split)
    with pytest.raises(ValueError, match="14일"):
        calibrate.summarize(split, rows[:-1])
    for key, value in [
        ("region", "daejeon"),
        ("date", str(split.dates(DateRole.TEST)[0])),
        ("seed", 5),
        ("split", {}),
    ]:
        changed = [({**rows[0][0], key: value}, rows[0][1]), *rows[1:]]
        with pytest.raises(ValueError, match="진단 결과"):
            calibrate.summarize(split, changed)
    for _, row in rows:
        row["terms"]["distance_km"] = 0
    with pytest.raises(ValueError, match="주행"):
        calibrate.summarize(split, rows)


def test_daejeon_criteria_are_bound_to_registered_days(tmp_path):
    from ai_backend.rebalancing.date_split_sharing import publish_date_split

    split = load_registered_split("daejeon", "v002")
    for calendar in (load_registered_split("daejeon"), split):
        publish_date_split(tmp_path, calendar)
    days = calibrate.selected(split)
    assert len(days) == 14 and date(2026, 8, 31) not in days
    report = calibrate.summarize(split, samples(split))
    with pytest.raises(ValueError, match="날짜표"):
        calibrate.publish(tmp_path, split.region, report)
    calibrate.publish(tmp_path, split.region, report, split_version=split.version)
    folder = tmp_path / "config/rebalancing/daejeon"
    assert (folder / "v002/criteria.json").is_file() and not (
        folder / "criteria.json"
    ).exists()
    with pytest.raises(ValueError, match="상한"):
        calibrate.check_report(
            split,
            {**report, "criteria": {**report["criteria"], "max_points_per_day": 0}},
        )
    with pytest.raises(ValueError, match="편성"):
        calibrate.check_report(
            split,
            {
                **report,
                "days": [*report["days"][:-1], {**report["days"][-1], "basis": {}}],
            },
        )
    report["days"][-1]["day"] = "2026-08-31"
    with pytest.raises(ValueError, match="보정일"):
        calibrate.publish(tmp_path, split.region, report, split_version=split.version)
