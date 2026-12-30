"""학습일 전용 기준 보정과 Drive 재게시 경계."""

import json
from dataclasses import asdict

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
