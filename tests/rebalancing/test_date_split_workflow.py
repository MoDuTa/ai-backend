"""지역별 날짜표 공유부터 정책 학습과 조건별 결과까지 한 번에 검사한다."""

import json
from dataclasses import replace
from datetime import date, datetime, time, timedelta
from hashlib import sha256
from shutil import copytree
from threading import Event

import pandas as pd
import pytest

from ai_backend.features.registry import CATALOG_SOURCES, HOLIDAY_FILES
from ai_backend.rebalancing.adapters.base import CityDay
from ai_backend.rebalancing.contracts import (
    Demand,
    NetworkSnapshot,
    StationForecast,
    StationState,
    Usage,
)
from ai_backend.rebalancing.date_split import DateRole, load_registered_split
from ai_backend.rebalancing.date_split_sharing import (
    publish_date_split,
    verify_registered_split,
)
from ai_backend.rebalancing.engine import Trip
from ai_backend.rebalancing.evaluation.condition_comparison import (
    condition_rows,
    replay_cases,
)
from ai_backend.rebalancing.evaluation.periods import KST, check_policy_evaluation
from ai_backend.rebalancing.evaluation.validation import Settings, validate_day
from ai_backend.rebalancing.predictors import FixedDemandPredictor
from ai_backend.rebalancing.regions import DAEJEON, SEOUL, RegionalInputs, get_region
from ai_backend.ui.rl_runs import RunRequest, read_latest
from ai_backend.ui.rl_training import train_region


def _inputs(region):
    stations = tuple(
        StationState(str(i), None, 10, 5, True, usage_history=(Usage(0, 0),) * 6)
        for i in range(1, 7)
    )
    locations = {s.station_no: (36.5, 127 + i / 10) for i, s in enumerate(stations)}

    def load_day(_drive, day, _cache):
        start = datetime.combine(day, time(), KST)
        trips = (
            Trip(
                "ride", start + timedelta(hours=8), start + timedelta(hours=9), "1", "2"
            ),
        )
        return CityDay(
            day.strftime("%Y-%m"),
            NetworkSnapshot(start, stations),
            locations,
            trips,
            (),
            frozenset(),
            {},
            {},
            0,
            (),
            region=region,
        )

    def load_average(_drive, _day):
        zero = Demand(0, 0)
        predictor = FixedDemandPredictor(StationForecast(zero, zero, zero))
        predictor.profiles_sha256 = "fixture"
        return predictor

    return RegionalInputs(load_day, load_average, "fixture-average")


def _write_conditions(drive, region, days):
    year = days[0].year
    path = drive / HOLIDAY_FILES.format(year=year)
    path.parent.mkdir(parents=True)
    body = {
        "totalCount": 1,
        "pageNo": 1,
        "numOfRows": 100,
        "items": {"item": [{"locdate": days[0].strftime("%Y%m%d"), "isHoliday": "Y"}]},
    }
    path.write_text(json.dumps({"response": {"body": body}}), encoding="utf-8")

    frame = pd.DataFrame(
        {
            "observed_at_kst": [
                datetime.combine(day, time(hour)) for day in days for hour in range(24)
            ],
            "nx": 60,
            "ny": 127,
            "precipitation_1h_mm": [1.0] + [0.0] * 47,
            "precipitation_type": [1] + [0] * 47,
        }
    )
    sources = CATALOG_SOURCES[region]
    path = drive / sources["weather"].pattern.replace("20??", "{year}").format(
        year=year
    )
    path.parent.mkdir(parents=True)
    if region == DAEJEON:
        frame.to_parquet(path, index=False)
        return
    frame["observed_at_kst"] = frame.observed_at_kst.dt.tz_localize(KST)
    frame.drop(columns="precipitation_type").to_csv(path, index=False)
    path = drive / sources["precipitation"].pattern.format(year=year)
    path.parent.mkdir(parents=True)
    frame.drop(columns="precipitation_1h_mm").to_csv(path, index=False)


def _check_changed_checkpoint(folder, request, run):
    manifest = folder / "manifest.json"
    complete = folder / "COMPLETE"
    original = manifest.read_bytes()
    marker = complete.read_bytes()
    changed = json.loads(original)
    changed["spec"]["date_split"]["version"] = "v002"
    data = json.dumps(changed, ensure_ascii=False).encode("utf-8")
    manifest.write_bytes(data)
    complete.write_text(sha256(data).hexdigest(), encoding="ascii")
    try:
        with pytest.raises(ValueError, match="체크포인트의 날짜표 판본"):
            run(request)
    finally:
        manifest.write_bytes(original)
        complete.write_bytes(marker)


@pytest.mark.parametrize(
    ("region", "rule", "policy", "validation_days", "training_days", "dry_type"),
    [
        (
            SEOUL,
            "D",
            "F",
            (date(2025, 3, 1), date(2025, 4, 14)),
            (date(2025, 3, 8), date(2025, 4, 21)),
            "weekday",
        ),
        (
            DAEJEON,
            "C",
            "E",
            (date(2026, 2, 16), date(2026, 7, 18)),
            (date(2026, 2, 23), date(2026, 7, 20)),
            "weekend",
        ),
    ],
)
def test_shared_calendar_training_validation_and_condition_comparison(
    tmp_path,
    monkeypatch,
    region,
    rule,
    policy,
    validation_days,
    training_days,
    dry_type,
):
    pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    from ai_backend.rebalancing import mileage_training, regions

    monkeypatch.chdir(tmp_path)
    publisher, worker = tmp_path / "publisher", tmp_path / "worker"
    publisher.mkdir()
    for city in (SEOUL, DAEJEON):
        publish_date_split(publisher, load_registered_split(city))
    copytree(publisher, worker)
    split = load_registered_split(region)
    assert verify_registered_split(worker, region).identity() == split.identity()
    _write_conditions(worker, region, validation_days)

    area = replace(get_region(region), inputs=lambda: _inputs(region))
    monkeypatch.setitem(regions._REGIONS, region, area)
    quick = mileage_training.PPOSettings(rollout_steps=2, batch_size=2, epochs=1)
    monkeypatch.setattr(mileage_training, "PPOSettings", lambda **_kwargs: quick)

    def run(request):
        train_region(worker, request, lambda **_values: None, Event())

    def request_for(days):
        return RunRequest(
            "workflow",
            policy,
            min(days),
            max(days),
            42,
            2,
            region=region,
            device="cpu",
            selected_days=days,
            split_id=split.identity()["split_id"],
        )

    protected = [validation_days[0], split.dates(DateRole.TEST)[0]]
    if region == SEOUL:
        protected.append(split.dates(DateRole.EXCLUDED)[0])
    for day in protected:
        with pytest.raises(ValueError, match="학습에 사용할 수 없습니다"):
            run(request_for((day,)))
    request = request_for(training_days)
    run(request)
    folder = area.run_path(request.run_id)
    saved = read_latest(folder, region=region)
    assert saved.spec["date_split"] == split.identity()
    assert saved.days == [str(day) for day in training_days]
    resume = saved.request(4, device="cpu")
    for day in protected:
        with pytest.raises(ValueError, match="학습에 사용할 수 없습니다"):
            run(replace(resume, first=day, last=day, selected_days=(day,)))
    with pytest.raises(ValueError, match="체크포인트의 학습일"):
        run(replace(resume, selected_days=training_days[:1]))
    _check_changed_checkpoint(folder / "step-000000002", resume, run)
    assert read_latest(folder, region=region).steps == 2
    run(resume)
    saved = read_latest(folder, region=region)
    assert saved.steps == 4 and resume.days == training_days

    with pytest.raises(ValueError, match="최종 시험일은 모든 학습일과 검증일 이후"):
        check_policy_evaluation(
            worker,
            region,
            saved.spec,
            validation_days=validation_days,
            test_days=validation_days[:1],
        )
    checkpoint = (saved.run_id, saved.steps, saved.checksum)
    with pytest.raises(ValueError, match="학습일과 검증일이 겹칩니다"):
        validate_day(
            worker,
            Settings(policy, training_days[0], "average", 10, region=region),
            checkpoint=checkpoint,
        )
    ids = []
    for day in validation_days:
        ids.append(
            validate_day(worker, Settings(rule, day, "average", 10, region=region))
        )
        ids.append(
            validate_day(
                worker,
                Settings(policy, day, "average", 10, region=region),
                checkpoint=checkpoint,
            )
        )
    cases, skipped = replay_cases(ids, region)
    rows = {row["condition"]: row for row in condition_rows(worker, region, cases)}
    assert len(cases) == 2 and not skipped
    for group in ("holiday", dry_type, "wet", "dry"):
        row = rows[group]
        assert (row["days"], row["pairs"]) == (1, 1)
        for side in ("baseline", "candidate"):
            assert row[side]["rental"] == row[side]["return"] == 1
    assert rows["weather_unknown"]["pairs"] == rows["calendar_unknown"]["pairs"] == 0
