"""지도학습 모델 선택과 정책 학습 입력의 판본·기간 검증."""

import json
from datetime import date
from types import SimpleNamespace

import pytest

from ai_backend.rebalancing import regions
from ai_backend.rebalancing.evaluation import supervised
from ai_backend.rebalancing.evaluation.preflight import Preflight
from ai_backend.ui import rl_training
from ai_backend.ui.rl_runs import RunRequest

DAY = date(2025, 8, 1)
MODEL = "model-" + "f" * 64


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_model_c_pinned_before_policy_training(region, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    req = RunRequest("test", "E", DAY, DAY, 42, 10, region=region, model_id=MODEL)
    area = regions.get_region(region)
    info = {
        "model": MODEL,
        "training_months": ["2025-01"],
        "validation_months": ["2025-07"],
        "tuning_months": [],
    }

    class Source:
        metadata = info

        def __call__(self, day):
            assert day == DAY
            return "pinned"

    monkeypatch.setattr(
        rl_training, "prediction_models", lambda *args: ({}, {MODEL: tmp_path})
    )
    monkeypatch.setattr(supervised, "ModelCSource", lambda *a, **k: Source())
    monkeypatch.setattr(
        rl_training,
        "_inputs",
        lambda drive, days, report, region, inputs, store, audit: inputs.load_average(
            drive, days[0]
        ),
    )

    def prepare():
        with Preflight(area, req.days, "training", req.purpose, req.run_id) as audit:
            return rl_training._prepare(
                tmp_path, req, lambda **kw: None, area, area.inputs(), None, audit
            )

    assert prepare() == "pinned"
    info["tuning_months"] = ["2025-08"]
    with pytest.raises(ValueError, match="튜닝"):
        prepare()
    reports = [
        json.loads(p.read_bytes()) for p in area.directory("preflight").glob("*.json")
    ]
    assert any(r.get("failure", {}).get("status") == "conflict" for r in reports)
    info["model"] = "another"
    with pytest.raises(ValueError, match="변경"):
        prepare()


def test_day_cache_roundtrip_and_release():
    from datetime import datetime, timedelta, timezone

    from ai_backend.rebalancing.contracts import NetworkSnapshot, StationState
    from ai_backend.rebalancing.day_cache import DayCache

    tomorrow = DAY + timedelta(days=1)
    with DayCache([DAY, tomorrow]) as cache:
        for day, key in ((DAY, "ST0002"), (tomorrow, "ST0003")):
            at = datetime.combine(
                day, datetime.min.time(), timezone(timedelta(hours=9))
            )
            snapshot = NetworkSnapshot(at, (StationState(key, None, 10, 5, True),))
            cache.add(day, SimpleNamespace(initial=snapshot), key)
        assert cache.layout.station_ids == ("ST0002", "ST0003")
        assert cache.size > 0
        assert cache.get(DAY) is cache.get(DAY)
        assert cache.get(tomorrow)[1] == "ST0003"
        assert cache.get(DAY)[0].initial.by_station["ST0002"].inventory == 5
    assert cache._file.closed and cache._value is None
    with DayCache([DAY]) as single:
        with pytest.raises(ValueError):
            single.get(DAY)
        assert single.size == 0


def test_digest_covers_late_slots():
    slots = [{} for _ in range(144)]
    first = supervised.DailyForecast(DAY, slots, {}).profiles_sha256
    slots[-1]["ST0002"] = SimpleNamespace(count=2)
    assert first != supervised.DailyForecast(DAY, slots, {}).profiles_sha256
