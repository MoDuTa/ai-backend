"""지도학습 모델 선택과 정책 학습 입력의 판본·기간 검증."""

import json
from dataclasses import replace
from datetime import date, timedelta
from types import SimpleNamespace

import pytest

from ai_backend.rebalancing import regions
from ai_backend.rebalancing.evaluation import holdout, supervised, validation
from ai_backend.rebalancing.evaluation.periods import InsufficientInput, PeriodConflict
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

    month = tmp_path / DAY.strftime("%Y-%m")
    month.mkdir()
    raw = json.dumps(
        {"month": month.name, "max_minutes": 120, "region": region}
    ).encode()
    (month / "manifest.json").write_bytes(raw)

    class Source:
        metadata = info
        region = area
        source = tmp_path
        columns = ()
        frozen_manifests = None

        def __call__(self, day, *, require_current_manifest):
            assert day == DAY
            assert require_current_manifest
            assert self.frozen_manifests == {month.name: raw}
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


@pytest.mark.parametrize("phase", ["validation", "training"])
@pytest.mark.parametrize(
    "future", [False, True], ids=["missing-evidence", "future-evidence"]
)
def test_feature_period_checked_before_day_usage(phase, future, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    area = regions.get_region("daejeon")
    profile = tmp_path / "features-test" / "2025-08"
    profile.mkdir(parents=True)
    # 정책 학습은 둘째 날에 오류가 있어도 첫날을 읽기 전에 멈춘다.
    last = DAY + timedelta(days=1) if phase == "training" else DAY
    evidence = {}
    if phase == "training":
        at = f"{DAY}T00:00:00+09:00"
        evidence[str(DAY)] = [{"source": "sd", "event_time": at, "available_at": at}]
    if future:
        evidence[str(last)] = [{"source": "sd", "event_time": f"{last}T01:00:00+09:00"}]
    (profile / "manifest.json").write_text(
        json.dumps(
            {
                "month": "2025-08",
                "max_minutes": 120,
                "region": area.id,
                "dataset_id": "test",
                "period_evidence": evidence,
            }
        ),
        encoding="utf8",
    )

    def unexpected_read(*args, **kwargs):
        pytest.fail("사전 검사에 실패한 날짜의 입력 접근")

    inputs = regions.RegionalInputs(
        unexpected_read, unexpected_read, "average", training_sets=lambda drive: drive
    )
    area = replace(area, inputs=lambda: inputs)
    monkeypatch.setitem(regions._REGIONS, area.id, area)

    class Source:
        region = area
        source = profile.parent
        columns = ("sd_example",)
        frozen_manifests = None
        __call__ = unexpected_read

        def __init__(self):
            self.metadata = {"model": MODEL}

    monkeypatch.setattr(supervised, "ModelCSource", lambda *args, **kwargs: Source())
    monkeypatch.setattr(
        rl_training, "prediction_models", lambda *args: ({}, {MODEL: tmp_path})
    )
    # 모델의 기간 검사는 별도 테스트에서 확인한다.
    monkeypatch.setattr(Preflight, "model", lambda *args, **kwargs: None)
    failure = PeriodConflict if future else InsufficientInput
    with pytest.raises(failure, match=str(last)):
        if phase == "validation":
            settings = validation.Settings(
                "C", DAY, "model-c", 10, region=area.id, purpose="main"
            )
            validation.validate_day(tmp_path, settings, model=(tmp_path, MODEL))
        else:
            req = RunRequest(
                "test",
                "E",
                DAY,
                last,
                42,
                10,
                region=area.id,
                model_id=MODEL,
                purpose="main",
            )
            with Preflight(area, req.days, phase, req.purpose, req.run_id) as audit:
                rl_training._prepare(
                    tmp_path, req, lambda **kwargs: None, area, inputs, None, audit
                )
    assert holdout._usage(holdout._claims(area.id)) == {}
    (path,) = area.directory("preflight").glob("*.json")
    report = json.loads(path.read_bytes())
    dates = report["dates"]["2025-08"]
    assert list(dates["excluded"]) == [str(last)]
    assert dates["pending"] == ([str(DAY)] if phase == "training" else [])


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
