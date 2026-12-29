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

        def __call__(self, day, *, usage):
            assert day == DAY
            assert usage == "training"
            assert self.frozen_manifests == {month.name: raw}
            return "pinned"

    monkeypatch.setattr(
        rl_training, "prediction_models", lambda *args: ({}, {MODEL: tmp_path})
    )
    monkeypatch.setattr(supervised, "ModelCSource", lambda *a, **k: Source())
    monkeypatch.setattr(
        rl_training,
        "_inputs",
        lambda drive, days, report, region, inputs, store, audit, source: source(
            days[0], usage="training"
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
def test_feature_period_checked_before_day_usage(
    phase, future, tmp_path, monkeypatch, validation_calendar
):
    monkeypatch.chdir(tmp_path)
    area = regions.get_region("daejeon")
    if phase == "validation":
        validation_calendar(area.id, DAY)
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


@pytest.mark.parametrize("phase", ["validation", "training"])
@pytest.mark.parametrize("change", ["append", "evidence", "checksum"])
def test_feature_copy_before_usage(phase, change, tmp_path, monkeypatch, monthly_model):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from ai_backend.features import target_bundle, unified

    monkeypatch.chdir(tmp_path)
    area = regions.get_region("daejeon")
    schema = {
        "version": 2,
        "region": area.id,
        "identity": False,
        "max_minutes": 120,
        "groups": {"stations": ["station_no", "prediction_at_kst"]},
        "fields": [["station_no", "VARCHAR"], ["prediction_at_kst", "TIMESTAMP"]],
    }
    model = replace(
        monthly_model,
        profile=unified.profile_name(schema, 1),
        manifest={"region": area.id, "max_minutes": 120},
    )
    datasets = area.inputs().datasets(tmp_path)
    folder = model.horizon.dataset_root(datasets) / model.profile / "2025-08"
    folder.mkdir(parents=True)
    features = folder / "features.parquet"
    table = pa.table(
        {
            "station_no": ["ST0002"],
            "prediction_at_kst": pa.array([0], type=pa.timestamp("us")),
        }
    )
    pq.write_table(table, features)
    ready = {
        "ready": True,
        "sha256": "recorded",
        "target_rows": 1,
        "rules": {},
        "sources": [],
    }
    info = {
        "month": folder.name,
        "max_minutes": 120,
        "region": area.id,
        "revision": 1,
        "schema_id": unified.digest(schema),
        "unified_schema": schema,
        "feature_groups": [],
        "custom_features": {},
        "missing_optional_groups": [],
        "quality_sha256": "old",
        "dataset_id": "test",
        "feature_id": supervised.digest(features),
        "available_policies": ["A"],
        "target_files": {
            target_bundle.RECORDED: ready,
            target_bundle.ESTIMATED: {"ready": False, "reason": "pending"},
        },
    }
    manifest = folder / "manifest.json"
    manifest.write_bytes(json.dumps(info).encode())
    monkeypatch.setattr(type(model), "identity", MODEL)
    monkeypatch.setattr(supervised, "read_model_run", lambda *args: model)
    monkeypatch.setattr(supervised, "snapshot_model", lambda *args: model)
    monkeypatch.setattr(supervised, "restore_lightgbm", lambda *args: None)
    monkeypatch.setattr(Preflight, "model", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        rl_training, "prediction_models", lambda *args: ({}, {model.identity: tmp_path})
    )
    original = supervised.copyfile

    def publish_then_copy(src, dst):
        info["target_files"][target_bundle.ESTIMATED] = {**ready, "sha256": "estimated"}
        info.update(available_policies=["A", "B", "C"], quality_sha256="new")
        if change == "evidence":
            info["period_evidence"] = {str(DAY): []}
        if change == "checksum":
            pq.write_table(table.set_column(0, "station_no", pa.array(["ST0003"])), src)
        manifest.write_bytes(json.dumps(info).encode())
        return original(src, dst)

    def first_read(*args, **kwargs):
        assert holdout._usage(holdout._claims(area.id)) == {str(DAY): [phase]}
        raise RuntimeError("첫 예측")

    monkeypatch.setattr(supervised, "copyfile", publish_then_copy)
    monkeypatch.setattr(supervised, "DynamicForecast", first_read)
    error = {"append": "첫 예측", "evidence": "명세가 변경", "checksum": "체크섬"}
    with pytest.raises(
        RuntimeError if change == "append" else ValueError, match=error[change]
    ):
        if phase == "validation":
            settings = validation.Settings("C", DAY, "model-c", 10, region=area.id)
            validation.validate_day(
                tmp_path, settings, model=(tmp_path, model.identity)
            )
        else:
            req = RunRequest(
                "test", "E", DAY, DAY, 42, 10, region=area.id, model_id=model.identity
            )
            with Preflight(area, req.days, phase, req.purpose, req.run_id) as audit:
                rl_training._prepare(
                    tmp_path, req, lambda **kw: None, area, area.inputs(), None, audit
                )
    if change != "append":
        assert holdout._usage(holdout._claims(area.id)) == {}


def test_estimate_only_allows_first_publication():
    legacy = {"manifest_sha256": "old", "average_sha256": "average"}
    pending = {**legacy, "estimate_ready": False, "recorded_manifest_sha256": "same"}
    ready = {**pending, "manifest_sha256": "new", "estimate_ready": True}
    assert supervised.same_month_version(legacy, pending)
    assert not supervised.same_month_version(legacy, ready)
    assert not supervised.same_month_version(ready, pending)
    assert not supervised.same_month_version(
        ready, {**ready, "manifest_sha256": "replaced"}
    )
    assert not supervised.same_month_version(
        pending, {**ready, "average_sha256": "other"}
    )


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
