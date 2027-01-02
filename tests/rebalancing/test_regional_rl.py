"""대전 타슈를 가정한 합성 입력으로 지역 분리 경계를 확인한다."""

import json
from datetime import date, datetime, timedelta, timezone
from threading import Event

import pytest

from ai_backend.rebalancing import benchmark, regions
from ai_backend.rebalancing.adapters.base import CityDay
from ai_backend.rebalancing.contracts import (
    Demand,
    NetworkSnapshot,
    StationForecast,
    StationState,
    Usage,
)
from ai_backend.rebalancing.evaluation import holdout, recording, supervised, validation
from ai_backend.rebalancing.predictors import FixedDemandPredictor
from ai_backend.ui import rl_training
from ai_backend.ui.rl_runs import RunRequest, list_runs

DAY = date(2025, 2, 12)
CITY = "daejeon"


def test_catalog_or_existing_folder_does_not_enable_training(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "regions" / "other").mkdir(parents=True)
    assert not regions.supported("other")
    for key in ("other", "../seoul"):
        with pytest.raises(ValueError, match="지원하지 않는 지역"):
            RunRequest("same", "E", DAY, DAY, 1, 2, region=key)
        with pytest.raises(ValueError, match="지원하지 않는 지역"):
            validation.Settings("A", DAY, "average", 0, region=key)
    assert not (tmp_path / "data").exists()


def test_tashu_supports_mileage_with_matching_forecast_and_dispatch():
    area = regions.get_region(CITY)
    assert area.centers == 1 and area.mileage_only
    assert "재고 5대" in area.assumptions and "거치대 10개" in area.assumptions
    assert RunRequest("run", "E", DAY, DAY, 42, 10, region=CITY).region == CITY
    with pytest.raises(ValueError, match="정책 E"):
        RunRequest("run", "F", DAY, DAY, 42, 10, region=CITY)
    for key in "BCE":
        config = validation.Settings(key, DAY, "average", 10, region=CITY)
        assert config.label == key
    for kind, source, minutes in (
        ("F", "average", 10),
        ("E", "model-c", 5),
        ("C", "average", 5),
    ):
        with pytest.raises(ValueError):
            validation.Settings(kind, DAY, source, minutes, region=CITY)


@pytest.fixture
def city(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    start = datetime.combine(DAY, datetime.min.time(), timezone(timedelta(hours=9)))
    locations = {"ST001": (36.35, 127.38), "ST002": (36.351, 127.38)}
    stations = tuple(
        StationState(
            key,
            None,
            20,
            5,
            True,
            pending_delivery=0,
            pending_pickup=0,
            usage_history=(Usage(0, 0),) * 6,
        )
        for key in locations
    )

    def load_day(drive, day, cache):
        assert (drive, day) == (tmp_path, DAY)
        assert cache == tmp_path / "data/regions/daejeon/rebalancing_cache"
        return CityDay(
            "2025-02",
            NetworkSnapshot(start, stations),
            locations,
            (),
            (),
            frozenset(),
            {},
            {},
            0,
            (),
            {"ST001": "중구", "ST002": "서구"},
            region=CITY,
        )

    def load_average(drive, day):
        assert (drive, day) == (tmp_path, DAY)
        model = FixedDemandPredictor(StationForecast(*[Demand(0, 0)] * 3))
        model.profiles_sha256 = "test"
        return model

    adapter = regions.RegionalInputs(load_day, load_average, "test-average")
    region = regions.Region(CITY, "대전", "test-tashu", 1, lambda: adapter)
    monkeypatch.setitem(regions._REGIONS, CITY, region)
    return region


def test_experiment_reaches_vehicles_rewards_and_saved_comparison(city, tmp_path):
    from ai_backend.rebalancing.engine.rewards import RewardTerms
    from ai_backend.rebalancing.evaluation.replay_comparison import compare_replays
    from ai_backend.rebalancing.experiment_settings import Experiment

    exp = Experiment(trucks_per_center=2, speed_kmh=18, service_seconds=45, failures=9)
    assert RewardTerms(failures=2).score(weights=exp.weights) == -18

    def run(settings):
        return validation.validate_day(
            tmp_path,
            validation.Settings(
                "B", DAY, "average", 10, region=CITY, experiment=settings
            ),
        )

    key = run(exp)
    meta, report, _, _ = recording.read_replay(key, CITY)
    assert meta["signature"]["routes"]["routing"]["speed_kmh"] == 18
    assert meta["signature"]["routes"]["routing"]["emergency_percent"] == 400
    assert report["shifts"]["active_steps"] == 144
    assert report["shifts"]["schedule"]["name"] == "continuous-synthetic-v1"
    assert meta["experiment"]["service_seconds"] == 45
    assert report["trucks"] == 2
    with pytest.raises(ValueError, match="보상 가중치"):
        compare_replays(key, run(Experiment()), CITY)
    for invalid in [
        {"trucks_per_center": 0},
        {"speed_kmh": float("inf")},
        {"service_seconds": -1},
        {"failures": -1},
    ]:
        with pytest.raises(ValueError):
            Experiment(**invalid)


def test_local_day_and_replay_are_scoped(city, tmp_path):
    key = validation.validate_day(
        tmp_path,
        validation.Settings("A", DAY, "average", 0, region=CITY, intercept=None),
    )
    response = recording.read_manifest(key, CITY)["signature"]["citizen_response"]
    assert response["awareness"] == 0 and response["region"] == CITY
    assert not recording.saved_options()[0]
    assert list(recording.saved_options(CITY)[0]) == [key]
    meta = recording.read_manifest(key, CITY)
    assert meta["region"] == CITY and meta["forecast"]["version"] == "test-average"
    summary, budget = recording.read_diagnostics(key, CITY)
    assert len(summary["intervals"]) == 144
    assert summary["slots"] == 2 * 144
    assert sum(r["active"] for r in summary["by_center"].values()) == summary["active"]
    assert summary["slots"] == summary["active"] + sum(summary["inactive"].values())
    assert budget["closing_remaining"] == budget["opening_remaining"] <= budget["limit"]
    assert summary["intervals"][-1]["at"] == "23:50"
    payload = recording.replay(key, CITY)
    assert payload["region"] == CITY and len(payload["stations"]) == 2
    # 같은 ID 폴더를 다른 지역에 복사해도 목록·직접 조회 모두 거부한다.
    from shutil import copytree

    copytree(recording.root(CITY) / key, recording.root() / key)
    assert recording.saved_options() == ({}, 1)
    with pytest.raises(ValueError, match="지역이 다릅니다"):
        recording.replay(key)
    assert recording.replay(key, CITY) == payload
    with pytest.raises(ValueError, match="모델 C"):
        city.inputs().datasets(tmp_path)
    with pytest.raises(ValueError, match="정각 실측"):
        benchmark.benchmark(tmp_path, DAY, city.directory("cache"), region=CITY)


def test_legacy_results_and_holdout_locks_are_local_to_city(city):
    key = "a" * 32
    record = {"run_id": key, "schema": 1, "local_only": True}
    for region in ("seoul", CITY):
        folder = holdout.batches(region) / key
        folder.mkdir(parents=True)
        (folder / "summary.json").write_text(json.dumps(record), encoding="utf8")
    assert holdout.summary(key) == record
    with pytest.raises(ValueError, match="지역"):
        holdout.summary(key, CITY)
    record["region"] = CITY
    (holdout.batches(CITY) / key / "summary.json").write_text(
        json.dumps(record), encoding="utf8"
    )
    assert holdout.summary(key, CITY) == record
    city.directory("trials").mkdir()
    (city.directory("trials") / f"{DAY}.lock").touch()
    holdout.check_unused([DAY])
    with pytest.raises(ValueError, match="최종 시험"):
        holdout.check_unused([DAY], CITY)


@pytest.mark.parametrize(
    ("region", "other_region", "station"),
    [("seoul", "daejeon", "101"), ("daejeon", "seoul", "ST0100")],
)
def test_supervised_model_and_month_must_match_region(
    tmp_path, monkeypatch, monthly_model, region, other_region, station
):
    from dataclasses import replace

    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    from ai_backend.training.model_c_metrics import ScoringFeatures

    valid = replace(
        monthly_model,
        manifest={"region": region, "max_minutes": 120},
        validation_months=(),
    )
    weights = tmp_path / "test-weights.txt"
    weights.write_text("synthetic weight bytes", encoding="utf-8")
    valid = replace(valid, files=dict.fromkeys(valid.horizon.targets, weights))
    selected = replace(valid, manifest={**valid.manifest, "region": other_region})
    snapshots = []

    def snapshot(run, folder):
        copied = replace(run, folder=folder)
        snapshots.append(copied)
        return copied

    monkeypatch.setattr(supervised, "read_model_run", lambda *_: selected)
    monkeypatch.setattr(supervised, "snapshot_model", snapshot)

    def load():
        return supervised.ModelCSource(
            tmp_path, tmp_path, tmp_path, (DAY,), region=region
        )

    with pytest.raises(ValueError, match="지역"):
        load()
    selected = replace(valid, training_months=("2025-02",))
    with pytest.raises(supervised.PeriodConflict, match="지도학습에 사용한 월 이후"):
        load()
    assert not snapshots

    selected = valid
    model = load()
    assert model.model is snapshots[0]
    assert (model.metadata["region"], model.metadata["training_months"]) == (
        region,
        ("2025-01",),
    )
    month = valid.horizon.dataset_root(tmp_path) / valid.profile / "2025-02"
    month.mkdir(parents=True)
    manifest = {
        "region": region,
        "month": "2025-02",
        "max_minutes": 120,
        "dataset_id": "sample",
    }

    def write_manifest(**changes):
        (month / "manifest.json").write_text(
            json.dumps({**manifest, **changes}), encoding="utf8"
        )

    write_manifest(region=other_region)
    with pytest.raises(ValueError, match="지역"):
        model(DAY)
    write_manifest(month="2025-03")
    with pytest.raises(ValueError, match="기준월"):
        model(DAY)

    write_manifest()
    pq.write_table(
        pa.table(
            {"station_no": [station], "prediction_at_kst": [datetime(2025, 2, 12)]}
        ),
        month / "features.parquet",
    )
    scorer = ScoringFeatures(
        "x.station_no",
        "",
        1,
        lambda batch: {key: np.zeros(batch.num_rows) for key in valid.horizon.targets},
    )

    def restore(_db, model_snapshot, _threads):
        assert model_snapshot is snapshots[0]
        return scorer

    monkeypatch.setattr(supervised, "restore_lightgbm", restore)
    assert station in model(DAY).slots[0]


def test_daejeon_day_validation_accepts_an_earlier_registered_day(
    city, tmp_path, monkeypatch
):
    from dataclasses import replace

    from ai_backend.rebalancing.fieldops.dispatch_checkpoint import dispatch_record
    from ai_backend.rebalancing.fieldops.routing_settings import DispatchSettings

    pytest.importorskip("torch")
    pytest.importorskip("gymnasium")

    from ai_backend.rebalancing import date_split_sharing, policy_checkpoints
    from ai_backend.rebalancing.date_split import DateRole, DateSplit, SplitDay
    from ai_backend.rebalancing.policies import NoMileage
    from ai_backend.rebalancing.version import execution_version

    monkeypatch.setitem(regions._REGIONS, CITY, replace(city, mileage_only=True))
    later = DAY + timedelta(days=1)
    split = DateSplit(
        CITY,
        "v001",
        DAY,
        later,
        (SplitDay(DAY, DateRole.VALIDATION), SplitDay(later, DateRole.TRAIN)),
    )
    monkeypatch.setattr(date_split_sharing, "load_registered_split", lambda *_: split)
    date_split_sharing.publish_date_split(tmp_path, split)
    forecast = city.inputs().average_version
    choice = DispatchSettings("R10", "R2")
    training_days = {
        str(later): {
            "routes": {
                "routing": choice.routing.input_signature(),
                "cadence": "R2",
            }
        }
    }
    spec = {
        "policy": {"policy": "E"},
        "input_version": city.input_version,
        "mapping_version": city.mapping_version,
        "predictor_version": forecast,
        "execution": execution_version(CITY, "development", forecast, "E"),
        "code_sha256": "code",
        "date_split": split.identity(),
        "inputs": {"days": training_days},
        "dispatch": dispatch_record(training_days, choice),
    }
    monkeypatch.setattr(
        policy_checkpoints,
        "load_recorded_policy",
        lambda *args, **kw: (NoMileage(), {"spec": spec, "sha256": {"policy.pt": "p"}}),
    )
    day = validation.Settings("E", DAY, "average", 10, region=CITY)
    result = validation.validate_day(tmp_path, day, checkpoint=("example", 2, "p"))
    meta = recording.read_manifest(result, CITY)
    assert meta["policy"]["date_split"] == split.identity()
    assert meta["minutes"] == 30 and meta["dispatch"] == spec["dispatch"]
    assert "R10 · R2" in recording.saved_options(CITY)[0][result]
    assert recording.read_report(result, CITY)[1]["dispatch_rounds"]["scheduled"] == 48
    with pytest.raises(ValueError, match="기준 정책"):
        validation.validate_day(
            tmp_path,
            day,
            checkpoint=("example", 2, "p"),
            baseline_dispatch=DispatchSettings(),
        )
    rule = validation.validate_day(
        tmp_path,
        validation.Settings("C", DAY, "average", 10, region=CITY),
        baseline_dispatch=choice,
    )
    from ai_backend.rebalancing.evaluation.condition_comparison import replay_cases

    cases, skipped = replay_cases([rule, result], CITY)
    assert not skipped and cases[0]["date"] == DAY.isoformat()
    assert cases[0]["baseline"]["rental"] == cases[0]["candidate"]["rental"]
    with pytest.raises(ValueError, match="겹칩니다"):
        validation.validate_day(
            tmp_path,
            validation.Settings("E", later, "average", 10, region=CITY),
            checkpoint=("example", 2, "p"),
        )


def test_same_id_in_both_regions_does_not_mix_models(city, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    from shutil import copytree

    from ai_backend.rebalancing import date_split_sharing, mileage_training
    from ai_backend.rebalancing.date_split import DateRole, DateSplit, SplitDay
    from ai_backend.rebalancing.policy_checkpoints import load_policy

    split = DateSplit(CITY, "v001", DAY, DAY, (SplitDay(DAY, DateRole.TRAIN),))
    monkeypatch.setattr(date_split_sharing, "load_registered_split", lambda *_: split)
    date_split_sharing.publish_date_split(tmp_path, split)
    settings = mileage_training.PPOSettings(rollout_steps=2, batch_size=2, epochs=1)
    monkeypatch.setattr(mileage_training, "PPOSettings", lambda **kwargs: settings)
    request = RunRequest("same", "E", DAY, DAY, 42, 2, region=CITY)
    rl_training.train_region(tmp_path, request, lambda **kw: None, Event())
    [saved], errors = list_runs(CITY)
    assert not errors and saved.request(4).region == CITY
    assert saved.spec["date_split"] == split.identity()
    assert saved.spec["mapping_version"] == "mock-1-v1"
    assert set(load_policy("same", region=CITY).layout.station_ids) == {
        "ST001",
        "ST002",
    }
    assert list_runs() == ([], [])
    # 같은 이름으로 다른 지역에 잘못 복사한 모델은 목록과 추론에서 모두 거부한다.
    copytree(city.run_path("same"), regions.get_region("seoul").run_path("same"))
    assert not list_runs()[0] and list_runs()[1]
    with pytest.raises(ValueError, match="지역"):
        load_policy("same")
    rl_training.train_region(tmp_path, saved.request(4), lambda **kw: None, Event())
    assert list_runs(CITY)[0][0].steps == 4
