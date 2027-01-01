"""하루 검증 결과는 입력 자료를 제거해도 같은 시각별 상태를 복구해야 한다."""

import gzip
import json
import os
from dataclasses import replace
from datetime import date, datetime, timedelta
from hashlib import sha256
from pathlib import Path

import pytest

from ai_backend.rebalancing.adapters.seoul import KST, SeoulDay
from ai_backend.rebalancing.contracts import (
    Demand,
    Mileage,
    NetworkSnapshot,
    StationAction,
    StationForecast,
    StationState,
)
from ai_backend.rebalancing.engine import Trip
from ai_backend.rebalancing.evaluation import recording, validation
from ai_backend.rebalancing.evaluation.scenarios import PRESETS
from ai_backend.rebalancing.evaluation.validation import Settings
from ai_backend.rebalancing.experiment_settings import Experiment
from ai_backend.rebalancing.fieldops.routing_settings import DispatchSettings
from ai_backend.rebalancing.predictors import FixedDemandPredictor

START = datetime(2025, 7, 2, tzinfo=KST)
DAY = START.date()


@pytest.fixture
def sample(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    stations = tuple(
        StationState(k, None, 20, None if k == "G" else 5, True) for k in "ABCDEFG"
    )
    trip = Trip(
        "today", START + timedelta(minutes=2), START + timedelta(minutes=8), "A", "B"
    )
    previous = Trip("previous", START - timedelta(minutes=5), trip.start, "C", "A")
    data = SeoulDay(
        "2025-06",
        NetworkSnapshot(START, stations),
        {k: (37.5, 127 + i / 100) for i, k in enumerate("ABCDEFG")},
        (trip,),
        (previous,),
        frozenset(),
        {"missing_inventory": ("G",)},
        {},
        0,
        (),
    )
    model = FixedDemandPredictor(StationForecast(*[Demand(0, 0)] * 3))
    model.profiles_sha256 = "profile-v1"
    monkeypatch.setattr(
        "ai_backend.rebalancing.adapters.seoul.load_seoul_day", lambda *_: data
    )
    monkeypatch.setattr(
        "ai_backend.rebalancing.adapters.seoul_average.load_seoul_average",
        lambda *_: model,
    )
    return tmp_path


@pytest.mark.parametrize(
    ("region", "preset", "predictor"),
    [("seoul", "D", "model-c"), ("daejeon", "C", "average"), ("seoul", "B", "average")],
)
@pytest.mark.parametrize("shared", [True, False])
def test_baseline_rejects_test_days_before_usage(
    tmp_path, monkeypatch, region, preset, predictor, shared
):
    from ai_backend.rebalancing.date_split import DateRole, load_registered_split
    from ai_backend.rebalancing.date_split_sharing import publish_date_split
    from ai_backend.rebalancing.evaluation import holdout
    from ai_backend.rebalancing.evaluation.periods import PeriodConflict

    monkeypatch.chdir(tmp_path)
    split = load_registered_split(region)
    day = split.dates(DateRole.TEST)[0]
    if shared:
        publish_date_split(tmp_path, split)
    settings = Settings(preset, day, predictor, 10, region=region)
    with pytest.raises(PeriodConflict, match=str(day)) as error:
        validation.validate_day(tmp_path, settings)
    assert error.value.days == (day,)
    assert not holdout._usage(holdout._claims(region))
    assert not list(recording.root(region).iterdir())


@pytest.mark.parametrize(("region", "kind"), [("seoul", "F"), ("daejeon", "E")])
@pytest.mark.parametrize("shared", [True, False])
def test_legacy_policy_protects_test_days_before_usage(
    tmp_path, monkeypatch, region, kind, shared
):
    from ai_backend.rebalancing.fieldops.routing_settings import RoutingSettings

    pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    from ai_backend.rebalancing import policy_checkpoints
    from ai_backend.rebalancing.date_split import DateRole, load_registered_split
    from ai_backend.rebalancing.date_split_sharing import publish_date_split
    from ai_backend.rebalancing.evaluation import holdout
    from ai_backend.rebalancing.evaluation.periods import PeriodConflict
    from ai_backend.rebalancing.regions import get_region

    monkeypatch.chdir(tmp_path)
    split = load_registered_split(region)
    if shared:
        publish_date_split(tmp_path, split)
    area = get_region(region)
    settings = Settings(
        kind, split.dates(DateRole.TEST)[0], "average", 10, region=region
    )
    checkpoint = ("legacy", 1, "checksum")
    record = {
        "sha256": {"policy.pt": checkpoint[2]},
        "spec": {
            "policy": {"policy": kind},
            "inputs": {
                "days": {
                    split.dates(DateRole.TRAIN)[0].isoformat(): {
                        "routes": {"routing": RoutingSettings().input_signature()}
                    }
                }
            },
            "input_version": area.input_version,
            "mapping_version": area.mapping_version,
            "predictor_version": area.inputs().average_version,
            "experiment": {"lead_minutes": settings.experiment.lead_minutes},
            "execution": {},
            "code_sha256": "legacy",
        },
    }
    monkeypatch.setattr(
        policy_checkpoints, "load_recorded_policy", lambda *a, **kw: (object(), record)
    )
    with pytest.raises(PeriodConflict, match=str(settings.day)) as error:
        validation.validate_day(tmp_path, settings, checkpoint=checkpoint)
    assert error.value.days == (settings.day,)
    assert not holdout._usage(holdout._claims(region))
    assert not list(recording.root(region).iterdir())

    # 구판은 공유 날짜표 게시 후에도 마지막 학습일 이후의 일반 날짜를 허용한다.
    later = replace(settings, day=split.dates(DateRole.TRAIN)[1])
    version = validation._policy(tmp_path, later, checkpoint)[1]
    assert "date_split" not in version
    assert version["training_dispatch"]["routing_preset"] == "R02"
    assert version["training_dispatch"]["cadence"] == "R1"


@pytest.mark.parametrize("kind", ["E", "F"])
def test_daily_validation_checks_effective_dispatch_before_running(
    sample, monkeypatch, kind
):
    from ai_backend.rebalancing.fieldops.dispatch_checkpoint import dispatch_record
    from ai_backend.rebalancing.policies import ForecastMileage

    choice = DispatchSettings("R10", "R2")
    routing = replace(choice.routing, speed_kmh=30, service_seconds=90)
    routes = {"routing": routing.input_signature(), "cadence": "R2"}
    trained = dispatch_record({"2025-01-02": {"routes": routes}}, choice)
    experiment = Experiment(speed_kmh=30, service_seconds=90)
    settings = Settings(kind, DAY, "average", 10, experiment=experiment)
    execution = validation.execution_version(
        settings.region,
        settings.purpose,
        validation.get_region(settings.region).inputs().average_version,
        kind,
    )
    monkeypatch.setattr(
        validation,
        "_policy",
        lambda *a, **kw: (
            ForecastMileage(),
            {"kind": kind, "training_dispatch": trained, "execution": execution},
        ),
    )
    with monkeypatch.context() as guard:
        guard.setattr(
            validation, "run_day", lambda *a, **kw: pytest.fail("운행 조건 불일치")
        )
        for changed in (
            replace(experiment, speed_kmh=20),
            replace(experiment, service_seconds=60),
        ):
            with pytest.raises(ValueError, match="실제 배차 조건"):
                validation.validate_day(sample, replace(settings, experiment=changed))
    assert not list(recording.root().iterdir())
    key = validation.validate_day(sample, settings)
    assert recording.read_manifest(key)["dispatch"] == trained


def test_midpoint_requires_ten_minute_dispatch(sample):
    with pytest.raises(ValueError, match="5분 중간 점검"):
        validation.validate_day(
            sample,
            Settings("C", DAY, "average", 5),
            baseline_dispatch=DispatchSettings("R06", "R5"),
        )


def _verify_dispatch_pair(keys):
    """같은 120분 주기여도 R4와 R5를 구분하고 배차 외의 입력은 고정한다."""
    signatures = []
    for cadence, key in zip(("R4", "R5"), keys, strict=True):
        meta, report, _, replay = recording.read_replay(key)
        assert meta["preset"] == "C" and meta["minutes"] == 120
        assert meta["dispatch"]["routing_preset"] == "R06"
        assert meta["dispatch"]["cadence"] == cadence
        assert f"R06 · {cadence} · 120분 배차" in replay["caption"]
        assert ("10분마다 긴급 점검" in replay["caption"]) == (cadence == "R5")
        assert report["steps"] == 144 and report["balance_error"] == 0
        assert report["shifts"]["active_steps"] == 90
        assert report["shifts"]["inactive_steps"] == 54
        rounds = report["dispatch_rounds"]
        assert rounds["scheduled"] == 8
        assert "정기 배차 8회" in replay["caption"]
        assert f"긴급 후보 {rounds.get('emergency', 0)}회" in replay["caption"]
        assert rounds.get("keep", 0) + rounds.get("emergency", 0) == 82
        if cadence == "R4":
            assert not rounds.get("emergency")
        signature = meta["signature"]
        routes = signature["routes"]
        assert routes["cadence"] == cadence
        assert routes["routing"]["candidate_limit"] == 144
        signatures.append(
            {
                **signature,
                "routes": {k: v for k, v in routes.items() if k != "cadence"},
            }
        )
    assert signatures[0] == signatures[1]


def _dispatch_pair(drive, settings):
    return [
        validation.validate_day(
            drive, settings, baseline_dispatch=DispatchSettings("R06", cadence)
        )
        for cadence in ("R4", "R5")
    ]


def test_daily_dispatch_pair_and_replay(sample):
    keys = _dispatch_pair(sample, Settings("C", DAY, "average", 10))
    _verify_dispatch_pair(keys)


def test_compare_legacy_split_only_matches_adaptive(sample):
    from copy import deepcopy

    from ai_backend.rebalancing.evaluation.replay_comparison import check_replay_inputs

    key = validation.validate_day(
        sample,
        Settings("C", DAY, "average", 10),
        baseline_dispatch=DispatchSettings("R02", "R1"),
    )
    current = recording.read_manifest(key)
    legacy = deepcopy(current)
    old_routing = legacy["signature"]["routes"]["routing"]
    assert old_routing.pop("split_mode") == "adaptive"
    legacy["dispatch"]["routing"].pop("split_mode")
    assert check_replay_inputs(legacy, current, strict=True) == []
    assert "split_mode" not in old_routing
    legacy["code_sha256"] = "previous"
    assert "계산 코드 판본이 다름" in check_replay_inputs(current, legacy)
    with pytest.raises(ValueError, match="코드 판본"):
        check_replay_inputs(legacy, current, strict=True)

    for field, value in (
        ("split_mode", "fixed"),
        ("speed_kmh", 12),
        ("service_seconds", 99),
        ("cadence", "R2"),
    ):
        changed = deepcopy(current)
        routes = changed["signature"]["routes"]
        target = routes if field == "cadence" else routes["routing"]
        target[field] = value
        for original in (legacy, current):
            with pytest.raises(ValueError, match="차량 조건"):
                check_replay_inputs(original, changed)


def test_replay_does_not_infer_rounds_from_legacy_cadence(sample, monkeypatch):
    def publish_legacy(stage, meta, report):
        del report["dispatch_rounds"]
        recording.publish(stage, meta, report)

    monkeypatch.setattr(validation, "publish", publish_legacy)
    key = validation.validate_day(sample, Settings("C", DAY, "average", 10))
    caption = recording.replay(key)["caption"]
    assert "배차 회차 미기록" in caption
    assert "정기 배차" not in caption and "긴급 후보" not in caption


def test_seoul_dispatch_pair_real_data():
    """명시적으로 지정한 Drive에서 검증일만 읽고 재생 결과는 로컬에 남긴다."""
    root = os.environ.get("MODUTA_SEOUL_DISPATCH_TEST_ROOT")
    if not root:
        pytest.skip(
            "서울 실자료 검증에는 MODUTA_SEOUL_DISPATCH_TEST_ROOT가 필요합니다."
        )
    from ai_backend.rebalancing.date_split import DateRole, load_registered_split

    day = date(2025, 1, 13)
    load_registered_split("seoul").require_days([day], DateRole.VALIDATION)
    settings = Settings(
        "C", day, "average", 10, seed=42, experiment=Experiment(lead_minutes=2)
    )
    keys = _dispatch_pair(Path(root).resolve(strict=True), settings)
    _verify_dispatch_pair(keys)
    for key in keys:
        meta, report = recording.read_report(key)
        assert report["lead_minutes"] == 2
        assert report["first_rental"]["attempts"] > 0
        if meta["dispatch"]["cadence"] == "R5":
            assert report["dispatch_rounds"].get("emergency", 0) > 0
        print(
            key,
            meta["dispatch"]["cadence"],
            report["dispatch_rounds"],
            report["first_rental"],
            report["reward"]["seoul"]["distance_km"],
        )


def test_baseline_requires_registered_validation_days(tmp_path):
    from ai_backend.rebalancing.date_split import DateRole, load_registered_split
    from ai_backend.rebalancing.date_split_sharing import publish_date_split
    from ai_backend.rebalancing.evaluation.periods import PeriodConflict

    split = load_registered_split("seoul")
    settings = Settings("D", split.dates(DateRole.TRAIN)[0], "average", 10)
    assert "date_split" not in validation._policy(tmp_path, settings, None)[1]
    with pytest.raises(FileNotFoundError):
        validation._policy(tmp_path, replace(settings, purpose="main"), None)
    folder = publish_date_split(tmp_path, split)
    with pytest.raises(PeriodConflict):
        validation._policy(tmp_path, settings, None)
    valid = replace(settings, day=split.dates(DateRole.VALIDATION)[0])
    assert (
        validation._policy(tmp_path, valid, None)[1]["date_split"] == split.identity()
    )
    (folder / "manifest.json").unlink()
    with pytest.raises(FileNotFoundError):
        validation._policy(tmp_path, valid, None)


def test_p68_reads_only_intact_d_validation_reports(sample, monkeypatch):
    from ai_backend.rebalancing import regions
    from ai_backend.rebalancing.evaluation import p68, supervised

    identity = "model-" + "a" * 64

    class Source:
        region = regions.get_region("seoul")
        columns = ()

        def __init__(self):
            self.frozen_manifests = {
                "2025-07": json.dumps(
                    {"month": "2025-07", "max_minutes": 120, "region": "seoul"}
                ).encode()
            }
            self.metadata = {
                "model": identity,
                "training_months": ["2025-01"],
                "validation_months": ["2025-03"],
                "tuning_months": [],
            }

        def __call__(self, day, *, usage):
            assert usage == "validation"
            predictor = FixedDemandPredictor(StationForecast(*[Demand(0, 0)] * 3))
            predictor.metadata = self.metadata
            return predictor

    monkeypatch.setattr(supervised, "ModelCSource", lambda *args, **kwargs: Source())
    ids = [
        validation.validate_day(
            sample,
            Settings("D", DAY, "model-c", 10, seed=seed),
            model=(sample, identity),
        )
        for seed in [101, 202]
    ]
    reference = p68.baseline(ids)
    assert reference["conditions"]["model"] == identity
    assert [r["seed"] for r in reference["rows"]] == [101, 202]
    path = recording.root() / ids[1] / "report.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="체크섬"):
        p68.baseline(ids)


def test_recorded_stock_order_and_offline_replay(sample, monkeypatch):
    first = validation.validate_day(sample, Settings("A", DAY, "average", 0))
    folder = recording.root() / first
    meta = recording.read_manifest(first)
    assert (
        meta["signature"]["trips_sha256"] and meta["forecast"]["sha256"] == "profile-v1"
    )
    assert meta["phase"] == "validation" and meta["local_only"]
    monkeypatch.setattr("ai_backend.rebalancing.adapters.seoul.load_seoul_day", None)
    with gzip.open(folder / "timeline.jsonl.gz", "rt", encoding="utf8") as stream:
        header = json.loads(stream.readline())
        rows = [json.loads(line) for line in stream]
    assert len(rows) == 144 and rows[-1]["until"] == 86400
    assert [e["kind"] for e in rows[0]["events"]] == ["RETURN", "RENTAL", "RETURN"]
    restored = recording.replay(first)
    assert "트럭 없음" in restored["caption"]
    assert (
        "배차 회차" not in restored["caption"]
        and "정기 배차" not in restored["caption"]
    )
    assert "반납 상한 100%" in restored["caption"]
    assert "자정 후 정산 0P" in restored["caption"]
    assert "거치대 초과 반납" in restored["caption"]
    assert restored["stations"][-1][4] is None and len(header["stations"]) == 7
    assert restored["changes"][0] == [[120, 6, "RETURN"], [120, 5, "RENTAL"]]
    assert restored["trips"] == [[-300, 120, 2, 0, "ride"], [120, 480, 0, 1, "ride"]]
    assert not restored["trucks"]
    assert restored == recording.replay(first)
    assert list(recording.saved_options()[0]) == [first]


@pytest.mark.parametrize(
    ("environment", "reward"),
    [("city-day-v7", "city-interval-v2"), ("city-day-v8", "city-interval-v3")],
)
def test_previous_reward_version_is_only_for_replay(environment, reward):
    from ai_backend.rebalancing.version import REWARD_VERSION, execution_version

    current = execution_version("seoul", "development", "average", "E")
    old = {
        **current,
        "environment_version": environment,
        "reward_version": reward,
        "observation_schema_version": "station-center-v3",
        "normalization_version": "training-calibration-v3",
        "mask_version": "active-target-v3",
    }
    assert recording._event_version(current, old) == old
    assert current["reward_version"] == REWARD_VERSION != old["reward_version"]
    assert recording._event_version(current, current) == current


def test_previous_policy_observation_is_replay_only(sample):
    from ai_backend.rebalancing.evaluation.replay_comparison import compare_replays
    from ai_backend.rebalancing.version import execution_version

    def policy_record(**overrides):
        key = validation.validate_day(sample, Settings("A", DAY, "average", 0))
        folder = recording.root() / key
        meta = recording.read_manifest(key)
        version = execution_version(
            "seoul", meta["purpose"], meta["forecast"]["version"], "E"
        )
        if "environment_version" in overrides:
            version.update(
                reward_version="city-interval-v1",
                observation_schema_version="station-center-v2",
                normalization_version="training-calibration-v2",
                mask_version="active-target-budget-v2",
            )
        version.update(overrides)
        meta["execution"] = version
        meta["policy"].update(kind="E", execution=version)
        raw = json.dumps(meta).encode()
        (folder / "manifest.json").write_bytes(raw)
        (folder / "COMPLETE").write_text(sha256(raw).hexdigest(), encoding="ascii")
        return key

    old_table = [["none", None], ["rental_100", None], ["return_100", None]]
    old = {
        "environment_version": "city-day-v2",
        "policy_version": "shared-mlp-v1",
        "action_schema_version": "mileage-100-v1",
        "mask_version": "active-target-budget-v1",
        "mileage_amount_options": [m for m, _ in old_table],
        "action_table_sha256": sha256(
            json.dumps(old_table, separators=(",", ":")).encode()
        ).hexdigest(),
    }
    previous_input = policy_record(
        environment_version="city-day-v9",
        reward_version="city-interval-v4",
        observation_schema_version="station-center-v3",
        normalization_version="training-calibration-v3",
        mask_version="active-target-v3",
    )
    assert "구판 사건 재생 전용" in recording.replay(previous_input)["caption"]
    previous_response = policy_record(environment_version="city-day-v3")
    assert "구판 사건 재생 전용" in recording.replay(previous_response)["caption"]
    previous_action = policy_record(**old)
    assert "구판 사건 재생 전용" in recording.replay(previous_action)["caption"]
    with pytest.raises(ValueError, match="행동 판본"):
        compare_replays(previous_action, previous_response)
    with pytest.raises(ValueError, match="재생 판본"):
        recording.read_manifest(policy_record(**{**old, "action_table_sha256": "bad"}))
    previous = policy_record(
        **{**old, "environment_version": "city-day-v1"},
        observation_schema_version="station-center-v1",
        normalization_version="training-calibration-v1",
    )
    assert recording.read_manifest(previous)["policy"]["kind"] == "E"
    with pytest.raises(ValueError, match="관측 판본"):
        compare_replays(previous, policy_record())
    with pytest.raises(ValueError, match="재생 판본"):
        recording.read_manifest(
            policy_record(observation_schema_version="station-center-v1")
        )


def test_versioned_replay_and_legacy_events_stay_separate(
    sample, monkeypatch, validation_calendar
):
    from ai_backend.rebalancing.engine import Opening
    from ai_backend.rebalancing.evaluation.replay_comparison import compare_replays
    from ai_backend.rebalancing.experiment_settings import Experiment

    settings = Settings("A", DAY, "average", 0)
    validation_calendar("seoul", DAY)
    key = validation.validate_day(sample, settings)
    with pytest.raises(ValueError, match="개발 전용"):
        validation.validate_day(sample, replace(settings, purpose="main"))

    def observed(data, *_):
        at = START - timedelta(minutes=2)
        return replace(
            data,
            opening=Opening(
                observed_at=at,
                received_at=at,
                stations=(StationState("A", "mock-1", 20, 3, True),),
                covered=frozenset({"A"}),
            ),
        )

    monkeypatch.setattr(
        "ai_backend.rebalancing.adapters.opening.with_opening", observed
    )
    other = validation.validate_day(
        sample, replace(settings, purpose="main", experiment=Experiment(lead_minutes=2))
    )
    with pytest.raises(ValueError, match="실행 용도"):
        compare_replays(key, other)
    folder = recording.root() / key
    meta = recording.read_manifest(key)
    assert meta["execution"]["purpose"] == "development"

    def rewrite():
        raw = json.dumps(meta).encode()
        (folder / "manifest.json").write_bytes(raw)
        (folder / "COMPLETE").write_text(sha256(raw).hexdigest(), encoding="ascii")

    meta["execution"]["environment_version"] = "unknown"
    rewrite()
    with pytest.raises(ValueError, match="판본"):
        recording.replay(key)
    meta["schema"] = 1
    rewrite()
    with pytest.raises(ValueError, match="구판"):
        recording.replay(key)
    del meta["purpose"], meta["execution"]
    rewrite()
    assert "구판 사건 재생 전용" in recording.replay(key)["caption"]
    assert recording.read_replay_day(key) == DAY.isoformat()
    meta["schema"] = 999
    rewrite()
    with pytest.raises(ValueError, match="재생 형식"):
        recording.replay(key)


def test_vehicle_positions_payments_and_distinct_runs(sample, monkeypatch):
    class Always:
        def decide(self, obs):
            return {"A": StationAction(Mileage.RENTAL_100)}

    monkeypatch.setattr(validation, "ForecastMileage", Always)
    settings = Settings("C", DAY, "average", 10)
    first = validation.validate_day(sample, settings)
    second = validation.validate_day(sample, replace(settings, budget=0))
    assert first != second
    assert recording.read_manifest(first)["scenario"] == "C"
    assert "사용자 설정" in recording.read_manifest(second)["scenario"]
    restored = recording.replay(first)
    assert len(restored["trucks"]) == 6
    for positions in restored["trucks"].values():
        assert positions[0][0] == 0 and positions[-1][0] == 86400
        assert positions == sorted(positions, key=lambda pos: pos[0])
    assert "당일 승인 100P" in restored["caption"]
    assert "잔액 870,868P" in restored["caption"]
    assert not recording.read_manifest(first)["signature"]["limits"]["show_available"]
    assert "당일 승인 0P" in recording.replay(second)["caption"]
    with gzip.open(
        recording.root() / first / "timeline.jsonl.gz", "rt", encoding="utf8"
    ) as stream:
        stream.readline()
        payment = json.loads(stream.readline())["payments"][0]
    assert payment["approved"] == 100 and "rider_id" not in payment


def test_partial_failure_and_tampering(sample, monkeypatch):
    settings = Settings("A", DAY, "average", 0)
    key = validation.validate_day(sample, settings)

    def fail(*args, **kwargs):
        raise RuntimeError("중단")

    monkeypatch.setattr(validation, "run_day", fail)
    with pytest.raises(RuntimeError, match="중단"):
        validation.validate_day(sample, settings)
    assert [p.name for p in recording.root().iterdir()] == [key]
    (recording.root() / key / "timeline.jsonl.gz").write_bytes(b"bad")
    with pytest.raises(ValueError, match="변경"):
        recording.replay(key)
    (recording.root() / key / "COMPLETE").unlink()
    assert recording.saved_options() == ({}, 1)
    with pytest.raises(ValueError):
        recording.replay("../outside")


def test_presets_policy_and_model_guards(sample):
    for name, (source, _, interval) in PRESETS.items():
        settings = Settings(name, DAY, source, interval)
        assert settings.label == name
        assert "사용자 설정" in replace(settings, intercept=-0.5).label
    with pytest.raises(ValueError, match="공동 정책"):
        Settings("F", DAY, "average", 5)
    with pytest.raises(ValueError, match="저장된 정책"):
        validation.validate_day(sample, Settings("G", DAY, "model-c", 5))
    with pytest.raises(ValueError, match="120분"):
        validation.validate_day(sample, Settings("D", DAY, "model-c", 10))
    assert not list(recording.root().iterdir())


def test_routing_comparison_shares_guard_and_does_not_publish(sample):
    from ai_backend.rebalancing.evaluation.routing_day import RoutingTrial, run_trial
    from ai_backend.rebalancing.fieldops.routing_settings import routing_settings

    cfg = Settings("C", DAY, "average", 10)
    a, b = (
        run_trial(sample, cfg, RoutingTrial(routing_settings(k)))
        for k in ("R02", "R03")
    )
    assert a["signature"] == b["signature"]
    assert a["config"]["full_ms"] != b["config"]["full_ms"]
    assert a["balance_error"] == 0 and a["requests"]["rental"]["original"] == 1
    assert recording.saved_options("seoul")[0] == {}
    with pytest.raises(ValueError, match="10분"):
        run_trial(
            sample, replace(cfg, minutes=0), RoutingTrial(routing_settings("R02"))
        )


def test_routing_job_resume_and_period_guard(sample):
    from threading import Event

    from ai_backend.rebalancing.evaluation.routing_comparison import (
        Comparison,
        compare,
        read_result,
        saved_runs,
    )
    from ai_backend.rebalancing.fieldops.routing_settings import routing_settings

    cfg = Settings("C", DAY, "average", 10)
    job = Comparison(
        cfg, DAY, {key: routing_settings(key) for key in ("R02", "R03")}, samples=0
    )
    assert job.count == 2 and job.search_budget() > 0
    with pytest.raises(ValueError, match="시험일"):
        replace(job, end=DAY.replace(month=11))
    stop = Event()

    def cancel_second(msg):
        if "R03" in msg:
            stop.set()

    result = compare(sample, job, stop=stop, progress=cancel_second)
    key = result["id"]
    assert key in saved_runs("seoul") and not saved_runs("daejeon")
    assert len(result["rows"]) == 1
    with pytest.raises(ValueError, match="조건"):
        compare(sample, replace(job, repeats=2), resume=key)
    compare(sample, job, resume=key)
    assert [r["strategy"] for r in read_result("seoul", key)["rows"]] == ["R02", "R03"]


def test_prior_execution_blocks_only_its_used_day(sample, monkeypatch):
    from ai_backend.rebalancing import version
    from ai_backend.rebalancing.evaluation import holdout

    key = validation.validate_day(sample, Settings("A", DAY, "average", 0))
    monkeypatch.setattr(version, "ENVIRONMENT_VERSION", "next-version")
    with pytest.raises(ValueError, match="판본"):
        recording.read_manifest(key)
    # 실행 판본이 바뀌어도 기존 재생일을 버리거나 다른 날짜의 시험을 막지 않는다.
    used = holdout.exclusion_reasons("seoul", ())
    assert "재생" in used[DAY.isoformat()]
    assert (DAY + timedelta(days=1)).isoformat() not in used
    assert DAY.isoformat() not in holdout.exclusion_reasons("daejeon", ())


@pytest.mark.parametrize(
    "field, value",
    [
        ("day", "2025-02-30"),
        ("day", "20250702"),
        ("schema", 999),
        ("region", "daejeon"),
        ("id", "invalid"),
        ("local_only", False),
    ],
)
def test_usage_scan_rejects_bad_replay_even_with_ledger(sample, field, value):
    from ai_backend.rebalancing.evaluation import holdout

    key = validation.validate_day(sample, Settings("A", DAY, "average", 0))
    folder = recording.root() / key
    meta = recording.read_manifest(key)
    meta[field] = value
    raw = json.dumps(meta).encode()
    (folder / "manifest.json").write_bytes(raw)
    with pytest.raises(ValueError, match="체크섬"):
        holdout.exclusion_reasons("seoul", ())
    (folder / "COMPLETE").write_text(sha256(raw).hexdigest(), encoding="ascii")
    with pytest.raises(ValueError):
        holdout.exclusion_reasons("seoul", ())


def test_v2_replay_day_remains_excluded_after_archival(sample):
    from ai_backend.rebalancing.evaluation import holdout

    key = validation.validate_day(sample, Settings("A", DAY, "average", 0))
    assert recording.read_manifest(key)["schema"] == 2
    day = DAY.isoformat()
    assert "재생" in holdout.exclusion_reasons("seoul", ())[day]
    # 구판 조회 범위에서 v2를 격리하더라도 사용일은 별도 원장에 남아야 한다.
    assert "validation" in holdout._usage(holdout._claims())[day]
    (recording.root() / key).rename(sample / "archive-v2")
    assert "validation" in holdout.exclusion_reasons("seoul", ())[day]
