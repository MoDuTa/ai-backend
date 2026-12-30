"""A~G 입력 일치, 5분 중간 배차와 검증 판정 회귀 검사."""

import json
from collections import Counter
from dataclasses import asdict
from datetime import date, datetime, timedelta, timezone
from itertools import product
from types import SimpleNamespace

import duckdb
import pytest

from ai_backend.rebalancing import experiments
from ai_backend.rebalancing.adapters.seoul import SeoulDay
from ai_backend.rebalancing.contracts import (
    Demand,
    NetworkSnapshot,
    StationForecast,
    StationState,
)
from ai_backend.rebalancing.engine import MileageLimits, Trip
from ai_backend.rebalancing.evaluation import p68
from ai_backend.rebalancing.evaluation.comparison import compare, summarize_case
from ai_backend.rebalancing.evaluation.dispatch import mock_network
from ai_backend.rebalancing.evaluation.fleet import routed_engine
from ai_backend.rebalancing.evaluation.scenarios import run_cases
from ai_backend.rebalancing.evaluation.supervised import fixed_forecasts
from ai_backend.rebalancing.policies import NoMileage
from ai_backend.rebalancing.predictors import FixedDemandPredictor

AT = datetime(2025, 7, 2, tzinfo=timezone(timedelta(hours=9)))
ZERO = Demand(0, 0)


def city():
    stations = tuple(StationState(k, None, 20, 2, True) for k in "AB")
    trip = Trip("t", AT + timedelta(minutes=2), AT + timedelta(minutes=7), "A", "B")
    return SeoulDay(
        "2024-12",
        NetworkSnapshot(AT, stations),
        {"A": (37.5, 127), "B": (37.6, 127)},
        (trip,),
        (),
        frozenset(),
        {},
        {},
        0,
        (),
        {"A": "동", "B": "서"},
    )


def quiet():
    return FixedDemandPredictor(StationForecast(ZERO, ZERO, ZERO))


class Policy(NoMileage):
    decisions = 0

    def decide(self, observation):
        self.decisions += 1
        return super().decide(observation)


def test_seven_cases_share_state_and_reuse_e():
    e, f = Policy(), Policy()
    # 2대에서 1대가 남는 전망. 도착지의 반납에 100P를 지급한다.
    busy = FixedDemandPredictor(StationForecast(Demand(1, 0), ZERO, ZERO))
    case = run_cases(
        city(),
        quiet(),
        busy,
        e,
        f,
        seed=12,
        limits=MileageLimits(city_monthly=110),
        centers=2,
    )
    runs = case["scenarios"]
    assert list(runs) == list("ABCDEFG")
    assert e.decisions == 288 and f.decisions == 144
    assert [r["operations"]["dispatch_checks"] for r in runs.values()] == [
        0,
        90,
        90,
        90,
        90,
        90,
        180,
    ]
    for name in "BCDEFG":
        shifts = runs[name]["operations"]["shifts"]
        assert shifts["active_steps"] == 90 and shifts["inactive_steps"] == 54
        assert shifts["midpoint_checks"] == (90 if name == "G" else 0)
    assert all(r["balance_error"] == 0 for r in runs.values())
    assert len({s["trips_sha256"] for s in case["signatures"].values()}) == 1
    assert case["signatures"]["E"] == case["signatures"]["F"] == case["signatures"]["G"]
    assert runs["D"]["mileage"]["approved_points"] == 100
    assert runs["C"]["mileage"]["approved_points"] == 0
    row = summarize_case(case, 4)
    assert row["return_limit"] == "100%"
    assert row["totals"]["A"]["accepted_above_racks"] == 0
    assert row["totals"]["A"]["rental"] == 1
    report = compare([row], budget=110)
    assert report["metrics"]["D"]["requests"]["return"]["coverage"] == 1
    assert report["matched"]["F-D"]["rental"]["count"] == 1
    assert report["matched"]["F-D"]["by_center"]["mock-2"]["return"]["count"] == 1
    assert report["p68"]["F-D"]["verdict"] == "보류"
    checks = {"no_leakage": True, "legal_actions": True, "payment_integrity": True}
    criteria = asdict(p68.Criteria(1, 0.8, 0.8, 0.5, 10, 1, 1100, 2))
    # 구판 공통값을 포함한 등록 파일만으로는 검증·최종 시험 어느 쪽도 통과할 수 없다.
    registration = {"criteria": criteria, "checks": checks}
    legacy = compare([row], budget=110, registration=registration)
    assert all(v["verdict"] == "보류" for v in legacy["p68"].values())
    scoped = compare(
        [row],
        budget=110,
        registration=registration,
        evidence={"candidates": {"E": {"checks": checks}}},
    )
    assert "근거 없음" not in scoped["p68"]["E-D"].get("reason", "")
    assert "근거 없음" in scoped["p68"]["F-D"]["reason"]
    assert "근거 없음" in scoped["p68"]["G-D"]["reason"]
    assert scoped["decision"] == legacy["decision"] == report["decision"]
    assert runs["A"]["station_attempts"]["A"]["return_failure_rate"] is None
    assert runs["A"]["by_district"]["동"]["rental_failure_rate"] == 0
    assert runs["A"]["by_center"]["mock-2"]["return_failure_rate"] == 0
    assert case["differences"]["G-E"]["rental_retry_success_rate"] is None
    json.dumps(case, allow_nan=False)


@pytest.mark.parametrize("hour", [0, 7])
def test_midpoint_sees_first_half_only_and_keeps_one_history_slot(monkeypatch, hour):
    from dataclasses import replace

    data = city()
    delta = timedelta(hours=hour)
    data = replace(
        data,
        initial=replace(data.initial, at=AT + delta),
        trips=tuple(
            replace(t, start=t.start + delta, end=t.end + delta) for t in data.trips
        ),
    )
    routed = replace(data, initial=mock_network(data.initial, data.locations, 2))
    policy = Policy()
    engine, fleet = routed_engine(
        routed, quiet(), policy=policy, midpoint_dispatch=True
    )
    dispatch = fleet.dispatch
    observations = []

    def check(decision, **kwargs):
        observations.append(
            [s.inventory for s in decision.observation.snapshot.stations]
        )
        return dispatch(decision, **kwargs)

    monkeypatch.setattr(fleet, "dispatch", check)
    engine.step()
    assert observations == ([[2, 2], [1, 2]] if hour else [[2, 2]])
    assert [s.inventory for s in engine.snapshot.stations] == [1, 3]
    assert policy.decisions == 1
    assert [s.recent_10m.rentals for s in engine.snapshot.stations] == [1, 0]


def sample(day="a", training=7, seed=42, n=10):
    totals = {
        k: Counter(
            rental=n,
            return_failed=1,
            rental_failed=2,
            failures=3,
            approved_points=10,
            distance_m=123,
            score=-8,
        )
        for k in "ABCDEFG"
    }
    for counts in totals.values():
        counts["return"] = n
    totals["F"].update({"rental_failed": -1, "failures": -1})
    return {
        "date": day,
        "training_seed": training,
        "citizen_seed": seed,
        "totals": totals,
        "affected": 0,
        "forecast_ready": True,
    }


def test_weighted_seed_ranges_and_complete_grid():
    rows = [
        sample(day, t, s, 10 if day == "a" else 100)
        for day, t, s in product("ab", (1, 2), (3, 4))
    ]
    rows[0]["totals"]["F"]["distance_m"] -= 1
    report = compare(rows, budget=10)
    assert report["metrics"]["F"]["rental_failure_rate"] == pytest.approx(2 / 110)
    assert report["metrics"]["F"]["score"] == -64
    assert report["citizen_seed_ranges"]["F-E"]["distance_m"] == [-1, 0]
    assert report["training_seed_ranges"]["G-E"]["failures"] == [0, 0]
    assert report["by_date"]["b"]["differences"]["F-E"]["failures"] == -4
    assert report["decision"]["verdict"] == "통과"
    with pytest.raises(ValueError, match="반납 상한"):
        compare([{**rows[0], "return_limit": "unlimited"}, *rows[1:]], budget=10)
    for invalid in ([], rows[:-1], rows + [rows[0]]):
        with pytest.raises(ValueError):
            compare(invalid, budget=10)


@pytest.mark.parametrize(
    ("key", "value", "verdict"),
    [
        ("distance_m", 124, "미통과"),
        ("approved_points", 11, "미통과"),
        ("failures", 3, "미통과"),
        ("return", 9, "미통과"),
        ("rental", 4, "미통과"),
        ("return", 0, "산출 불가"),
    ],
)
def test_adoption_conditions(key, value, verdict):
    row = sample()
    row["totals"]["F"][key] = value
    assert compare([row], budget=10)["decision"]["verdict"] == verdict


def test_local_harm_and_missing_forecast_block_selection():
    row = sample()
    row["affected"] = 1
    assert compare([row], budget=10)["decision"]["verdict"] == "지점별 검토 필요"
    row["forecast_ready"] = False
    assert compare([row], budget=10)["decision"]["verdict"] == "산출 불가"


def test_offline_model_c_timing_and_duplicate_keys(tmp_path):
    features = tmp_path / "features.parquet"
    targets = tuple("abcdef")
    scorer = SimpleNamespace(
        fields="x.feature",
        count=1,
        joins="",
        predict=lambda batch: {t: [i] * batch.num_rows for i, t in enumerate(targets)},
    )
    with duckdb.connect() as db:
        db.execute(
            "create table x as select '001' station_no, timestamp '2025-07-02' + i * interval '10 minutes' prediction_at_kst, 4 feature from range(2) r(i)"
        )
        db.execute("copy x to ? (format parquet)", [str(features)])
        slots = fixed_forecasts(db, features, AT.date(), scorer, targets)
        assert slots[0]["1"] == StationForecast(
            Demand(0, 1), Demand(2, 3), Demand(4, 5)
        )
        assert slots[1]["1"] == StationForecast(Demand(0, 1), Demand(2, 3), None)
        assert not slots[2]
        recovery = fixed_forecasts(
            db, features, AT.date(), scorer, targets, allow_recovery=True
        )
        assert recovery[1]["1"].last_60m == Demand(4, 5)
        assert not recovery[2]
        db.execute("update x set station_no='ST0002'")
        db.execute("copy x to ? (format parquet)", [str(features)])
        tashu = fixed_forecasts(
            db, features, AT.date(), scorer, targets, region="daejeon"
        )
        assert tashu[0]["ST0002"] == slots[0]["1"]
        db.execute("update x set station_no='001'")
        db.execute("insert into x select * from x")
        db.execute("copy x to ? (format parquet)", [str(features)])
        with pytest.raises(ValueError, match="중복"):
            fixed_forecasts(db, features, AT.date(), scorer, targets)


def test_reserve_final_dates_and_require_matched_policies(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="최종 시험"):
        experiments.run_batch(
            None, None, [AT.date()], [1], [], [], 0, test_days=[AT.date()]
        )

    def manifest(kind):
        return {
            "steps": 144,
            "spec": {
                "seed": 3,
                "inputs": {"days": {"2025-02-12": {}}},
                "input_version": "v",
                "mapping_version": "m",
                "predictor_version": "p",
                "holidays": [],
                "rewards": {},
                "code_sha256": "a",
                "policy": {"policy": kind, "station_ids": ["1"], "center_ids": ["2"]},
            },
        }

    e, f = manifest("E"), manifest("F")
    e["spec"]["purpose"] = "development"
    f["spec"]["purpose"] = "main"
    with pytest.raises(ValueError, match="용도"):
        experiments._check_pair(e, f, [AT.date()])
    f["spec"]["purpose"] = "development"
    experiments._check_pair(e, f, [AT.date()])
    with pytest.raises(ValueError, match="학습일과 검증일이 겹칩니다"):
        experiments._check_pair(e, f, [date(2025, 2, 12)])
    f["spec"]["seed"] = 4
    with pytest.raises(ValueError, match="seed"):
        experiments._check_pair(e, f, [AT.date()])


def test_batch_checked_dates_use_registered_weeks_before_loading_model(
    tmp_path, monkeypatch
):
    from ai_backend.rebalancing.date_split import DateRole, load_registered_split
    from ai_backend.rebalancing.date_split_sharing import publish_date_split

    split = load_registered_split("seoul")
    publish_date_split(tmp_path, split)
    monkeypatch.chdir(tmp_path)
    early, *_, late = split.dates(DateRole.VALIDATION)
    actual_training = split.dates(DateRole.TRAIN)
    spec = {
        "date_split": split.identity(),
        "inputs": {"days": {str(day): {} for day in actual_training}},
    }
    records = {42: {"E": {"spec": spec}}}
    monkeypatch.setattr(experiments, "_policies", lambda *args, **kwargs: ({}, records))

    def stop_at_model(*args, **kwargs):
        raise RuntimeError("수요 예측기 준비 단계 도달")

    monkeypatch.setattr(experiments, "ModelCSource", stop_at_model)
    with pytest.raises(RuntimeError, match="준비 단계 도달"):
        experiments.run_batch(tmp_path, None, [early, late], [42], ["e"], ["f"], 0)
    with pytest.raises(ValueError, match="학습일과 검증일이 겹칩니다"):
        experiments.run_batch(
            tmp_path, None, [actual_training[-1]], [42], ["e"], ["f"], 0
        )
    with pytest.raises(ValueError, match="최종 시험일은 모든 학습일과 검증일 이후"):
        experiments.run_batch(
            tmp_path,
            None,
            [early],
            [42],
            ["e"],
            ["f"],
            0,
            test_days=[late],
        )


@pytest.mark.parametrize("registered", [False, True])
def test_batch_publishes_only_complete_results(
    tmp_path, monkeypatch, monthly_inputs, monthly_model, registered, capsys
):
    monkeypatch.chdir(tmp_path)
    data = city()
    versions = monthly_inputs(tmp_path, [AT.date()])
    datasets = tmp_path / "custom"

    class Source:
        source = datasets / "features-test"
        model = monthly_model
        region = experiments.get_region("seoul")
        columns = monthly_model.columns

        def __init__(self):
            self.metadata = {
                "training_months": ["2025-01"],
                "validation_months": ["2025-03"],
                "tuning_months": [],
            }
            self.months = {"2025-07": versions["months"]["2025-07"]["features"]}

        def __call__(self, day):
            return quiet()

    fake = Source()
    monkeypatch.setattr(experiments, "ModelCSource", lambda *args, **kwargs: fake)
    monkeypatch.setattr(
        "ai_backend.rebalancing.adapters.seoul.load_seoul_day", lambda *args: data
    )
    monkeypatch.setattr(
        "ai_backend.rebalancing.adapters.seoul_average.load_seoul_average",
        lambda *args: quiet(),
    )
    records = {42: {"E": {"spec": {"inputs": {"days": {"2025-02-12": {}}}}}}}
    monkeypatch.setattr(
        experiments,
        "_policies",
        lambda *args, region, purpose: ({42: (Policy(), Policy())}, records),
    )
    run = experiments.run_cases

    def simulate(*args, **kwargs):
        assert kwargs["centers"] == 6
        assert (
            not kwargs["limits"].show_available and kwargs["limits"].city_monthly == 0
        )
        kwargs["centers"] = 2
        return run(*args, **kwargs)

    monkeypatch.setattr(experiments, "run_cases", simulate)
    args = (tmp_path, None, [AT.date()], [1, 2], ["e"], ["f"], 0)
    fake.metadata["tuning_months"] = ["2025-08"]
    with pytest.raises(ValueError, match="튜닝"):
        experiments.run_batch(*args)
    fake.metadata["tuning_months"] = []
    # 실제 입력 접근을 시작했다면 결과 게시에 실패해도 해당 이력은 유지한다.
    from ai_backend.rebalancing.evaluation import holdout

    def fail_read(*args):
        raise OSError("입력 읽기 중단")

    with monkeypatch.context() as patch:
        # 개발 실행에서는 시각 근거 누락만으로 입력 접근을 막지 않는다.
        patch.setattr(fake, "columns", ("temperature_c",))
        patch.setattr("ai_backend.rebalancing.adapters.seoul.load_seoul_day", fail_read)
        with pytest.raises(OSError, match="입력 읽기 중단"):
            experiments.run_batch(*args, datasets=datasets)
    assert holdout._usage(holdout._claims())[AT.date().isoformat()] == ["batch"]
    config = evidence = None
    if registered:
        fake.metadata["model"] = "model-id"
        conditions = {
            "purpose": "development",
            "experiment": asdict(experiments.Experiment()),
            "budget": 0,
            "intercept": -1.5,
            "code_sha256": experiments.code_hash(),
            "model": fake.metadata["model"],
        }
        monkeypatch.setattr(p68, "baseline", lambda ids: {"conditions": conditions})
        config = tmp_path / "p68.json"
        config.write_text(
            json.dumps(
                {
                    "baseline_ids": ["d1", "d2"],
                    "criteria": asdict(p68.Criteria(1, 0.8, 0.8, 0.5, 10, 1, 1100, 2)),
                    "checks": {
                        "no_leakage": True,
                        "legal_actions": True,
                        "payment_integrity": True,
                    },
                }
            )
        )
        records[42]["F"] = {
            "run_id": "f",
            "steps": 144,
            "sha256": {"policy.pt": "weights"},
        }
        evidence = tmp_path / "checks.json"
        evidence.write_text(
            json.dumps(
                {
                    "phase": "validation",
                    "validation_id": None,
                    "dates": [AT.date().isoformat()],
                    "citizen_seeds": [1, 2],
                    "monthly_budget": 0,
                    "purpose": "development",
                    "model": fake.metadata["model"],
                    "code_sha256": conditions["code_sha256"],
                    "candidates": {
                        "F": {
                            "reference": "audit-F",
                            "policies": {
                                "42": {
                                    "run_id": "f",
                                    "steps": 144,
                                    "policy_sha256": "weights",
                                }
                            },
                            "checks": {
                                "no_leakage": True,
                                "legal_actions": True,
                                "payment_integrity": True,
                            },
                        }
                    },
                }
            )
        )
    output, summary = experiments.run_batch(
        *args, datasets=datasets, p68=config, p68_checks=evidence
    )
    saved = json.loads((output / "summary.json").read_bytes())
    assert saved["input_versions"] == versions
    assert len(saved["condition_cases"]) == 2
    for case in saved["condition_cases"]:
        assert case["baseline"]["rental"] == case["candidate"]["rental"]
    audit = saved["preflight"]["2025-07"]["2025-07-02"]
    assert audit["status"] == "warning"
    assert audit["forecasts"]["model_c"]["full_120m"]["count"] == 24
    assert saved["local_only"] and len(saved["files"]) == 2
    assert saved["matched"]["E-D"]["rental"]["count"] == 2
    assert saved["matched"]["G-D"]["rental"]["count"] == 2
    assert set(saved["p68"]) == {"E-D", "F-D", "G-D"}
    if registered:
        assert "checks" not in saved["p68_registration"]
        assert saved["p68_checks"] == json.loads(evidence.read_bytes())
        assert "근거 없음" in saved["p68"]["E-D"]["reason"]
        assert "근거 없음" not in saved["p68"]["F-D"].get("reason", "")
        assert (
            saved["p68_registration"]["baseline"]["conditions"]["code_sha256"]
            == saved["code_sha256"]
        )
    else:
        assert saved["p68_registration"] is None
    experiments.print_summary(output, saved)
    assert "G-D 공통 대여·반납" in capsys.readouterr().out
    assert all(
        experiments.digest(output / name) == sha
        for name, sha in summary["files"].items()
    )
    assert len(summary["by_citizen_seed"]) == 2
    fake.metadata["validation_months"] = []
    with pytest.raises(ValueError, match="최종 시험"):
        experiments.run_batch(*args, test_days=[date(2025, 8, 3)])
    fake.metadata["validation_months"] = ["2025-03"]

    def interrupted(*args, **kwargs):
        if kwargs["seed"] == 2:
            raise RuntimeError("중단")
        return simulate(*args, **kwargs)

    monkeypatch.setattr(experiments, "run_cases", interrupted)
    with pytest.raises(RuntimeError, match="중단"):
        experiments.run_batch(*args)
    assert list(output.parent.iterdir()) == [output]
    fake.metadata["training_months"] = ["2025-02"]
    with pytest.raises(ValueError, match="정책 학습"):
        experiments.run_batch(*args)


def test_same_month_detects_replaced_inputs_after_preflight(tmp_path, monthly_inputs):
    from ai_backend.rebalancing.adapters.seoul_average import profile_path
    from ai_backend.rebalancing.evaluation.input_versions import checked_predictions

    day = AT.date()
    reserved = day + timedelta(days=1)
    versions = monthly_inputs(tmp_path, [day, reserved])
    assert list(versions["months"]) == ["2025-07"]
    expected = versions["months"]["2025-07"]["features"]
    inputs = SimpleNamespace(load_average=lambda *_: quiet())

    class Source:
        def __init__(self):
            self.months = {"2025-07": {**expected, "sha256": "replaced"}}

        def __call__(self, day):
            return quiet()

    with pytest.raises(ValueError, match="피처 판본"):
        checked_predictions(inputs, tmp_path, reserved, Source(), versions)
    profile_path(tmp_path, "2025-07").write_bytes(b"replaced")
    with pytest.raises(ValueError, match="이용량 판본"):
        checked_predictions(inputs, tmp_path, reserved, Source(), versions)
