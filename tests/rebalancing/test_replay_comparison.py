"""같은 날짜·수요의 누적 지표와 미사용 시험의 단일 실행을 검사한다."""

import json
from datetime import date, datetime, timedelta
from hashlib import sha256
from pathlib import Path

import pytest

from ai_backend.rebalancing.adapters.seoul_average import AVERAGE_VERSION
from ai_backend.rebalancing.evaluation import holdout
from ai_backend.rebalancing.evaluation import replay_comparison as rc
from ai_backend.rebalancing.evaluation.replay_metrics import ReplayMetrics


def day():
    rows = {
        "a": {"rental": 1, "rental_failed": 1, "rental_retry": 1},
        "b": {"rental": 99, "return": 100, "return_failed": 1},
        "c": {},
    }
    report = {
        "station_attempts": rows,
        "first_rental": {"attempts": 100, "failures": 1},
        "first_return": {"attempts": 100, "failures": 1},
    }
    stations = [
        {"id": k, "district": "동" if k != "c" else None, "center": k} for k in rows
    ]
    return report, stations


@pytest.mark.parametrize("legacy", [False, True])
def test_replay_readouts_keep_first_attempts_stock_and_observed_cost(legacy):
    def event(at, station, before, after, outcome, *, kind="RENTAL", retry=False):
        return {
            "at": at,
            "station": station,
            "before": before,
            "after": after,
            "outcome": outcome,
            "kind": kind,
            "retry": retry,
        }

    metrics = ReplayMetrics(
        [
            {"id": "a", "inventory": 1, "operating": True},
            {"id": "b", "inventory": None, "operating": True},
            {"id": "c", "inventory": 0, "operating": False},
        ]
    )
    metrics.step(
        {
            "until": 600,
            "events": [
                event(61, "a", 1, 0, "applied"),
                event(120, "a", 0, 0, "empty"),
                event(121, "b", None, None, "unknown_inventory"),
                event(170, "a", 0, 0, "empty", retry=True),
                event(305, "a", 0, 1, "applied", kind="RETURN"),
            ],
            "payments": [{"at": 305, "approved": 100}],
            **({} if legacy else {"distance_m": 1500}),
        }
    )
    steps = metrics.frames(
        {
            "first_rental": {"attempts": 2, "failures": 1},
            "reward": {"seoul": {"distance_km": 1.6}},
            "settlement": {"reward": {"distance_km": 0.1}},
        }
    )
    assert steps[0] == (0, 0, 0, 1, 0, 0)
    assert steps[1][:5] == (0, 0, 0, 1, 0)
    assert steps[2][:5] == (2, 1, 1, 1, 0)
    assert steps[6][:5] == (2, 1, 0, 1, 100)
    assert steps[9][-1] == (None if legacy else 0)
    assert steps[10][-1] == (None if legacy else 1500)
    assert steps[-1] == (2, 1, 0, 1, 100, 1500)


def test_rate_uses_first_attempt_totals_and_keeps_empty_places():
    report, stations = day()
    rows = rc.aggregate(report, stations)
    assert rows["city"]["서울 전체"]["failure_rate"] == 0.01
    assert rows["district"]["동"]["rental_failure_rate"] == 0.01
    assert rows["center"]["a"]["failure_rate"] == 1
    assert rows["station"]["a"]["rental_retry_successes"] == 1
    assert rows["district"]["미확인"]["failure_rate"] is None
    assert rc.improvement(0.4, 0.3) == pytest.approx(0.25)
    assert rc.improvement(0, 0) is None
    assert rc.improvement(None, 0.4) is None
    report["first_return"]["attempts"] = 0
    with pytest.raises(ValueError, match="합계"):
        rc.aggregate(report, stations)


def test_incompatible_replay_rejected(monkeypatch):
    with pytest.raises(ValueError, match="서로 다른"):
        rc.compare_replays("a", "a")

    def read(key, region, **_options):
        return ({"day": key}, None, None, None)

    monkeypatch.setattr(rc, "read_replay", read)
    with pytest.raises(ValueError, match="날짜"):
        rc.compare_replays("a", "b")


def test_legacy_replay_has_a_hard_rack_limit(monkeypatch):
    def read(key, region, **_options):
        signature = {} if key == "old" else {"return_limit": "unlimited"}
        return (
            {
                "day": "2025-07-02",
                "seed": 1,
                "intercept": -1.5,
                "budget": 100,
                "signature": signature,
            },
            None,
            None,
            None,
        )

    monkeypatch.setattr(rc, "read_replay", read)
    with pytest.raises(ValueError, match="반납 상한"):
        rc.compare_replays("old", "new")


@pytest.fixture
def candidate(tmp_path, monkeypatch, monthly_inputs):
    monkeypatch.chdir(tmp_path)
    key = "a" * 32
    folder = holdout.batches() / key
    folder.mkdir(parents=True)
    from ai_backend.rebalancing import date_split_sharing
    from ai_backend.rebalancing.date_split import DateRole, DateSplit, SplitDay

    # 실제 시험일을 사용하지 않고 2월 학습, 3월 검증, 4월 시험을 등록한다.
    first, last = date(2025, 2, 1), date(2025, 4, 3)
    roles = {2: DateRole.TRAIN, 3: DateRole.VALIDATION, 4: DateRole.TEST}
    days = (first + timedelta(days=i) for i in range((last - first).days + 1))
    split = DateSplit(
        "seoul",
        "v001",
        first,
        last,
        tuple(SplitDay(day, roles[day.month]) for day in days),
    )
    monkeypatch.setattr(date_split_sharing, "load_registered_split", lambda *_: split)
    date_split_sharing.publish_date_split(tmp_path, split)
    training = [f"2025-02-{d:02}" for d in range(1, 15)]
    pair = {
        k: {
            "run_id": k,
            "steps": 1440,
            "spec": {
                "inputs": {"days": training.copy()},
                "purpose": "main",
                "date_split": split.identity(),
            },
        }
        for k in "EF"
    }
    entry = {
        "schema": 2,
        "phase": "validation",
        "run_id": key,
        "local_only": True,
        "validation_dates": ["2025-03-01", "2025-03-02", "2025-03-03"],
        "reserved_test_dates": ["2025-04-01", "2025-04-02", "2025-04-03"],
        "by_citizen_seed": {"42": {}},
        "monthly_budget": 30000,
        "policies": {"7": pair},
        "date_split": split.identity(),
        "model_c": {
            "training_months": ["2025-01"],
            "validation_months": ["2025-02"],
            "tuning_months": [],
        },
        "decision": {
            "verdict": "통과",
            "F_vs_E": dict.fromkeys(
                (
                    "fewer_failures",
                    "rental_failure_rate",
                    "return_failure_rate",
                    "distance_m",
                    "monthly_budget",
                    "forecast_ready",
                ),
                True,
            ),
            "worsened_station_cases": 0,
        },
        "code_sha256": "v1",
        "average_version": AVERAGE_VERSION,
        "files": {},
    }
    entry["purpose"] = "main"
    entry["model_c"]["period_evidence"] = {
        "available_at": "2025-03-01T00:00:00+09:00",
        "targets": [
            {
                "prediction_at": d + "T22:00:00+09:00",
                "minutes": 120,
                "kind": "transactions",
                "split_end": end + "T00:00:00+09:00",
            }
            for d, end in [("2025-01-31", "2025-02-01"), ("2025-02-28", "2025-03-01")]
        ],
    }
    entry["input_versions"] = monthly_inputs(
        tmp_path,
        [
            date.fromisoformat(d)
            for d in entry["validation_dates"] + entry["reserved_test_dates"]
        ],
    )
    for d in entry["validation_dates"]:
        name = f"{d}_7_42.json"
        (folder / name).write_bytes(b"{}")
        entry["files"][name] = sha256(b"{}").hexdigest()

    def save():
        raw = json.dumps(entry).encode()
        (folder / "summary.json").write_bytes(raw)
        (folder / "COMPLETE").write_text(sha256(raw).hexdigest())
        return key

    return entry, save


def _claim(trial):
    entry = trial.entry
    trial.claim(
        trial.days,
        trial.seeds,
        entry["monthly_budget"],
        entry["policies"],
        entry["model_c"],
        entry["code_sha256"],
    )


@pytest.mark.parametrize("purpose", ["training", "validation", "batch"])
def test_regular_use_blocks_prechecked_trial_before_any_results(candidate, purpose):
    _, save = candidate
    trial = holdout.Trial(save())
    holdout.record_usage(trial.days[1:], purpose)
    holdout.record_usage(trial.days[1:], purpose)
    with pytest.raises(ValueError, match="이미 사용"):
        _claim(trial)
    assert not (holdout._claims() / trial.key).exists()


def test_claim_and_regular_use_share_one_gate(candidate):
    _, save = candidate
    trial = holdout.Trial(save())
    claims = holdout._claims()
    claims.mkdir(parents=True)
    with holdout.output_lock(claims / ".access"):
        with pytest.raises(FileExistsError):
            _claim(trial)
        with pytest.raises(FileExistsError):
            holdout.record_usage(trial.days, "training")
    _claim(trial)
    with pytest.raises(ValueError, match="최종 시험"):
        holdout.record_usage(trial.days, "batch")
    assert not (claims / "usage.json").exists()


def test_interrupted_reservation_does_not_consume_candidate_or_dates(
    candidate, monkeypatch
):
    _, save = candidate
    trial = holdout.Trial(save())
    original = holdout.Path.write_text

    def interrupt(path, *args, **kwargs):
        if path.name == "2025-04-02.lock":
            raise OSError("disk full")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(holdout.Path, "write_text", interrupt)
        with pytest.raises(OSError, match="disk full"):
            _claim(trial)
    # 강제 종료로 정리되지 못한 임시 파일도 개봉한 날짜로 취급하지 않는다.
    leftover = holdout._claims() / ".pending-aborted"
    leftover.mkdir()
    (leftover / "2025-04-01.lock").touch()
    holdout.check_unused(trial.days)
    _claim(holdout.Trial(trial.key))
    for day in trial.days:
        with pytest.raises(ValueError, match="최종 시험"):
            holdout.check_unused([day])


def test_lock_pins_actual_policy_and_rejects_second_run(candidate):
    entry, save = candidate
    key = save()
    trial = holdout.Trial(key)
    args = (trial.days, trial.seeds, 30000, entry["policies"], entry["model_c"])
    with pytest.raises(ValueError, match="코드"):
        trial.claim(*args, "other")
    assert not holdout._claims().exists()
    trial.claim(*args, "v1")
    assert (holdout._claims() / key / "candidate.json").is_file()
    with pytest.raises(ValueError, match="최종 시험"):
        holdout.Trial(key)
    with pytest.raises(ValueError, match="최종 시험"):
        holdout.check_unused(trial.days[:1])


def test_reused_date_and_tuning_period_block_before_claim(candidate):
    entry, save = candidate
    with pytest.raises(ValueError, match="이미 사용"):
        holdout.Trial(save(), [date(2025, 4, 2)])
    entry["model_c"]["tuning_months"] = ["2025-04"]
    with pytest.raises(ValueError, match="이미 사용"):
        holdout.Trial(save())
    entry["model_c"]["tuning_months"] = []
    path = holdout.root() / ("b" * 32)
    path.mkdir(parents=True)
    from ai_backend.rebalancing.evaluation.recording import FILES

    for name in FILES:
        (path / name).write_bytes(b"x")
    raw = json.dumps(
        {
            "schema": 1,
            "local_only": True,
            "id": path.name,
            "day": "2025-04-01",
            "files": dict.fromkeys(FILES),
        }
    ).encode()
    (path / "manifest.json").write_bytes(raw)
    (path / "COMPLETE").write_text(sha256(raw).hexdigest())
    with pytest.raises(ValueError, match="이미 사용"):
        holdout.Trial(save())
    assert not holdout._claims().exists()


@pytest.mark.parametrize("missing", ["legacy", "summary", "E", "F"])
def test_final_requires_calendar_in_summary_and_both_policies(candidate, missing):
    entry, save = candidate
    if missing in ("legacy", "summary"):
        del entry["date_split"]
    for policy in ("E", "F"):
        if missing in ("legacy", policy):
            del entry["policies"]["7"][policy]["spec"]["date_split"]
    with pytest.raises(ValueError, match="동일한 날짜표"):
        holdout.Trial(save())
    assert not holdout._claims().exists()


def test_final_trial_is_after_every_policy_training_day(candidate):
    entry, save = candidate
    # F의 학습일 한 날이 검증과 겹치지는 않지만 예약 시험일보다 늦다.
    entry["policies"]["7"]["F"]["spec"]["inputs"]["days"][-1] = "2025-04-04"
    assert entry["policies"]["7"]["E"]["spec"]["inputs"]["days"][-1] == "2025-02-14"
    with pytest.raises(ValueError, match="최종 시험일은 모든 학습일과 검증일 이후"):
        holdout.Trial(save())
    assert not holdout._claims().exists()


@pytest.mark.parametrize("selection", [[], ["2025-03"], ["2025-06"]])
def test_final_requires_selection_before_validation_and_trial(candidate, selection):
    entry, save = candidate
    # 월 변경 시 기존 2월 정답 근거와의 불일치보다 선정 기간 자체를 검사한다.
    entry["model_c"].pop("period_evidence")
    entry["model_c"]["validation_months"] = selection
    with pytest.raises(ValueError, match="검증"):
        holdout.Trial(save())
    assert not holdout._claims().exists()


def test_failed_validation_short_history_and_tamper(candidate):
    entry, save = candidate
    entry["decision"]["verdict"] = "미통과"
    with pytest.raises(ValueError, match="미통과"):
        holdout.Trial(save())
    entry["decision"]["verdict"] = "통과"
    entry["policies"]["7"]["E"]["spec"]["inputs"]["days"].pop()
    with pytest.raises(ValueError, match="14일"):
        holdout.Trial(save())
    key = save()
    (holdout.batches() / key / "summary.json").write_bytes(b"{}")
    assert holdout.history() == ([], 1)
    with pytest.raises(ValueError):
        holdout.summary("../outside")


@pytest.mark.parametrize(
    "broken, audit_failure", [(True, False), (False, False), (False, True)]
)
def test_frozen_batch_uses_only_reserved_dates_once(
    candidate, monkeypatch, broken, audit_failure, caplog, monthly_model
):
    from collections import Counter

    from ai_backend.rebalancing import experiments

    entry, save = candidate
    entry["p68_registration"] = {
        "baseline": {
            "conditions": {
                "model": "model-id",
                "code_sha256": "v1",
                "budget": entry["monthly_budget"],
                "purpose": "main",
            }
        }
    }
    trial = holdout.Trial(save())
    executed = []

    class Source:
        metadata = entry["model_c"]
        model = monthly_model
        columns = monthly_model.columns
        region = holdout.get_region("seoul")

        def __init__(self, datasets):
            assert str(datasets) == entry["input_versions"]["datasets"]
            self.source = datasets / "features-test"
            self.months = {
                "2025-04": entry["input_versions"]["months"]["2025-04"]["features"]
            }

        def __call__(self, day):
            executed.append(day.isoformat())
            assert (holdout._claims() / trial.key / "candidate.json").is_file()
            if broken:
                raise RuntimeError("중단")
            return object()

    def restore(e, f, days, *, region, frozen, purpose):
        assert purpose == "main"
        assert region == "seoul"
        assert (e, f, frozen) == (["E"], ["F"], {"E": 1440, "F": 1440})
        return {7: (None, None)}, {7: entry["policies"]["7"]}

    def load_day(root, day, cache):
        from types import SimpleNamespace

        from ai_backend.rebalancing.engine.budget import KST

        at = datetime.combine(day, datetime.min.time(), KST)
        return SimpleNamespace(initial=SimpleNamespace(at=at), opening=object())

    def simulate(data, *args, **kwargs):
        return {
            "date": data.initial.at.date().isoformat(),
            "citizen_seed": kwargs["seed"],
        }

    def inspect(audit, data, **predictors):
        assert (
            audit.current["day"] == executed[-1] == data.initial.at.date().isoformat()
        )
        assert set(predictors) == {"average", "model_c"}
        audit.current["status"] = "ready"
        audit.current = None

    monkeypatch.setattr(experiments.Preflight, "inspect", inspect)

    def summarize(case, seed):
        row = Counter(
            {
                "rental": 10,
                "return": 20,
                "rental_failed": 1,
                "failures": 1,
                "distance_m": 20,
                "approved_points": 10,
            }
        )
        totals = {k: row.copy() for k in "ABCDEFG"}
        totals["F"].update({"failures": 1, "rental_failed": 1})
        return {
            **case,
            "training_seed": seed,
            "totals": totals,
            "affected": 0,
            "forecast_ready": True,
        }

    monkeypatch.setattr(experiments, "_policies", restore)
    monkeypatch.setattr(experiments, "code_hash", lambda: "v1")
    monkeypatch.setattr(
        experiments, "ModelCSource", lambda *args, **kwargs: Source(args[1])
    )
    monkeypatch.setattr(
        "ai_backend.rebalancing.adapters.seoul.load_seoul_day",
        load_day,
    )
    monkeypatch.setattr(
        "ai_backend.rebalancing.adapters.seoul_average.load_seoul_average",
        lambda *_: object(),
    )
    monkeypatch.setattr(experiments, "run_cases", simulate)
    monkeypatch.setattr(experiments, "summarize_case", summarize)
    from ai_backend.rebalancing.adapters.seoul_average import profile_path

    drive = Path.cwd()
    datasets = Path(entry["input_versions"]["datasets"])
    with pytest.raises(ValueError, match="경로"):
        trial.run(drive, None, datasets=drive)
    # 검증 단계 확인 파일은 최종 시험에 쓸 수 없고, 오류로 시험이 개봉되어서도 안 된다.
    wrong = drive / "wrong-checks.json"
    wrong.write_text(json.dumps({"phase": "validation", "candidates": {}}))
    with pytest.raises(ValueError, match="P68 검증 근거의 실행 범위"):
        trial.run(drive, None, p68_checks=wrong)
    assert not executed and not (holdout._claims() / trial.key).exists()
    folder = datasets / "features-test"
    for path in (
        folder / "2025-03" / "features.parquet",
        folder / "2025-04" / "features.parquet",
        profile_path(drive, "2025-04"),
        folder / "2025-04" / "manifest.json",
    ):
        previous = path.read_bytes()
        if path.suffix == ".json":
            path.write_bytes(previous.replace(b"id-", b"new-"))
        elif path.name == "features.parquet":
            import pyarrow as pa
            import pyarrow.parquet as pq

            table = pq.read_table(path)
            pq.write_table(table.set_column(0, "station_no", pa.array(["102"])), path)
        else:
            path.write_bytes(previous + b"changed")
        with pytest.raises(ValueError, match="판본"):
            trial.run(drive, None)
        assert not executed and not (holdout._claims() / trial.key).exists()
        path.write_bytes(previous)

    # Windows가 첫 이름 변경을 일시 거부해도 같은 예약만 재시도한다.
    rename = Path.rename
    blocked = []

    def briefly_locked(path, target):
        if target == holdout._claims() / trial.key and not blocked:
            blocked.append(path)
            error = PermissionError("busy")
            error.winerror = 5
            raise error
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", briefly_locked)
    if audit_failure:

        def fail_write(self):
            raise OSError("disk full")

        monkeypatch.setattr(experiments.Preflight, "_write_report", fail_write)
    if broken:
        with pytest.raises(RuntimeError, match="중단"):
            trial.run(drive, None)
        assert (holdout._claims() / trial.key / "FAILED").exists()
        assert not (holdout.batches() / trial.output).exists()
    else:
        trial.run(drive, None)
        assert not (holdout._claims() / trial.key / "FAILED").exists()
        if audit_failure:
            assert trial.output in caplog.text and "disk full" in caplog.text
        saved = holdout.summary(trial.output)
        assert saved["phase"] == "final" and saved["candidate"] == trial.key
        assert saved["test_dates"] == executed == entry["reserved_test_dates"]
        assert saved["decision"]["verdict"] == "미통과"
        assert not saved["validation_dates"]
        assert holdout.blockers(saved)
    assert len(blocked) == 1
    with pytest.raises(ValueError, match="최종 시험"):
        holdout.Trial(trial.key)


def test_old_candidate_needs_fresh_validation(candidate):
    entry, save = candidate
    del entry["input_versions"]
    with pytest.raises(ValueError, match="입력 판본"):
        holdout.Trial(save())


def test_usage_in_another_worktree_blocks_final_claim(candidate, tmp_path, monkeypatch):
    _, save = candidate
    trial = holdout.Trial(save())
    other = tmp_path / "other"
    other.mkdir()
    with monkeypatch.context() as patch:
        patch.chdir(other)
        holdout.record_usage(trial.days[:1], "benchmark")
    with pytest.raises(ValueError, match="이미 사용"):
        _claim(trial)


def test_default_claim_applies_across_worktrees_and_is_region_scoped(
    candidate, tmp_path, monkeypatch
):
    monkeypatch.delenv("MODUTA_RL_STATE_DIR")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))
    _, save = candidate
    trial = holdout.Trial(save())
    _claim(trial)
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(other)
    with pytest.raises(ValueError, match="최종 시험"):
        holdout.record_usage(trial.days, "training")
    holdout.record_usage(trial.days, "training", "daejeon")
    monkeypatch.setenv("MODUTA_RL_STATE_DIR", "relative")
    with pytest.raises(ValueError, match="절대 경로"):
        holdout.check_unused(trial.days)


def test_legacy_trial_and_usage_are_still_protected(candidate):
    entry, save = candidate
    key = save()
    legacy = holdout.get_region("seoul").directory("trials")
    legacy.mkdir(parents=True)
    (legacy / "usage.json").write_text(
        json.dumps({entry["reserved_test_dates"][0]: ["benchmark"]}), encoding="utf8"
    )
    with pytest.raises(ValueError, match="이미 사용"):
        holdout.Trial(key)
    (legacy / key).mkdir()
    with pytest.raises(ValueError, match="이미 최종 시험"):
        holdout.Trial(key)


def test_worse_filter_and_separate_denominators():
    from ai_backend.ui.replay_compare import location_rows

    report, stations = day()
    before = rc.aggregate(report, stations)
    report["station_attempts"]["b"]["rental_failed"] = 1
    report["first_rental"]["failures"] = 2
    after = rc.aggregate(report, stations)
    rows = location_rows([before, after], "station", "rental", True)
    assert len(rows) == 1 and rows[0]["key"] == "b" and rows[0]["gain"] == "산출 불가"
    assert not location_rows([before, after], "station", "return", True)
    assert location_rows([before, after], "city", "", False)[0]["gain"] == "-50.00%"


@pytest.fixture
def weather_source(candidate, monkeypatch, monthly_model):
    from types import SimpleNamespace

    from ai_backend.rebalancing import experiments

    entry, _ = candidate
    source = SimpleNamespace(
        source=Path(entry["input_versions"]["datasets"]) / monthly_model.profile,
        model=monthly_model,
        metadata=entry["model_c"],
        columns=("temperature_c",),
        region=holdout.get_region("seoul"),
    )
    monkeypatch.setattr(
        experiments,
        "_policies",
        lambda *a, **kw: ({7: (None, None)}, {7: entry["policies"]["7"]}),
    )
    monkeypatch.setattr(experiments, "code_hash", lambda: "v1")
    monkeypatch.setattr(experiments, "ModelCSource", lambda *a, **kw: source)
    monkeypatch.setattr(
        "ai_backend.rebalancing.adapters.seoul.load_seoul_day",
        lambda *a: pytest.fail("사전 검사 중 당일 관측 접근"),
    )
    return source


def _add_future_weather(path, day):
    # 앞 날짜의 누락에 가려지지 않도록 마지막 날에만 미래 근거를 둔다.
    manifest = json.loads(path.read_bytes())
    manifest["period_evidence"] = {
        str(day): [
            {
                "source": "weather",
                "decision_at": f"{day}T00:00:00+09:00",
                "event_time": f"{day}T01:00:00+09:00",
            }
        ]
    }
    path.write_text(json.dumps(manifest), encoding="utf8")


@pytest.mark.parametrize(
    ("purpose", "conflict"), [("main", False), ("main", True), ("development", True)]
)
def test_validation_periods_before_usage(candidate, weather_source, purpose, conflict):
    from ai_backend.rebalancing import experiments
    from ai_backend.rebalancing.evaluation.periods import (
        InsufficientInput,
        PeriodConflict,
    )

    entry, _ = candidate
    days = [date.fromisoformat(d) for d in entry["validation_dates"]]
    if conflict:
        _add_future_weather(
            weather_source.source / "2025-03" / "manifest.json", days[-1]
        )
    failure = PeriodConflict if conflict else InsufficientInput
    with pytest.raises(failure, match="검증일"):
        experiments.run_batch(
            Path.cwd(),
            None,
            days,
            [42],
            ["E"],
            ["F"],
            30000,
            datasets=weather_source.source.parent,
            purpose=purpose,
        )
    assert holdout._usage(holdout._claims()) == {}
    (report_path,) = weather_source.region.directory("preflight").glob("*.json")
    report = json.loads(report_path.read_bytes())
    excluded = report["dates"]["2025-03"]["excluded"]
    assert set(excluded) == {str(d) for d in (days[-1:] if conflict else days)}


@pytest.mark.parametrize("conflict", [True, False])
def test_reserved_periods_checked_before_claim(candidate, weather_source, conflict):
    from ai_backend.rebalancing import experiments
    from ai_backend.rebalancing.evaluation.input_versions import freeze_inputs
    from ai_backend.rebalancing.evaluation.periods import (
        InsufficientInput,
        PeriodConflict,
    )

    entry, save = candidate
    source = weather_source
    datasets = source.source.parent
    path = source.source / "2025-04" / "manifest.json"
    original = path.read_bytes()
    if conflict:
        _add_future_weather(path, entry["reserved_test_dates"][-1])
        dates = entry["validation_dates"] + entry["reserved_test_dates"]
        entry["input_versions"] = freeze_inputs(
            Path.cwd(), datasets, source, [date.fromisoformat(d) for d in dates]
        )
    trial = holdout.Trial(save())
    failure = PeriodConflict if conflict else InsufficientInput
    # 일반 검증에서도 예약일 오류가 당일 운행 접근 전이면 검증일을 소진하지 않는다.
    days = [date.fromisoformat(d) for d in entry["validation_dates"]]
    with pytest.raises(failure):
        experiments.run_batch(
            Path.cwd(),
            None,
            days,
            [42],
            ["E"],
            ["F"],
            30000,
            test_days=trial.days,
            datasets=datasets,
            purpose="main",
        )
    assert holdout._usage(holdout._claims()) == {}
    with pytest.raises(failure):
        trial.run(Path.cwd(), None)
    assert not (holdout._claims() / trial.key).exists()
    holdout.check_unused(trial.days)
    # 피처 파일과 dataset_id를 유지한 채 명세만 변경해도 개봉을 거부한다.
    path.write_bytes(original + b" ")
    with pytest.raises(ValueError, match="판본"):
        trial.run(Path.cwd(), None)
    assert not (holdout._claims() / trial.key).exists()


@pytest.mark.parametrize(
    ("issue", "message"),
    [
        ("append_validation", None),
        ("append_reserved", None),
        ("append_with_evidence_change", "판본"),
        ("missing_id", "2025-04 공통 피처 체크섬"),
        ("checksum", "2025-04 공통 피처 체크섬"),
        ("missing_key", "대여소·시각 키"),
        ("missing_selected", "피처 열 누락 · month"),
        ("dtype", "피처 열 순서 또는 자료형"),
        ("order", "피처 열 순서 또는 자료형"),
    ],
)
def test_unified_feature_version_before_claim(candidate, monkeypatch, issue, message):
    from types import SimpleNamespace

    import pyarrow as pa
    import pyarrow.parquet as pq

    from ai_backend.features import unified
    from ai_backend.rebalancing import experiments
    from ai_backend.rebalancing.evaluation.input_versions import freeze_inputs
    from ai_backend.training.model_catalog import ModelRun

    entry, save = candidate
    datasets = Path(entry["input_versions"]["datasets"])
    schema = {
        "version": 2,
        "region": "seoul",
        "identity": False,
        "max_minutes": 120,
        "groups": {
            "stations": ["station_no", "prediction_at_kst"],
            "month": ["month_of_year"],
            "season": ["season"],
        },
        "fields": [
            ["station_no", "VARCHAR"],
            ["prediction_at_kst", "TIMESTAMP"],
            ["month_of_year", "UTINYINT"],
            ["season", "UTINYINT"],
        ],
    }
    # 월은 선택했지만 계절은 선택하지 않은 실제 모델의 열 검사 경로를 사용한다.
    model = ModelRun(
        folder=datasets,
        source="local",
        algorithm="lightgbm",
        profile=unified.profile_name(schema, 1),
        columns=("station_no", "month_of_year"),
        training_months=("2025-01",),
        validation_months=("2025-02",),
        files={},
        manifest={"region": "seoul", "training_features": ["month"]},
    )
    source = SimpleNamespace(
        source=datasets / model.profile,
        model=model,
        metadata=entry["model_c"],
        columns=model.columns,
        region=holdout.get_region("seoul"),
    )
    for month, version in entry["input_versions"]["months"].items():
        folder = source.source / month
        folder.mkdir(parents=True)
        path = folder / "features.parquet"
        table = pa.table(
            {
                "station_no": ["101"],
                "prediction_at_kst": pa.array([0], type=pa.timestamp("us")),
                "month_of_year": pa.array([3], type=pa.uint8()),
                "season": pa.array([1], type=pa.uint8()),
            }
        )
        # 스키마 오류도 실제 파일의 체크섬으로 등록해, 해시 검사만으로는 통과하게 한다.
        if month == "2025-04":
            if issue == "missing_key":
                table = table.drop(["prediction_at_kst"])
            elif issue == "missing_selected":
                table = table.drop(["month_of_year"])
            elif issue == "dtype":
                table = table.set_column(
                    2, "month_of_year", pa.array([4], type=pa.int32())
                )
            elif issue == "order":
                table = table.select([0, 1, 3, 2])
        pq.write_table(table, path)
        info = {
            "month": month,
            "max_minutes": 120,
            "region": "seoul",
            "revision": 1,
            "schema_id": unified.digest(schema),
            "unified_schema": schema,
            "feature_groups": ["month", "season"],
            "custom_features": {},
            "missing_optional_groups": [],
            "quality_sha256": "test",
            "dataset_id": version["features"]["dataset_id"],
            "feature_id": sha256(path.read_bytes()).hexdigest(),
        }
        if month == "2025-04":
            if issue == "missing_id":
                del info["feature_id"]
            elif issue == "checksum":
                pq.write_table(
                    table.set_column(0, "station_no", pa.array(["102"])), path
                )
        if issue.startswith("append"):
            info["available_policies"] = ["T01"]
            info["target_files"] = {
                "targets_recorded.parquet": {
                    "ready": True,
                    "sha256": "recorded",
                    "target_rows": 1,
                    "rules": {},
                    "sources": [],
                },
                "targets_estimated.parquet": {"ready": False, "reason": "pending"},
            }
        raw = json.dumps(info).encode()
        (folder / "manifest.json").write_bytes(raw)
        # 구판은 처음부터 맞지 않는 명세와 파일도 각각 고정할 수 있었다.
        version["manifest_sha256"] = sha256(raw).hexdigest()
        version["features"]["sha256"] = sha256(path.read_bytes()).hexdigest()

    if issue.startswith("append"):
        entry["input_versions"] = freeze_inputs(
            Path.cwd(), datasets, source, [date(2025, 3, 1), date(2025, 4, 1)]
        )
        month = "2025-03" if issue == "append_validation" else "2025-04"
        path = source.source / month / "manifest.json"
        info = json.loads(path.read_bytes())
        info.update(available_policies=["T01", "T02"], quality_sha256="new")
        info["target_files"]["targets_estimated.parquet"] = {
            **info["target_files"]["targets_recorded.parquet"],
            "sha256": "estimated",
        }
        if issue == "append_with_evidence_change":
            info["period_evidence"] = {"2025-04-01": []}
        path.write_bytes(json.dumps(info).encode())

    trial = holdout.Trial(save())
    monkeypatch.setattr(
        experiments,
        "_policies",
        lambda *a, **kw: ({7: (None, None)}, {7: entry["policies"]["7"]}),
    )
    monkeypatch.setattr(experiments, "ModelCSource", lambda *a, **kw: source)
    monkeypatch.setattr(trial, "claim", lambda *a: pytest.fail("시험일 개봉"))
    freeze_inputs(Path.cwd(), datasets, source, [date(2025, 3, 1)])
    if message is None:
        # 추정 정답만 보완했다면 새 검증 없이 개봉 직전까지 도달한다.
        class ReachedClaim(Exception):
            pass

        def stop_at_claim(*args):
            raise ReachedClaim

        monkeypatch.setattr(trial, "claim", stop_at_claim)
        with pytest.raises(ReachedClaim):
            trial.run(Path.cwd(), None)
        return
    with pytest.raises(ValueError, match=message):
        trial.run(Path.cwd(), None)
    assert not (holdout._claims() / trial.key).exists()
    holdout.check_unused(trial.days)


@pytest.mark.parametrize(
    ("column", "replacement", "error"),
    [
        ("prediction_at_kst", None, "대여소·시각 키"),
        ("month_of_year", None, "피처 열 누락"),
        ("prediction_at_kst", "2025-04-01 00:00:00", "prediction_at_kst.*TIMESTAMP"),
        ("prediction_at_kst", 1743465600, "prediction_at_kst.*TIMESTAMP"),
        (
            "prediction_at_kst",
            datetime.fromisoformat("2025-03-31T15:00:00+00:00"),
            "prediction_at_kst.*KST",
        ),
        (
            "prediction_at_kst",
            datetime.fromisoformat("2025-04-01T00:00:00+09:00"),
            "prediction_at_kst.*KST",
        ),
    ],
    ids=["missing-key", "missing-feature", "varchar-time", "bigint-time", "utc", "kst"],
)
def test_legacy_feature_mismatch_before_claim(
    candidate, monkeypatch, monthly_model, column, replacement, error
):
    from dataclasses import replace
    from types import SimpleNamespace

    import pyarrow as pa
    import pyarrow.parquet as pq

    from ai_backend.rebalancing import experiments

    entry, save = candidate
    versions = entry["input_versions"]
    folder = Path(versions["datasets"]) / monthly_model.profile
    model = replace(
        monthly_model,
        columns=("station_no", "month_of_year"),
        manifest={"region": "seoul", "training_features": ["month"]},
    )
    source = SimpleNamespace(
        source=folder,
        model=model,
        metadata=entry["model_c"],
        columns=model.columns,
        region=holdout.get_region("seoul"),
    )
    for month, version in versions["months"].items():
        path = folder / month / "features.parquet"
        table = pq.read_table(path).append_column("month_of_year", pa.array([3]))
        if month == "2025-04":
            if replacement is None:
                table = table.drop([column])
            else:
                table = table.set_column(
                    table.schema.get_field_index(column),
                    column,
                    pa.array([replacement]),
                )
        pq.write_table(table, path)
        manifest = path.with_name("manifest.json")
        info = json.loads(manifest.read_bytes())
        info["feature_groups"] = ["month"]
        manifest.write_text(json.dumps(info), encoding="utf8")
        version["manifest_sha256"] = sha256(manifest.read_bytes()).hexdigest()
        version["features"]["sha256"] = sha256(path.read_bytes()).hexdigest()

    trial = holdout.Trial(save())
    monkeypatch.setattr(
        experiments,
        "_policies",
        lambda *a, **kw: ({7: (None, None)}, {7: entry["policies"]["7"]}),
    )
    monkeypatch.setattr(experiments, "ModelCSource", lambda *a, **kw: source)
    monkeypatch.setattr(trial, "claim", lambda *a: pytest.fail("시험일 개봉"))
    with pytest.raises(ValueError, match=error):
        trial.run(Path.cwd(), None)
    assert not (holdout._claims() / trial.key).exists()
    holdout.check_unused(trial.days)


@pytest.mark.parametrize("purpose", ["development", None])
def test_only_main_validation_can_open_final(candidate, purpose):
    entry, save = candidate
    if purpose:
        entry["purpose"] = purpose
    else:
        del entry["purpose"]
    with pytest.raises(ValueError, match="본 실험"):
        holdout.Trial(save())
    assert not (holdout._claims() / entry["run_id"]).exists()


def test_locked_dates_are_audited_before_input_access(candidate):
    from ai_backend.rebalancing import experiments
    from ai_backend.rebalancing.evaluation.validation import Settings, validate_day

    _, save = candidate
    trial = holdout.Trial(save())
    _claim(trial)
    first, second, last = trial.days
    with pytest.raises(holdout.PeriodConflict, match="이미 최종 시험"):
        experiments.run_batch(
            Path.cwd(),
            None,
            [first, second, date(2025, 4, 4)],
            [1],
            ["E"],
            ["F"],
            30000,
        )
    with pytest.raises(holdout.PeriodConflict, match="이미 최종 시험"):
        validate_day(Path.cwd(), Settings("C", last, "average", 10))
    reports = {}
    for path in holdout.get_region("seoul").directory("preflight").glob("*.json"):
        report = json.loads(path.read_bytes())
        assert report["failure"]["status"] == "conflict"
        reports[report["phase"]] = report["dates"]["2025-04"]
    assert set(reports["batch"]["excluded"]) == {str(first), str(second)}
    assert reports["batch"]["pending"] == ["2025-04-04"]
    assert list(reports["validation"]["excluded"]) == [str(last)]
