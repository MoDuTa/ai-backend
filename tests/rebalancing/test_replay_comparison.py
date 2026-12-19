"""같은 날짜·수요의 누적 지표와 미사용 시험의 단일 실행을 검사한다."""

import json
from datetime import date
from hashlib import sha256

import pytest

from ai_backend.rebalancing.adapters.seoul_average import AVERAGE_VERSION
from ai_backend.rebalancing.evaluation import holdout
from ai_backend.rebalancing.evaluation import replay_comparison as rc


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

    def read(key, region):
        return ({"day": key}, None, None, None)

    monkeypatch.setattr(rc, "read_replay", read)
    with pytest.raises(ValueError, match="날짜"):
        rc.compare_replays("a", "b")


def test_legacy_replay_has_a_hard_rack_limit(monkeypatch):
    def read(key, region):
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
def candidate(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    key = "a" * 32
    folder = holdout.batches() / key
    folder.mkdir(parents=True)
    training = [f"2025-02-{d:02}" for d in range(1, 15)]
    pair = {
        k: {"run_id": k, "steps": 1440, "spec": {"inputs": {"days": training}}}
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
        "daily_budget": 30000,
        "policies": {"7": pair},
        "model_c": {
            "training_months": ["2025-01"],
            "validation_months": [],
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
                    "daily_budget",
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


@pytest.mark.parametrize("broken", [True, False])
def test_frozen_batch_uses_only_reserved_dates_once(candidate, monkeypatch, broken):
    pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    from collections import Counter

    from ai_backend.rebalancing import experiments, policy_checkpoints

    entry, save = candidate
    trial = holdout.Trial(save())
    executed = []

    class Source:
        metadata = entry["model_c"]

        def __init__(self):
            self.months = {}

        def __call__(self, day):
            executed.append(day.isoformat())
            assert (holdout._claims() / trial.key / "candidate.json").is_file()
            if broken:
                raise RuntimeError("중단")
            return object()

    def restore(e, f, days, *, region, frozen):
        assert region == "seoul"
        assert (e, f, frozen) == (["E"], ["F"], {"E": 1440, "F": 1440})
        return {7: (None, None)}, {7: entry["policies"]["7"]}

    def simulate(day, *args, **kwargs):
        return {"date": day.isoformat(), "citizen_seed": kwargs["seed"]}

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
    monkeypatch.setattr(policy_checkpoints, "_code_hash", lambda: "v1")
    monkeypatch.setattr(experiments, "ModelCSource", lambda *args, **kwargs: Source())
    monkeypatch.setattr(
        "ai_backend.rebalancing.adapters.seoul.load_seoul_day",
        lambda root, day, cache: day,
    )
    monkeypatch.setattr(
        "ai_backend.rebalancing.adapters.seoul_average.load_seoul_average",
        lambda *_: object(),
    )
    monkeypatch.setattr(experiments, "run_cases", simulate)
    monkeypatch.setattr(experiments, "summarize_case", summarize)
    if broken:
        with pytest.raises(RuntimeError, match="중단"):
            trial.run(holdout.batches(), None)
        assert (holdout._claims() / trial.key / "FAILED").exists()
        assert not (holdout.batches() / trial.output).exists()
    else:
        trial.run(holdout.batches(), None)
        saved = holdout.summary(trial.output)
        assert saved["phase"] == "final" and saved["candidate"] == trial.key
        assert saved["test_dates"] == executed == entry["reserved_test_dates"]
        assert saved["decision"]["verdict"] == "미통과"
        assert not saved["validation_dates"]
        assert holdout.blockers(saved)
    with pytest.raises(ValueError, match="최종 시험"):
        holdout.Trial(trial.key)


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
