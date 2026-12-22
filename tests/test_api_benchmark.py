"""서울 API 벤치마크는 임시 원장과 합성 실적으로 검사한다."""

import asyncio
from datetime import datetime, timedelta

import pandas as pd
import pytest

from ai_backend.api import benchmark
from ai_backend.rebalancing.adapters.seoul import KST, _recent
from ai_backend.rebalancing.evaluation import holdout


def test_measure_guards_before_input_and_keeps_failed_attempt(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MODUTA_RL_STATE_DIR", str(tmp_path / "state"))
    claims = holdout._claims()
    claims.mkdir(parents=True)
    (claims / "2025-08-01.lock").touch()
    start = datetime(2025, 8, 1, 8, tzinfo=KST)

    def fail(drive, at):
        assert holdout._usage(claims) == {"2025-08-02": ["api-benchmark"]}
        raise OSError("자료 누락")

    monkeypatch.setattr(benchmark, "_network", fail)
    with pytest.raises(ValueError, match="최종 시험"):
        asyncio.run(benchmark.measure(None, tmp_path, "001", start, 1))
    with pytest.raises(ValueError, match="같은 날짜"):
        asyncio.run(benchmark.measure(None, tmp_path, "001", start, 100))
    assert not holdout._usage(claims)
    with pytest.raises(OSError, match="자료 누락"):
        asyncio.run(
            benchmark.measure(None, tmp_path, "001", start + timedelta(days=1), 1)
        )
    assert holdout._usage(claims) == {"2025-08-02": ["api-benchmark"]}


@pytest.mark.parametrize("month", [1, 8])
@pytest.mark.parametrize("minute", [0, 10, 50, 60])
def test_recent_uses_half_open_hour_across_months(tmp_path, month, minute):
    root = tmp_path / "processed/bike/seoul/rental_10min"
    root.mkdir(parents=True)
    start = datetime(2025, month, 1) + timedelta(minutes=minute)
    times = pd.date_range(end=start, periods=8, freq="10min")
    frame = pd.DataFrame(
        {
            "station_no": "101",
            "bucket_start_kst": times,
            "rental_count": range(8),
            "return_count": 0,
        }
    )
    for name, rows in frame.groupby(times.strftime("%Y-%m")):
        rows.to_parquet(root / f"{name}.parquet")
    slots = _recent(tmp_path, start)["101"]
    assert {s: u.rentals for s, u in slots.items()} == {
        i * 600: 7 - i for i in range(1, 7)
    }
    assert all(u.returns == 0 for u in slots.values())


def test_single_probe_does_not_count_as_combined_verification():
    full = {
        "plan": "FULL_PLAN",
        "published": True,
        "predictions": 1,
        "attempts": [{"seconds": 0.4, "response_bytes": 90}],
        "total_seconds": 2,
        "centers": [{"status": "ok", "seconds": 0.1, "over_budget": False}],
    }
    one = benchmark._report([full])
    assert one["passed"] and not one["combined_passed"]
    # 센터 계획이 빠져 계속 전체 계획을 요청한 경우
    missing = benchmark._report([full] * 6)
    assert missing["summary"]["TRUCK_TARGETS"] == {"requests": 0, "within_limits": None}
    assert not missing["passed"] and not missing["combined_passed"]
    targets = {**full, "plan": "TRUCK_TARGETS"}
    failed = benchmark._report([full, {**targets, "published": False}])
    assert failed["summary"]["TRUCK_TARGETS"]["within_limits"] is False
    assert not failed["passed"]
    ok = benchmark._report([full, targets])
    assert ok["passed"] and ok["combined_passed"]
