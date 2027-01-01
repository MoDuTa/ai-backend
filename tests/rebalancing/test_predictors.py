"""예측 구간, 월 경계와 관측 누락을 실제 엔진 및 작은 서울 프로필로 검증한다."""

import json
import subprocess
import sys
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ai_backend.features.registry import RENTAL_PROFILE
from ai_backend.rebalancing.adapters.seoul_average import load_seoul_average
from ai_backend.rebalancing.contracts import (
    Demand,
    NetworkSnapshot,
    StationForecast,
    StationState,
)
from ai_backend.rebalancing.engine import SimulationEngine
from ai_backend.rebalancing.predictors import (
    FixedDemandPredictor,
    HistoricalAveragePredictor,
)

DAY = date(2024, 3, 31)  # 일요일이자 월말
AT = datetime(2024, 3, 31, 8, tzinfo=timezone(timedelta(hours=9)))
A = StationState("1", None, 10, 0, True)
B = replace(A, station_no="2", inventory=9)
CITY = NetworkSnapshot(AT, (A, B))
ZERO = Demand(0, 0)
FORECAST = StationForecast(Demand(1, 2), Demand(0, 3), Demand(4, 1))


def test_predictors_are_independent_of_platform():
    src = Path(__file__).resolve().parents[2] / "src"
    code = f"""
import sys
sys.path.insert(0, {str(src)!r})
from ai_backend.rebalancing.predictors import FixedDemandPredictor, HistoricalAveragePredictor
assert not [m for m in sys.modules if m.startswith('ai_backend.') and m.split('.')[1] != 'rebalancing']
"""
    subprocess.run([sys.executable, "-I", "-S", "-c", code], check=True)


def test_fixed_supports_shared_and_station_specific_forecasts():
    values = {"2": StationForecast(ZERO, ZERO)}
    fixed = FixedDemandPredictor(FORECAST, by_station=values)
    values.clear()
    engine = SimulationEngine(CITY, [], predictor=fixed)
    assert engine.step().plan.decision.observation.forecasts == {
        "1": FORECAST,
        "2": StationForecast(ZERO, ZERO),
    }
    assert engine.observe().forecasts["1"] == replace(FORECAST, last_60m=None)
    assert (
        FixedDemandPredictor(by_station={"001": FORECAST}).predict(CITY, full_plan=True)
        == {}
    )


def test_ineligible_sites_remain_in_snapshot_without_predictions():
    city = NetworkSnapshot(
        AT,
        (
            A,
            replace(B, inventory=None),
            replace(B, station_no="3", operating=False),
            replace(B, station_no="4", capacity=0),
        ),
    )
    rows = [(s.station_no, 7, i, ZERO) for s in city.stations for i in range(48, 60)]
    for predictor in (
        FixedDemandPredictor(FORECAST),
        HistoricalAveragePredictor(DAY, rows),
    ):
        assert set(predictor.predict(city, full_plan=True)) == {"1"}
    assert len(city.stations) == 4


def test_ten_minute_shift_and_non_cumulative_windows():
    predictor = HistoricalAveragePredictor(
        DAY, [("1", 7, slot, Demand((slot - 48) * 0.5, 1)) for slot in range(48, 60)]
    )
    engine = SimulationEngine(CITY, [], predictor=predictor)
    first = engine.step().plan.decision.observation
    assert first.forecasts == {
        "1": StationForecast(Demand(1.5, 3), Demand(6, 3), Demand(25.5, 6))
    }
    assert engine.observe().forecasts == {
        "1": StationForecast(Demand(3, 3), Demand(7.5, 3))
    }


@pytest.mark.parametrize("missing", [48, 50, 51, 53, 54, 59])
def test_gaps_do_not_become_zero(missing):
    rows = [("1", 7, i, ZERO) for i in range(48, 60) if i != missing]
    result = HistoricalAveragePredictor(DAY, rows).predict(CITY, full_plan=True)
    assert result == ({} if missing < 54 else {"1": StationForecast(ZERO, ZERO)})


def write_profile(
    root,
    rows,
    *,
    month="2024-03",
    start="2024-01-05",
    end="2024-03-01",
    basis="recorded",
):
    path = root / RENTAL_PROFILE.format(month=month)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = (
        "station_no",
        "weekday",
        "slot_10min",
        "sample_count",
        "avg_rental_10min",
        "avg_return_10min",
    )
    table = pa.table(dict(zip(columns, zip(*rows, strict=True), strict=True)))
    info = {"start": start, "end_exclusive": end, "basis": basis}
    pq.write_table(
        table.replace_schema_metadata({"rental_profile": json.dumps(info)}), path
    )
    return path


def test_sunday_month_end_uses_only_frozen_profile_even_after_file_changes(tmp_path):
    rows = [("001", 7, 143, 2, 2.5, 0.5)] + [
        ("1", 1, i, 4, 1.0, 0.5) for i in range(11)
    ]
    write_profile(tmp_path, rows)
    write_profile(
        tmp_path,
        [("1", 1, i, 1, 99, 99) for i in range(11)],
        month="2024-04",
        start="2024-03-01",
        end="2024-04-01",
    )
    predictor = load_seoul_average(tmp_path, DAY)
    write_profile(tmp_path, [("1", 7, 143, 1, 100, 100)])
    late = replace(CITY, at=AT.replace(hour=23, minute=50))
    assert predictor.predict(late, full_plan=True) == {
        "1": StationForecast(Demand(4.5, 1.5), Demand(3, 1.5), Demand(6, 3))
    }
    with pytest.raises(ValueError, match="날짜"):
        predictor.predict(
            replace(late, at=late.at + timedelta(minutes=10)), full_plan=False
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"end": "2024-03-02"},
        {"end": "2024-02-01"},
        {"start": "2024-01-04"},
        {"basis": "estimated"},
    ],
)
def test_rejects_wrong_profile_period_and_evidence(tmp_path, overrides):
    write_profile(tmp_path, [("1", 7, 48, 1, 1, 0)], **overrides)
    with pytest.raises(ValueError, match="집계 기간"):
        load_seoul_average(tmp_path, DAY)


def test_negative_recorded_average_is_invalid(tmp_path):
    write_profile(tmp_path, [("1", 7, 48, 1, -1, 0)])
    with pytest.raises(ValueError, match="음수"):
        load_seoul_average(tmp_path, DAY)


def test_missing_file_and_duplicate_normalized_slots(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_seoul_average(tmp_path, DAY)
    write_profile(tmp_path, [("001", 7, 48, 1, 1, 0), ("1", 7, 48, 1, 2, 3)])
    with pytest.raises(ValueError, match="중복"):
        load_seoul_average(tmp_path, DAY)


@pytest.mark.parametrize("bad_slot", [(0, 1, 1), (2, None, 1), (2, 1, None)])
def test_empty_samples_and_missing_directions_are_not_observed_zero(tmp_path, bad_slot):
    rows = [("1", 7, i, 2, 0, 0) for i in range(48, 54)]
    rows += [("2", 7, i, 2, 0, 0) for i in range(48, 53)]
    write_profile(tmp_path, [*rows, ("2", 7, 53, *bad_slot)], basis="confirmed")
    result = load_seoul_average(tmp_path, DAY).predict(CITY, full_plan=False)
    assert result == {"1": StationForecast(ZERO, ZERO)}


def test_backfill_prefers_exact_then_same_day_type_then_weighted_all_days(tmp_path):
    rows = [
        ("001", 7, 48, 1, 0, 0),  # 일요일에 실제 0건을 관측했다.
        ("1", 6, 48, 8, 90, 90),
        ("1", 7, 49, 0, 0, 0),
        ("1", 6, 49, 1, 4, 1),  # 주말 자료가 평일보다 우선한다.
        ("1", 5, 49, 8, 90, 90),
        ("1", 1, 50, 1, 2, 1),
        ("1", 2, 50, 3, 4, 3),  # 전체 요일 가중 평균 3.5, 2.5
        ("2", 6, 50, 8, 90, 90),
    ]
    rows.extend(("1", 6, i, 1, 0, 0) for i in range(51, 60))
    write_profile(tmp_path, rows)
    predictor = load_seoul_average(tmp_path, DAY)
    assert predictor.predict(CITY, full_plan=True) == {
        "1": StationForecast(Demand(7.5, 3.5), ZERO, ZERO)
    }
    write_profile(tmp_path, rows[::-1])
    assert (
        load_seoul_average(tmp_path, DAY).profiles_sha256 == predictor.profiles_sha256
    )


def test_backfill_crosses_to_weekdays_without_next_month_or_future_data(tmp_path):
    rows = [("1", 6, 143, 1, 1, 2)]
    for slot in range(11):
        rows.extend(
            [
                ("1", 2, slot, 1, 1, 0),
                ("1", 5, slot, 3, 3, 2),
                ("1", 7, slot, 8, 99, 99),
            ]
        )
    write_profile(tmp_path, rows)
    late = replace(CITY, at=AT.replace(hour=23, minute=50))
    assert load_seoul_average(tmp_path, DAY).predict(late, full_plan=True) == {
        "1": StationForecast(Demand(6, 5), Demand(7.5, 4.5), Demand(15, 9))
    }


@pytest.mark.parametrize("weekday,slot", [(0, 48), (8, 48), (1, -1), (1, 144)])
def test_invalid_backfill_keys_do_not_select_another_slot(tmp_path, weekday, slot):
    write_profile(tmp_path, [("1", weekday, slot, 1, 2, 1)])
    with pytest.raises(ValueError, match="시간 키"):
        load_seoul_average(tmp_path, DAY)


def test_seoul_api_uses_average_without_model_c_and_freezes_version(tmp_path):
    from fastapi.testclient import TestClient

    from ai_backend.api.seoul import seoul_app

    pairs = json.loads(
        (Path(__file__).parents[1] / "fixtures/prediction_api_v1.json")
        .read_bytes()
        .replace(b"2027-01-09", b"2024-03-31")
    )
    config = {"drive": tmp_path, "day": DAY, "tenant_id": "001", "predictor": "average"}
    url = "/api/v1/tenants/001/predict"
    # 토요일 실적으로 일요일을 보완한다. 이 폴더에는 모델과 월별 학습셋이 없다.
    rows = [("101", 6, i, 3, 0.5, 1.0) for i in range(48, 60)]
    write_profile(tmp_path, rows)
    original_version = (
        f"past-avg-v2/{DAY}/{load_seoul_average(tmp_path, DAY).profiles_sha256}"
    )
    expected_version = f"ml-{sha256(original_version.encode()).hexdigest()[:32]}"
    with TestClient(seoul_app(**config)) as client:
        full = client.post(url, json=pairs["full"]["request"]).json()
        assert full["forecastVersion"] == expected_version
        assert full["policyVersion"] is None
        assert full["stations"][0]["predictions"]["120"] == {
            "rental": 6,
            "return": 12,
            "inventory": 8,
        }
        assert full["centers"][0]["stations"][0]["stationId"] == "101"
        write_profile(tmp_path, rows[:-1])
        assert client.post(url, json=pairs["full"]["request"]).json() == full
    with TestClient(seoul_app(**config)) as client:
        # 마지막 한 칸이 없어서 전체 계획에는 부족하지만 60분 갱신은 제공할 수 있다.
        missing = client.post(url, json=pairs["full"]["request"]).json()
        assert (
            missing["forecastVersion"] is None
            and missing["stations"][0]["predictions"] is None
        )
        target = client.post(url, json=pairs["targets"]["request"]).json()
        assert set(target["stations"][0]["predictions"]) == {"30", "60"}
        assert target["forecastVersion"] != full["forecastVersion"]
        assert target["centers"] == []


@pytest.mark.parametrize(
    "kind,model",
    [(None, None), ("average", Path("model")), ("model-c", None), ("unknown", None)],
)
def test_seoul_api_rejects_ambiguous_or_missing_predictor(tmp_path, kind, model):
    from ai_backend.api.seoul import seoul_app

    with pytest.raises(ValueError, match="model-c"):
        seoul_app(
            drive=tmp_path, day=DAY, tenant_id="001", predictor=kind, model_c=model
        )


@pytest.mark.parametrize(
    "args,expected",
    [
        (["--predictor", "average"], ("average", None)),
        (["--model-c", "model"], (None, Path("model"))),
        (["--predictor", "model-c", "--model-c", "model"], ("model-c", Path("model"))),
    ],
)
def test_seoul_cli_forwards_prediction_choice(tmp_path, monkeypatch, args, expected):
    import uvicorn

    from ai_backend.api import seoul

    selected = {}
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "seoul",
            "--drive-root",
            str(tmp_path),
            "--day",
            DAY.isoformat(),
            "--tenant-id",
            "001",
            *args,
        ],
    )
    monkeypatch.setattr(seoul, "seoul_app", lambda **kwargs: selected.update(kwargs))
    server = {}
    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: server.update(kwargs))
    seoul.main()
    assert server["host"] == "127.0.0.1"
    assert (selected["predictor"], selected["model_c"]) == expected
