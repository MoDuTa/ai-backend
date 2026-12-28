"""고정 모델 C의 동적 입력을 저장 예측·마감 시각·지역별 이웃 기준과 대조한다."""

from dataclasses import replace
from datetime import datetime, timedelta
from hashlib import sha256
from types import SimpleNamespace

import duckdb
import lightgbm as lgb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ai_backend.features.registry import STATION_SNAPSHOTS
from ai_backend.rebalancing.contracts import NetworkSnapshot, StationState, Usage
from ai_backend.rebalancing.day_cache import DayCache
from ai_backend.rebalancing.engine import SimulationEngine, Trip
from ai_backend.rebalancing.evaluation.dynamic import DynamicForecast
from ai_backend.rebalancing.evaluation.periods import KST, PeriodConflict
from ai_backend.rebalancing.evaluation.supervised import fixed_forecasts
from ai_backend.training.model_c_data import encoded_sql
from ai_backend.training.model_c_metrics import ScoringFeatures, lightgbm_scoring
from ai_backend.training.prediction_horizons import PredictionHorizon

AT = datetime(2025, 7, 2, tzinfo=KST)
M = timedelta(minutes=1)
TARGETS = PredictionHorizon(120).targets
A = StationState("1", None, 12, 5, True, usage_history=(Usage(0, 0),) * 6)


def predictor(
    db, path, columns, data, *, region="seoul", versions=(), lead=0, scorer=None
):
    if scorer is None:
        fields, joins = encoded_sql(columns, {})
        scorer = ScoringFeatures(
            fields,
            joins,
            len(columns),
            lambda batch: {
                target: np.nan_to_num(batch.column(0).to_numpy(zero_copy_only=False))
                for target in TARGETS
            },
        )
    return DynamicForecast(
        db,
        path,
        AT.date(),
        scorer,
        TARGETS,
        columns,
        {"region": region, "feature_period": {"lead_minutes": lead}},
        data,
        {"source_versions": versions},
    )


def test_six_boosters_match_then_follow_simulation_only(tmp_path):
    columns = ("rental_last_10m", "slot_10min")
    matrix = np.array([[i % 2, i // 2] for i in range(40)], np.float32)
    models = {
        key: lgb.train(
            {
                "num_threads": 1,
                "verbosity": -1,
                "min_data_in_leaf": 1,
                "learning_rate": 0.5,
            },
            lgb.Dataset(
                matrix, label=matrix[:, 0] * (i + 1), feature_name=list(columns)
            ),
            num_boost_round=3,
        )
        for i, key in enumerate(TARGETS)
    }
    scorer = lightgbm_scoring(*encoded_sql(columns, {}), 2, models, 1)
    path = tmp_path / "features.parquet"

    def write(last):
        pq.write_table(
            pa.table(
                {
                    "station_no": ["001"] * 3,
                    "prediction_at_kst": [
                        AT.replace(tzinfo=None) + i * 10 * M for i in range(3)
                    ],
                    "rental_last_10m": [0, last, last],
                    "slot_10min": [0, 1, 2],
                }
            ),
            path,
        )

    with duckdb.connect() as db:
        write(1)
        saved = fixed_forecasts(
            db, path, AT.date(), scorer, TARGETS, allow_recovery=True
        )
        forecast = predictor(db, path, columns, tmp_path, scorer=scorer)
        write(999)
        changed = predictor(db, path, columns, tmp_path, scorer=scorer)
    # 첫 시각의 동일 입력은 기존 LightGBM 일괄 추론과 동일하다.
    initial = NetworkSnapshot(AT, (A,))
    engines = [
        SimulationEngine(initial, trips, predictor=forecast)
        for trips in ([], [Trip("ride", AT + M, AT + 24 * M, "1", "1")])
    ]
    for engine in engines:
        assert engine.observe().forecasts == saved[0]
        engine.step()
    idle, busy = (e.observe() for e in engines)
    assert busy.forecasts == saved[1] and idle.forecasts != busy.forecasts
    assert busy.projections["1"].after_120m is not None
    assert changed.predict(busy.snapshot, full_plan=False) == busy.forecasts
    assert forecast.predict(idle.snapshot, full_plan=False) == idle.forecasts
    assert forecast.covered_slots({"1"}) == (3, 1)
    # 여러 학습일을 임시 파일에 넣어도 지역별 모델 함수는 메모리에 한 번만 유지한다.
    with DayCache([AT.date(), (AT + timedelta(days=1)).date()]) as store:
        store.add(AT.date(), SimpleNamespace(initial=initial), forecast)
        _, restored = store.get(AT.date())
        assert (
            restored.scorer is scorer
            and restored.predict(busy.snapshot, full_plan=False) == busy.forecasts
        )


def test_same_requests_with_mileage_change_next_forecast(tmp_path):
    from ai_backend.rebalancing.contracts import Mileage, StationAction
    from ai_backend.rebalancing.engine import CitizenResponse, ReturnOption

    path = tmp_path / "features.parquet"
    pq.write_table(
        pa.table(
            {
                "station_no": ["1", "2"] * 2,
                "prediction_at_kst": [
                    AT.replace(tzinfo=None) + i * 10 * M
                    for i in range(2)
                    for _ in range(2)
                ],
            }
        ),
        path,
    )
    with duckdb.connect() as db:
        model = predictor(db, path, ("rental_last_10m",), tmp_path)
    initial = NetworkSnapshot(AT, (A, replace(A, station_no="2")))

    def run(actions):
        engine = SimulationEngine(
            initial,
            [Trip("same", AT + M, AT + 20 * M, "1", "2")],
            predictor=model,
            response=CitizenResponse(intercept=100, awareness=1),
            return_options={"1": [ReturnOption.from_meters("2", 100)]},
        )
        before = engine.observe()
        engine.step(actions)
        after = engine.observe()
        assert before.ranges == after.ranges
        return [after.forecasts[k].first_30m.rentals for k in ("1", "2")]

    assert run({}) == [1, 0]
    assert run({"2": StationAction(Mileage.RENTAL_100)}) == [0, 1]
    assert run({}) == [1, 0]


def test_two_minute_boundary_and_key_order(tmp_path):
    path = tmp_path / "features.parquet"
    pq.write_table(
        pa.table(
            {
                "station_no": ["ST02", "ST01"] * 3,
                "prediction_at_kst": [
                    AT.replace(tzinfo=None) + i * 10 * M
                    for i in range(3)
                    for _ in range(2)
                ],
            }
        ),
        path,
    )
    with duckdb.connect() as db:
        model = predictor(
            db, path, ("rental_last_10m",), tmp_path, region="daejeon", lead=2
        )
    initial = NetworkSnapshot(
        AT, tuple(replace(A, station_no=id) for id in ["ST02", "ST01"])
    )
    with pytest.raises(PeriodConflict):
        model.predict(initial, full_plan=True)
    engines = [
        SimulationEngine(initial, trips, predictor=model, lead_minutes=2)
        for trips in ([], [Trip("ride", AT + 9 * M, AT + 30 * M, "ST02", "ST01")])
    ]
    for e in engines:
        e.step()
    assert engines[0].observe().forecasts == engines[1].observe().forecasts
    for e in engines:
        e.step()
    assert engines[1].observe().forecasts["ST02"].first_30m.rentals == 1
    assert engines[1].observe().forecasts["ST01"].first_30m.rentals == 0


def test_neighbor_mapping_t4_direction_missing_and_versions(tmp_path):
    root = tmp_path / "processed/bike/seoul"
    versions = []

    def save(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, str):
            path.write_text(data, encoding="utf8")
        else:
            pq.write_table(pa.Table.from_pylist(data), path)
        versions.append(
            {
                "path": path.relative_to(tmp_path).as_posix(),
                "sha256": sha256(path.read_bytes()).hexdigest(),
            }
        )

    save(
        tmp_path / STATION_SNAPSHOTS,
        "snapshot_month,portal_modified_date,station_no,nx,ny\n2024-12,2025-01-01,001,1,2\n",
    )
    link = {"station_no": "001", "neighbor_station_no": "002", "is_default": True}
    save(
        root / "mappings/sd/2024-12.parquet",
        [
            dict(
                link,
                snapshot_month="2024-12",
                available_from=AT.replace(month=6).date(),
            )
        ],
    )
    save(root / "mappings/od/2025-07.parquet", [dict(link, apply_month="2025-07")])
    dc = root / "mappings/dc/2025-07/neighbors.parquet"
    save(
        dc,
        [
            dict(link, apply_month="2025-07", direction="rental"),
            {
                **link,
                "apply_month": "2025-07",
                "direction": "return",
                "neighbor_station_no": "3",
            },
        ],
    )
    columns = (
        "rental_last_10m",
        "sd_return_sum_10m",
        "od_rental_sum_10m",
        "dc_rental_sum_10m",
        "dc_return_sum_10m",
        "nd_dc_return_active_neighbors_10m",
        "nd_sd_mapped_neighbors",
        "nd_sd_active_neighbors_10m",
        "nd_od_return_sum_10m",
        "recorded_slots_30m",
        "recorded_return_last_30m",
    )
    path = tmp_path / "features.parquet"
    pq.write_table(
        pa.table({"station_no": ["1"], "prediction_at_kst": [AT.replace(tzinfo=None)]}),
        path,
    )
    with duckdb.connect() as db:
        forecast = predictor(db, path, columns, tmp_path, versions=versions)
        from ai_backend.rebalancing.evaluation.dynamic_features import load_relations

        first = AT.replace(day=1)
        for group, expected in [
            (("sd_return_sum_10m",), AT.replace(month=6)),
            (columns, first),
        ]:
            _, _, available = load_relations(
                db,
                tmp_path,
                {"source_versions": versions},
                first.date(),
                "seoul",
                group,
                {"1": 0},
            )
            assert available == expected
        dc.write_bytes(b"changed")
        with pytest.raises(ValueError, match="변경"):
            predictor(db, path, columns, tmp_path, versions=versions)
    b = replace(A, station_no="2", usage_history=(Usage(0, 2),))
    c = replace(A, station_no="3", usage_history=(Usage(),))
    keys, batch = forecast.batch(NetworkSnapshot(AT, (c, A, b)))
    assert keys == ["1"]
    assert list(batch.to_pylist()[0].values()) == [
        0,
        2,
        0,
        0,
        None,
        0,
        1,
        1,
        2,
        0,
        None,
    ]
    _, batch = forecast.batch(
        NetworkSnapshot(AT, (replace(b, usage_history=(Usage(0, 0),)), A, c))
    )
    assert list(batch.to_pylist()[0].values()) == [
        0,
        0,
        0,
        0,
        None,
        0,
        1,
        0,
        None,
        0,
        None,
    ]


@pytest.mark.parametrize(
    ("region", "column"), [("seoul", "bus_avg_boardings"), ("daejeon", "temperature_c")]
)
def test_mixed_inputs_use_simulated_history_and_frozen_external(
    tmp_path, region, column
):
    from ai_backend.rebalancing.evaluation.periods import InsufficientInput

    path = tmp_path / "features.parquet"
    columns = ("rental_last_10m", column, "weekday")
    key = "1" if region == "seoul" else "ST12"
    data = {
        "station_no": [key],
        "prediction_at_kst": [AT.replace(tzinfo=None)],
        "rental_last_10m": [999],
        column: [3.5],
        "weekday": [3],
    }
    with duckdb.connect() as db:
        pq.write_table(pa.table(data), path)
        forecast = predictor(db, path, columns, tmp_path, region=region)
        assert forecast.metadata["external_columns"] == [column]
        for count in (0, 4):
            state = replace(A, station_no=key, usage_history=(Usage(count, 0),))
            _, batch = forecast.batch(NetworkSnapshot(AT, (state,)))
            assert tuple(batch.column_names) == columns
            assert [batch.column(i)[0].as_py() for i in range(3)] == [count, 3.5, 3]
        data[column] = [None]
        pq.write_table(pa.table(data), path)
        with pytest.raises(InsufficientInput, match=column):
            predictor(db, path, columns, tmp_path, region=region)
