"""작은 실제 LightGBM 여섯 개에서 정책 학습, 재개와 별도 날짜 검증까지 확인한다."""

import json
from datetime import date, datetime, timedelta, timezone
from threading import Event

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_prediction_horizons import make_month

from ai_backend.features.dataset_catalog import shared_training_dir
from ai_backend.rebalancing import date_split_sharing
from ai_backend.rebalancing.adapters.base import CityDay
from ai_backend.rebalancing.contracts import NetworkSnapshot, StationState, Usage
from ai_backend.rebalancing.date_split import DateRole, DateSplit, SplitDay
from ai_backend.rebalancing.evaluation.recording import read_diagnostics
from ai_backend.rebalancing.evaluation.validation import Settings, validate_day
from ai_backend.rebalancing.experiment_settings import Experiment
from ai_backend.training.prediction_horizons import PredictionHorizon
from ai_backend.training.train_model_c import Selection, train_model_c
from ai_backend.ui.rl_runs import RunRequest, list_runs, prediction_models
from ai_backend.ui.rl_training import train_region


@pytest.mark.parametrize("mixed", [False, True])
def test_real_boosters_to_mileage_policy(tmp_path, monkeypatch, mixed):
    pytest.importorskip("gymnasium")
    pytest.importorskip("torch")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    drive = tmp_path / "drive"
    models = tmp_path / "models"
    horizon = PredictionHorizon(120)
    root = horizon.dataset_root(shared_training_dir(drive))

    def add_inputs(path):
        if mixed:
            table = pq.read_table(path)
            # 월별 교통 평균은 고정하고, 직전 실적은 시뮬레이터에서 다시 만든다.
            table = table.append_column(
                "bus_avg_boardings", pa.array([4.0] * len(table))
            )
            table = table.append_column("rental_last_10m", pa.array([1.0] * len(table)))
            pq.write_table(table, path)

    for month, last in [(1, 31), (2, 29)]:
        path, _ = make_month(root, datetime(2024, month, last, 21), horizon.targets)
        add_inputs(path)
    train_model_c(
        root,
        models,
        Selection("features-base", ("2024-01",), "2024-02", "2024-02", 120),
        settings={"rounds": 2, "num_threads": 1, "min_data_in_leaf": 2},
        tracking_dir=tmp_path / "tracking",
    )
    labels, paths = prediction_models(models, drive, "seoul")
    [key] = labels
    # 3월에는 정답을 제공하지 않는다. 모든 정책 입력은 같은 피처 사본에서 읽는다.
    march = root / "features-base" / "2024-03"
    march.mkdir()
    (march / "manifest.json").write_text(
        json.dumps({"month": "2024-03", "max_minutes": 120, "dataset_id": "sample"}),
        "utf8",
    )
    stations = tuple(
        StationState(str(i), None, 20, 5, True, usage_history=(Usage(0, 0),) * 6)
        for i in range(1, 7)
    )
    rows = [
        (s.station_no, datetime(2024, 3, 1) + timedelta(minutes=10 * i), i % 144)
        for s in stations
        for i in range(432)
    ]
    pq.write_table(
        pa.table(
            dict(
                zip(
                    ("station_no", "prediction_at_kst", "slot_10min"),
                    zip(*rows, strict=True),
                    strict=True,
                )
            )
        ),
        march / "features.parquet",
    )

    add_inputs(march / "features.parquet")

    def load_day(drive, day, cache):
        initial = NetworkSnapshot(
            datetime.combine(day, datetime.min.time(), timezone(timedelta(hours=9))),
            stations,
        )
        return CityDay(
            "2024-02",
            initial,
            {s.station_no: (37.55, 127 + i / 100) for i, s in enumerate(stations)},
            (),
            (),
            frozenset(),
            {},
            {},
            0,
            (),
        )

    monkeypatch.setattr(
        "ai_backend.rebalancing.adapters.seoul.load_seoul_day", load_day
    )
    experiment = Experiment(failures=7, speed_kmh=16)
    request = RunRequest(
        "bridge",
        "E",
        date(2024, 3, 1),
        date(2024, 3, 3),
        42,
        2,
        model_id=key,
        models_dir=models,
        experiment=experiment,
        selected_days=(date(2024, 3, 1), date(2024, 3, 3)),
    )
    day = date(2024, 3, 2)
    split = DateSplit(
        "seoul",
        "v001",
        request.first,
        request.last,
        (
            SplitDay(request.first, DateRole.TRAIN),
            SplitDay(day, DateRole.VALIDATION),
            SplitDay(request.last, DateRole.TRAIN),
        ),
    )
    monkeypatch.setattr(date_split_sharing, "load_registered_split", lambda *_: split)
    date_split_sharing.publish_date_split(drive, split)

    def run(req):
        train_region(drive, req, lambda **row: None, Event())
        [record], errors = list_runs()
        assert not errors and record.spec["predictor_version"] == "model-c:" + key
        for day in record.spec["inputs"]["days"].values():
            assert day["forecast_inference"] == "dynamic-v1"
            assert day["lead_minutes"] == experiment.lead_minutes
        return record

    saved = run(request)
    saved = run(saved.request(4, models_dir=models))
    assert saved.steps == 4
    checkpoint = (saved.run_id, 4, saved.checksum)
    with pytest.raises(ValueError, match="동일한 모델"):
        validate_day(drive, Settings("E", day, "average", 10), checkpoint=checkpoint)
    result = validate_day(
        drive,
        Settings("E", day, "model-c", 10, experiment=experiment),
        model=(paths[key], key),
        checkpoint=checkpoint,
    )
    summary, _ = read_diagnostics(result)
    assert summary["active"] == 6 * 144
