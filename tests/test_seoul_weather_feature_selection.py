"""기존 월별 날씨 열을 새로 생성하지 않고 필요한 학습 열만 고른다."""

import gzip
import json
from dataclasses import replace

import pyarrow.parquet as pq
import pytest
from test_monthly_feature_selection import fixture_path, write_fixture, write_rentals

from ai_backend.features.data_versions import checksum
from ai_backend.features.dataset_catalog import output_profiles
from ai_backend.features.registry import PRECIPITATION_FILES, WEATHER_FILES
from ai_backend.flows.monthly_pipeline import MonthlyPipeline
from ai_backend.training.evaluate_model_c import evaluate_saved_model
from ai_backend.training.feature_coverage import period_report
from ai_backend.training.feature_selection import (
    SEOUL_WEATHER,
    training_columns,
    training_groups,
)
from ai_backend.training.model_c_data import feature_columns
from ai_backend.training.model_c_preparation import prepare_model_c_data
from ai_backend.training.model_catalog import read_model_run
from ai_backend.training.queue_staging import queue_staging
from ai_backend.training.train_model_c import Selection, train_model_c

BASE = ("station_no", "weekday", "slot_10min")
GRID = ("nx", "ny")
WEATHER = (
    "temperature_c",
    "precipitation_1h_mm",
    "relative_humidity_pct",
    "wind_speed_ms",
)


@pytest.mark.parametrize(
    ("groups", "weather"),
    [
        ((), ()),
        (("weather_temperature",), ("temperature_c",)),
        (
            ("weather_humidity", "weather_wind"),
            ("relative_humidity_pct", "wind_speed_ms"),
        ),
        (("weather_precipitation",), ("precipitation_1h_mm", "precipitation_type")),
        (("pressure",), ("sea_level_pressure_hpa",)),
        (("weather",), WEATHER),
    ],
)
def test_seoul_selection_keeps_grid_only_for_weather(groups, weather):
    columns = BASE + GRID + WEATHER + ("precipitation_type", "sea_level_pressure_hpa")
    manifest = {"feature_groups": ["weather", "precipitation", "pressure"]}
    assert training_columns(
        columns, manifest, training_groups(groups, "seoul"), "2024-05"
    ) == (BASE + (GRID if weather else ()) + weather)
    assert (
        training_columns(columns, {**manifest, "region": "daejeon"}, (), "2024-05")
        == BASE + GRID
    )
    with pytest.raises(ValueError, match="지원하지 않는"):
        training_groups(("weather_humidity",), "daejeon")


def test_rain_requires_both_legacy_groups_and_columns():
    group = ("weather_precipitation",)
    with pytest.raises(ValueError, match="사용할 수 없는"):
        training_columns(
            BASE + GRID + WEATHER, {"feature_groups": ["weather"]}, group, "2024-05"
        )
    with pytest.raises(ValueError, match="precipitation_type"):
        training_columns(
            BASE + GRID + WEATHER,
            {"feature_groups": ["weather", "precipitation"]},
            group,
            "2024-05",
        )


def test_existing_common_months_train_and_rescore_weather_subset(tmp_path, monkeypatch):
    drive = tmp_path / "drive"
    monkeypatch.setenv("MODUTA_MLFLOW_DIR", str(tmp_path / "tracking"))
    write_fixture(drive)
    training, validation = ("2024-05",), ("2024-06",)
    write_rentals(drive, validation[0])
    for path, header, values in (
        (WEATHER_FILES, ",".join(WEATHER), "8.5,0,62,1.2"),
        (PRECIPITATION_FILES, "precipitation_type", "0"),
    ):
        with gzip.open(
            fixture_path(drive, path.format(year=2024)), "wt", encoding="utf8"
        ) as file:
            file.write(f"observed_at_kst,nx,ny,{header}\n")
            for month in (*training, *validation):
                file.write(f"{month}-06T06:00:00+09:00,60,127,{values}\n")
    plan = MonthlyPipeline(drive, tmp_path / "sets", (), "seoul", unified_revision=1)
    for month in (*training, *validation):
        plan.generate(month)
    sources = output_profiles(plan.output)[plan.profile]
    report = period_report(plan.output / plan.profile, training, validation, "T01")
    assert set(report.weather_options()) == set(SEOUL_WEATHER)
    relevant = [
        file
        for month in sources
        for file in plan.folder(month).iterdir()
        if file.is_file()
    ]
    before = {file: checksum(file) for file in relevant}
    groups = ("weather_precipitation", "weather_temperature")
    with queue_staging(lambda: groups):
        for selected in ((), groups, ("weather_humidity",)):
            with prepare_model_c_data(
                plan.output,
                plan.profile,
                sources,
                training,
                validation,
                threads=1,
                policy="T01",
                training_features=selected,
            ) as data:
                assert set(GRID).issubset(data.columns) == bool(selected)
                assert "precipitation_type" in pq.read_schema(data.train_files[0]).names
                assert all(
                    name in data.columns
                    for key in selected
                    for fields in SEOUL_WEATHER[key].values()
                    for name in fields
                )
                assert set(BASE).issubset(data.columns)
                assert "wind_speed_ms" not in data.columns
    result = train_model_c(
        plan.datasets,
        tmp_path / "models",
        Selection(plan.profile, training, validation[0], validation[0], policy="T01"),
        settings={"rounds": 1, "num_threads": 1},
        training_features=groups,
    )
    run = read_model_run(result, "local")
    assert set(run.columns) == set(
        BASE + GRID + ("temperature_c", "precipitation_1h_mm", "precipitation_type")
    )
    assert evaluate_saved_model(run, plan.datasets, validation[0], validation[0])[
        "training_features"
    ] == list(groups)
    assert {file: checksum(file) for file in relevant} == before

    # 예전에 새 기본값 없이 저장했던 모델은 자신이 학습한 격자 열을 계속 사용한다.
    old = replace(
        run, columns=BASE + GRID, manifest={**run.manifest, "training_features": []}
    )
    month = validation[0]
    manifest = json.loads(
        (plan.folder(month) / "manifest.json").read_text(encoding="utf-8")
    )
    old.check_features(feature_columns([sources[month][0]]), month, manifest)
