import gzip
import json
from zipfile import ZipFile

import pytest

from ai_backend.features.dataset_catalog import list_datasets, preview_row


def test_incomplete_event_xml_produces_preview_error(tmp_path):
    source = tmp_path / "events.xml"
    source.write_text("<body><items><item>", encoding="utf8")
    with pytest.raises(ValueError, match="XML"):
        preview_row(source)


def test_pressure_description_follows_selected_region():
    from ai_backend.ui.data_workspace import column_meaning

    assert "서울 108번" in column_meaning("sea_level_pressure_hpa", "seoul")
    assert "대전 133번" in column_meaning("sea_level_pressure_hpa", "daejeon")


def test_daejeon_catalog_groups_targets_and_keeps_unknown_tables(tmp_path):
    root = tmp_path / "regions/daejeon/processed/bike"
    targets = root / "targets/model_c_recorded_v1"
    for month in ("2025-12", "2026-01"):
        folder = targets / month
        folder.mkdir(parents=True)
        for name in ("targets.parquet", "manifest.json"):
            (folder / name).touch()
    (targets / "training_coverage.json").touch()
    (root / "extra.csv").touch()
    entries = list_datasets(tmp_path, tmp_path / "out", region="daejeon")
    group = next(e for e in entries if e.name == "타슈 모델 C 대여·반납 정답")
    assert group.files == tuple(sorted(targets.glob("*/targets.parquet")))
    assert group.period == "2025-12-01 ~ 2026-01-31"
    assert [e.files for e in entries if not e.registered] == [(root / "extra.csv",)]
    assert all(not e.files for e in list_datasets(tmp_path, tmp_path / "out"))


def test_daejeon_xml_and_compressed_forecast_preview(tmp_path):
    root = tmp_path / "regions/daejeon/raw"
    xml = root / "event/metro_events/snapshot_2026-12-08/2022/2022-01.xml"
    xml.parent.mkdir(parents=True)
    xml.write_text("<body><items><item><place>111</place></item></items></body>")
    forecast = root / "weather/forecast/vilage/2026/12/202612061400.zip"
    forecast.parent.mkdir(parents=True)
    payload = {"response": {"body": {"items": {"item": [{"category": "TMP"}]}}}}
    with ZipFile(forecast, "w") as archive:
        archive.writestr("66_100.json.gz", gzip.compress(json.dumps(payload).encode()))
    entries = list_datasets(tmp_path, tmp_path / "out", region="daejeon")
    assert (
        next(e.period for e in entries if forecast in e.files)
        == "2026-12-06 ~ 2026-12-06"
    )
    assert next(e for e in entries if xml in e.files).registered
    assert preview_row(xml)[1] == {"place": "111"}
    assert preview_row(forecast)[1] == {"category": "TMP"}


def test_catalog_selects_daejeon_targets_by_horizon(tmp_path):
    from ai_backend.training.prediction_horizons import PredictionHorizon

    root = tmp_path / "regions/daejeon/processed/bike/targets"
    for suffix in ("", "_120m-v2"):
        file = root / f"model_c_recorded_v1{suffix}/2025-12/targets.parquet"
        file.parent.mkdir(parents=True)
        file.touch()
    for minutes, suffix in ((60, ""), (120, "_120m-v2")):
        entries = list_datasets(
            tmp_path,
            tmp_path / "out",
            region="daejeon",
            horizon=PredictionHorizon(minutes),
        )
        assert next(
            e for e in entries if e.selection_key == "source:targets"
        ).files == (root / f"model_c_recorded_v1{suffix}/2025-12/targets.parquet",)
