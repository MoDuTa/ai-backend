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


@pytest.mark.parametrize("source", ["targets", "id_targets"])
@pytest.mark.parametrize("with_identity", [True, False])
@pytest.mark.parametrize("subdir", ["alternate", "bike/alternate", "bike/station_rekey_v1/alternate"])
def test_long_targets_keep_alternate_registered_paths_outside_release(
    tmp_path, source, with_identity, subdir
):
    from ai_backend.features.daejeon_monthly import source_path
    from ai_backend.features.drive_catalog import catalog_path
    from ai_backend.training.prediction_horizons import PredictionHorizon

    identity = source_path(tmp_path, "station_identity", "")
    identity.parent.mkdir(parents=True)
    if with_identity:
        identity.touch()
    pattern = f"regions/daejeon/processed/{subdir}/model_c_recorded_v1/????-??/targets.parquet"
    path = tmp_path / pattern.replace("????-??", "2025-04")
    path.parent.mkdir(parents=True)
    path.touch()
    path.with_name("manifest.json").touch()
    trips = source_path(tmp_path, "rentals", "2025-04")
    trips.parent.mkdir(parents=True)
    trips.touch()
    trips.with_name("manifest.json").write_text(json.dumps({
        "region": "daejeon", "range": ["2025-01", "2025-04"],
    }), encoding="utf8")
    config = catalog_path(tmp_path, "daejeon")
    config.parent.mkdir(parents=True)
    spec = {"name": "별도 정답", "kind": "정제", "description": "별도 위치", "patterns": [pattern]}
    config.write_text(json.dumps({
        "version": 1, "region": "daejeon", "sources": {source: spec}, "groups": {},
    }), encoding="utf-8")
    entries = list_datasets(tmp_path, tmp_path / "out", region="daejeon",
                            horizon=PredictionHorizon(120))
    [item] = [entry for entry in entries if path in entry.files]
    assert item.registered and item.name == "별도 정답"
    assert item.period == "2025-04-01 ~ 2025-04-30"
    assert len({e.selection_key for e in entries}) == len(entries)


def test_profile_b_versions_are_separate_catalog_entries(tmp_path):
    root = tmp_path / "regions/daejeon/processed/bike/features"
    for version in ("v1", "v2"):
        folder = root / f"rental_profile_b_{version}"
        folder.mkdir(parents=True)
        for month in ("2025-06", "2025-07"):
            (folder / f"{month}.parquet").touch()
    entries = list_datasets(tmp_path, tmp_path / "out", region="daejeon")
    groups = [e for e in entries if e.name.startswith("타슈 평소 이용량 B")]
    assert len(groups) == 2
    for entry in groups:
        version = "v2" if "60~120분" in entry.name else "v1"
        folder = root / f"rental_profile_b_{version}"
        assert entry.registered and entry.files == tuple(
            sorted(folder.glob("*.parquet"))
        )


def test_120m_quality_view_and_labels():
    import asyncio

    from nicegui.testing.user_simulation import user_simulation

    from ai_backend.ui.data_workspace import (
        column_meaning,
        long_target_summary,
        quality_view,
    )

    assert long_target_summary({}) == ""
    for name in (
        "avg_rental",
        "avg_return",
        "avg_net_inflow",
        "sample_count",
        "estimated_zero_ratio",
        "target_rental",
        "target_return",
    ):
        assert "60~120분" in column_meaning(f"{name}_60_120", "daejeon")
    report = {
        "target_coverage": {
            f"target_{key}_60_120": {"count": 650, "pct": 65.0}
            for key in ("rental", "return")
        },
        "estimated_target_windows": {"0_30": 500, "30_60": 450, "60_120": 350},
        "complete_120m_rows": 590,
        "stations": 2,
        "matched_target_rows": 950,
        "missing_feature_days": [],
        "missing_target_days": [],
        "dataset_id": "demo",
        "feature_missing": {},
    }

    def page():
        quality_view(
            report,
            {"region": "daejeon", "rental_profile": {"basis": "daejeon_profile_b_v2"}},
        )

    async def view():
        async with user_simulation(page) as user:
            await user.open("/")
            for text in (
                "평소 이용량 B v2",
                "60~120분 대여 정답 확보율",
                "60~120분 반납 정답 확보율",
                "65.00%",
                "세 구간 공통 590행",
                "60~120분 350개",
            ):
                await user.should_see(text)

    asyncio.run(view())


def test_legacy_and_extended_target_descriptions(tmp_path):
    from ai_backend.features.dataset_catalog import training_entries

    for version, minutes in (("dj2", 60), ("dj3", 120)):
        folder = tmp_path / f"features-{version}-pw-id_v1" / "2025-06"
        folder.mkdir(parents=True)
        (folder / "manifest.json").write_text(
            json.dumps({"region": "daejeon", "target_horizon_minutes": minutes}), "utf8"
        )
        for name in ("features.parquet", "targets.parquet"):
            (folder / name).touch()
    targets = [
        entry
        for entry in training_entries(tmp_path, region="daejeon")
        if entry.files[0].name == "targets.parquet"
    ]
    assert len(targets) == 2
    assert "B v1" in targets[0].name and "60~120분" not in targets[0].description
    assert "B v2" in targets[1].name and "60~120분" in targets[1].description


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
