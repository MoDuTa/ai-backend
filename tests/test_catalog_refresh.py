import pytest

from ai_backend.features.dataset_catalog import list_datasets
from ai_backend.features.drive_catalog import read_definitions


def test_definitions_reused_only_for_selected_region(tmp_path, monkeypatch):
    import ai_backend.features.dataset_catalog as datasets

    definitions = read_definitions(tmp_path, "seoul")
    monkeypatch.setattr(datasets, "load_custom_features", lambda *a, **kw: pytest.fail())
    options = {"catalog": definitions.catalog, "recipes": definitions.recipes}
    assert list_datasets(tmp_path, tmp_path / "out", **options)
    with pytest.raises(ValueError, match="지역"):
        list_datasets(tmp_path, tmp_path / "out", region="daejeon", **options)


def test_one_walk_for_registered_discovered_and_common(tmp_path, monkeypatch):
    import os
    from pathlib import Path

    from ai_backend.features.catalog_index import FileIndex

    def write(key):
        path = tmp_path / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        return path

    station = write("raw/bike/seoul/station/2024.csv")
    extra = write("raw/bike/seoul/station/extras/nested.csv")
    holiday = write("common/calendar/holiday/2024.json")
    write("regions/seoul/archive/old.csv")
    write("regions/seoul/config/secret.json")
    write("regions/seoul/processed/private/dem.csv")
    national = write("raw/bike/nationwide/station/2024-01-01/daejeon/page_1.json.gz")
    calls = []
    scan = os.scandir

    def count(folder):
        calls.append(Path(folder))
        return scan(folder)

    with monkeypatch.context() as m:
        m.setattr(os, "scandir", count)
        entries = list_datasets(tmp_path, tmp_path / "out")
    assert calls.count(station.parent) == 1
    assert {p for entry in entries for p in entry.files} == {station, extra, holiday}
    assert next(e.files for e in entries if e.selection_key == "source:station_source") == (station,)
    assert next(e.files for e in entries if not e.registered) == (extra,)
    assert set(FileIndex.scan(tmp_path, "daejeon").files.values()) == {national, holiday}
    seoul = FileIndex.scan(tmp_path, "seoul")
    assert set(seoul.match(Path("raw/**/*.csv"))) == {station, extra}
