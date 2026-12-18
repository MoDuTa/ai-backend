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
