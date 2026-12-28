"""A~G 일괄 검증과 최종 시험의 임시 월별 입력."""

import json
from types import SimpleNamespace

import pytest


@pytest.fixture
def monthly_model(tmp_path):
    from ai_backend.training.model_catalog import ModelRun

    return ModelRun(
        folder=tmp_path,
        source="local",
        algorithm="lightgbm",
        profile="features-test",
        columns=("station_no",),
        training_months=("2025-01",),
        validation_months=("2025-02",),
        files={},
        manifest={"region": "seoul"},
    )


@pytest.fixture
def monthly_inputs(tmp_path, monthly_model):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from ai_backend.rebalancing.adapters.seoul_average import profile_path
    from ai_backend.rebalancing.evaluation.input_versions import freeze_inputs

    def prepare(drive, days):
        datasets = tmp_path / "custom"
        source = SimpleNamespace(
            source=datasets / monthly_model.profile, model=monthly_model
        )
        for month in {d.strftime("%Y-%m") for d in days}:
            folder = source.source / month
            folder.mkdir(parents=True)
            manifest = {"month": month, "max_minutes": 120, "dataset_id": f"id-{month}"}
            (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf8")
            pq.write_table(
                pa.table(
                    {
                        "station_no": ["101"],
                        "prediction_at_kst": pa.array([0], type=pa.timestamp("us")),
                    }
                ),
                folder / "features.parquet",
            )
            profile = profile_path(drive, month)
            profile.parent.mkdir(parents=True, exist_ok=True)
            profile.write_bytes(f"profile-{month}".encode())
        return freeze_inputs(drive, datasets, source, days)

    return prepare
