"""A~G 일괄 검증과 최종 시험의 임시 월별 입력."""

import json
from types import SimpleNamespace

import pytest


@pytest.fixture
def monthly_inputs(tmp_path):
    from ai_backend.rebalancing.adapters.seoul_average import profile_path
    from ai_backend.rebalancing.evaluation.input_versions import freeze_inputs

    def prepare(drive, days):
        datasets = tmp_path / "custom"
        source = SimpleNamespace(source=datasets / "features-test")
        for month in {d.strftime("%Y-%m") for d in days}:
            folder = source.source / month
            folder.mkdir(parents=True)
            manifest = {"month": month, "max_minutes": 120, "dataset_id": f"id-{month}"}
            (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf8")
            (folder / "features.parquet").write_bytes(month.encode())
            profile = profile_path(drive, month)
            profile.parent.mkdir(parents=True, exist_ok=True)
            profile.write_bytes(f"profile-{month}".encode())
        return freeze_inputs(drive, datasets, source, days)

    return prepare
