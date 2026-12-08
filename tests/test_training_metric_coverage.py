import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_model_c_training import make_training_fixture

from ai_backend.training.model_c_data import TARGETS
from ai_backend.training.model_c_metrics import SELECTION_METRICS
from ai_backend.training.run_history import tracking_client
from ai_backend.training.train_model_c import Selection, train_model_c


def test_training_keeps_partial_validation_scores_and_logs_coverage(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    datasets, _ = make_training_fixture(tmp_path)
    missing = TARGETS[-1]
    path = datasets / "features-base" / "2024-02" / "targets.parquet"
    table = pq.read_table(path)
    index = table.schema.get_field_index(f"target_{missing}")
    field = table.schema.field(index)
    pq.write_table(
        table.set_column(index, field, pa.nulls(table.num_rows, field.type)), path
    )

    tracking = tmp_path / "tracking"
    run = train_model_c(
        datasets,
        tmp_path / "models",
        Selection("features-base", ("2024-01",), "2024-02", "2024-02"),
        rounds=1,
        selection_metric="rmse",
        tracking_dir=tracking,
        require_tracking=True,
    )
    report = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    recorded = tracking_client(tracking).get_run(manifest["mlflow_run_id"])
    assert recorded.info.status == "FINISHED"
    assert report["selection_score"] is None and report["target_averages"][
        "overall"
    ] == dict.fromkeys(SELECTION_METRICS)
    assert report["overall"][missing]["samples"] == 0
    assert recorded.data.metrics[f"validation/{missing}/samples"] == 0
    assert "validation/score" not in recorded.data.metrics
    for metric in SELECTION_METRICS:
        assert report["overall"][missing][metric] is None
        assert f"validation/{missing}/{metric}" not in recorded.data.metrics
        assert f"validation/four_target_mean/{metric}" not in recorded.data.metrics
        for target in TARGETS[:-1]:
            assert report["overall"][target]["samples"] > 0
            assert recorded.data.metrics[
                f"validation/{target}/{metric}"
            ] == pytest.approx(report["overall"][target][metric])
