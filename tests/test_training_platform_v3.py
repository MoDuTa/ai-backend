"""서울·대전이 한 PC의 대기열과 Drive를 공유하는 V3 통합 시나리오."""

import json
from copy import deepcopy
from pathlib import Path

import duckdb
from prefect.testing.utilities import prefect_test_harness
from test_daejeon_training import metadata
from test_daejeon_training import monthly as monthly  # noqa: PLC0414
from test_training_workflow import write_workflow_inputs

from ai_backend.features.daejeon_monthly import source_path, target_path
from ai_backend.features.data_versions import checksum
from ai_backend.flows.feature_experiments import (
    enqueue_feature_experiments,
    plan_feature_experiments,
)
from ai_backend.flows.monthly_selection import Period, inspect_month
from ai_backend.flows.workflow_comparison import group_results
from ai_backend.flows.workflow_queue import WorkflowQueue
from ai_backend.flows.workflow_runner import QueueResult, run_queue
from ai_backend.flows.workflow_state import (
    WorkflowRequest,
    month_range,
    workflow_months,
)
from ai_backend.training.model_catalog import read_model_run
from ai_backend.training.prediction_horizons import PredictionHorizon
from ai_backend.training.run_history import read_run_export
from ai_backend.ui.workflow_comparison import comparison_rows

HORIZON = PredictionHorizon(120)
GROUP = "same-calendar"
FEATURES = ("month", "season", "weekend")


def _extended_targets(drive: Path) -> None:
    """기존 대전 60분 테스트 원본을 그대로 두고 A 정책의 6개 정답을 별도 발행한다."""
    outputs = {}
    with duckdb.connect() as db:
        for month in ("2025-06", "2025-07"):
            source = source_path(drive, "targets", month)
            target = target_path(drive, month, HORIZON)
            target.parent.mkdir(parents=True)
            db.read_parquet(str(source)).project(
                "*, 1 AS target_rental_60_120, 2 AS target_return_60_120"
            ).write_parquet(str(target))
            info = json.loads(source.with_name("manifest.json").read_bytes())
            info.update(max_minutes=120, sha256=checksum(target))
            metadata(target.with_name("manifest.json"), **info)
            outputs[month] = {"sha256": info["sha256"]}
    metadata(
        target.parent.parent / "manifest.json", identity_sha256=None, outputs=outputs
    )


def _plan(root: Path, region: str, train: str, validation: str):
    training, checking = workflow_months(
        month_range(train, train, "학습"), validation, validation, region
    )
    period = Period(
        root / "drive",
        region,
        HORIZON,
        training,
        checking,
        region == "seoul",
        False,
        "A" if region == "daejeon" else None,
    )
    for month in period.months:
        assert set(FEATURES) <= inspect_month(period, month).available
    request = WorkflowRequest(
        drive=str(period.drive),
        datasets=str(root / "sets"),
        models=str(root / "models"),
        tracking=str(root / "tracking"),
        training=training,
        start=checking[0],
        end=checking[-1],
        features=FEATURES,
        prepare_missing=period.prepare,
        region=region,
        max_minutes=HORIZON.max_minutes,
        settings={"num_threads": 1},
        rounds=1,
    )
    return plan_feature_experiments(
        root / "jobs",
        request,
        mode="all",
        vary=("season",),
        group_id=GROUP,
        title="달력 실험",
        description="주말 고정, 계절 비교",
    )


def test_two_regions_share_queue_but_not_models_or_rankings(monthly, tmp_path):
    drive = monthly.drive
    _extended_targets(drive)
    write_workflow_inputs(drive)
    plans = {
        "seoul": _plan(tmp_path, "seoul", "2024-05", "2024-06"),
        "daejeon": _plan(tmp_path, "daejeon", "2025-06", "2025-07"),
    }
    queue = WorkflowQueue(tmp_path / "jobs")
    assert not queue.entries()
    for pair in plans.values():
        enqueue_feature_experiments(queue, pair)
    messages = []
    with prefect_test_harness():
        result = run_queue(queue, progress=messages.append)
    assert result == QueueResult(completed=4, failed=0, stopped=False), messages
    assert [entry.region for entry in queue.entries()] == ["seoul"] * 2 + [
        "daejeon"
    ] * 2

    for region, pair in plans.items():
        results = group_results(queue, tmp_path / "models", region, GROUP)
        assert [row.entry.workflow_id for row in results] == [p.job.id for p in pair]
        assert all(row.report and not row.issue for row in results)
        assert results[0].versions == results[1].versions
        rows, _ = comparison_rows(results, "mae", pair[0].job.id)
        assert len(rows) == 2 and all(row["rank"] in (1, 2) for row in rows)
        if region == "daejeon":
            assert all(row["stock120"] == "—" for row in rows)
        for i, plan in enumerate(pair):
            req = plan.spec.request
            summary = plan.job.read()["resource_summary"]
            assert "최대 입력 환산" in summary and "가용 RAM" in summary
            local = read_model_run(req.model_root / plan.job.model_id, "로컬")
            folder = (
                HORIZON.model_root(drive, region) / "v3" / req.algorithm / plan.job.model_id
            )
            shared = read_model_run(folder, "Drive")
            assert f"피처 {len(local.columns)}개" in summary
            assert shared.region == local.region == region
            # 공유본에서는 학습 PC의 디스크 여유만 제외하고 나머지 항목은 그대로 유지한다.
            expected = deepcopy(local.manifest)
            stages = expected["training_telemetry"]["stages"]
            assert stages
            for stage in stages:
                del stage["min_free_bytes"]
            assert shared.manifest == expected
            assert shared.manifest["workflow_experiment"] == plan.job.experiment_link
            assert set(shared.manifest["models"]) == set(HORIZON.targets)
            assert ("season" in shared.columns) == bool(i)
            assert {"is_weekend", "month_of_year"} <= set(shared.columns)
            tags = read_run_export(folder)["tags"]
            assert tags["moduta.experiment_id"] == plan.spec.experiment_id
            assert tags["moduta.group_id"] == GROUP
            assert json.loads(tags["moduta.training_features"]) == list(
                results[i].groups
            )
