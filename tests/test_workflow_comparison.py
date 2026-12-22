"""실험 그룹 선택, 대여·반납 점수와 기준 대비 개선율의 회귀 검사."""

import asyncio
import json
from dataclasses import replace

import pytest
from nicegui.testing.user_simulation import user_simulation

from ai_backend.flows.workflow_comparison import group_results
from ai_backend.flows.workflow_queue import WorkflowQueue
from ai_backend.flows.workflow_state import WorkflowRequest, create_workflow
from ai_backend.training.evaluation_context import (
    FLOW_SCORING_VERSION,
    comparison_context_from_references,
)
from ai_backend.training.model_c_data import RECORDED_TARGET_BASIS
from ai_backend.training.run_history import Operator
from ai_backend.ui.workflow_comparison import comparison_rows
from ai_backend.ui.workflow_workspace import workflow_workspace


def group(root, region="seoul", name="calendar", scores=(2.0, 1.0, 1.0)):
    queue = WorkflowQueue(root / "jobs")
    models = root / "models"
    jobs = []
    for i, groups in enumerate(((), ("month",), ("season",))):
        req = WorkflowRequest(
            str(root),
            str(root / "sets"),
            str(models),
            str(root / "tracking"),
            ("2025-06",),
            "2025-07",
            "2025-07",
            ("month", "season"),
            False,
            region=region,
            training_features=groups,
            rounds=1,
            max_minutes=120,
        )
        job = create_workflow(queue.root, req, title="같은 제목", group_id=name)
        jobs.append(job)
        queue.enqueue(job)
        if scores[i] is None:
            assert queue.cancel(queue.entries()[-1].id)
            continue
        with queue.claim_next() as selected:
            assert selected == job
            folder = req.model_root / job.model_id
            folder.mkdir(parents=True)
            files = {target: target + ".txt" for target in req.horizon.targets}
            for filename in files.values():
                (folder / filename).touch()
            references = []
            for month, purpose, digest in (
                ("2025-06", "training", "a" * 64),
                ("2025-07", "validation", "b" * 64),
            ):
                references.append(
                    {
                        "name": req.profile + "/" + month,
                        "context": purpose,
                        "sha256": digest,
                    }
                )
                job.update_step(f"quality:{month}", status="completed", message=digest)
            job.update_step("train", status="completed", seconds=12.34)
            info = {
                "region": region,
                "profile": req.profile,
                "target_basis": RECORDED_TARGET_BASIS,
                "evaluation_kind": "training_validation",
            }
            metadata = dict(
                **info,
                run_id=job.model_id,
                max_minutes=120,
                training_features=list(groups),
                feature_columns=["station_no", *groups],
            )
            manifest = dict(
                **metadata,
                models=files,
                algorithm="lightgbm",
                training_months=["2025-06"],
                validation_months=["2025-07"],
                datasets=references,
                scoring_version=FLOW_SCORING_VERSION,
            )
            row = {
                k: {
                    "samples": 5,
                    "mae": scores[i],
                    "mse": 6 + i,
                    "rmse": (6 + i) ** 0.5,
                }
                for k in files
            }
            row["inventory_60"] = {"samples": 2, "mae": 1.25}
            row["inventory_120"] = {"samples": 1, "mae": 2.75}
            report = dict(
                **metadata,
                overall=row,
                monthly={"2025-07": row},
                comparison_context=comparison_context_from_references(
                    **info, references=references
                ),
            )
            (folder / "manifest.json").write_text(json.dumps(manifest))
            (folder / "metrics.json").write_text(json.dumps(report))
            assert job.complete("ok")
    return queue, jobs


def test_legacy_baseline_does_not_mask_different_candidate_counts(tmp_path):
    queue, jobs = group(tmp_path)
    results = group_results(queue, tmp_path / "models", "seoul", "calendar")
    for result, count in zip(results[1:], (6, 8), strict=True):
        report = result.report
        for row in (report["overall"], report["monthly"]["2025-07"]):
            row["return_60_120"]["candidate_samples"] = count

    rows, note = comparison_rows(results, "mae", jobs[0].id)
    assert "후보 표본 수" in note
    assert all(row["rank"] == row["gain"] == "—" for row in rows)
    assert sorted(row["score"] for row in rows) == ["1.0000", "1.0000", "2.0000"]

    rows, note = comparison_rows(results[:2], "mae", jobs[0].id)
    assert not note
    assert rows[0]["rank"] == 1 and rows[0]["gain"] == "+50.00%"


def test_ranking_ties_versions_and_unavailable_reference(tmp_path):
    queue, jobs = group(tmp_path)
    results = group_results(queue, tmp_path / "models", "seoul", "calendar")
    rows, note = comparison_rows(results, "mae", jobs[0].id)
    assert not note
    assert [r["rank"] for r in rows] == [1, 1, 3]
    assert [r["gain"] for r in rows] == ["+50.00%", "+50.00%", "기준"]
    assert rows[0]["features"] == 2 and rows[0]["duration"] == "12.34"
    assert rows[0]["stock120"] == "2.7500"
    results[1].report["monthly"]["2025-07"]["inventory_120"]["samples"] = 0
    partial, note = comparison_rows(results, "mae", jobs[0].id)
    assert not note and partial[0]["stock120"] == "2.7500 (부분)"
    assert partial[0]["rank"] == 1
    rows, note = comparison_rows(results, "mae", jobs[1].id)
    assert rows[-1]["gain"] == "-100.00%"
    for field in ("versions", "samples"):
        if field == "versions":
            changed = (replace(results[0], versions=()), *results[1:])
        else:
            changed = results
            changed[0].report["overall"]["rental_0_30"]["samples"] = 4
        rows, note = comparison_rows(changed, "mae", jobs[0].id)
        assert note and all(r["rank"] == r["gain"] == "—" for r in rows)


@pytest.mark.parametrize("first", [None, 0.0])
def test_no_invented_gain_and_cancelled_jobs_keep_their_place(tmp_path, first):
    queue, jobs = group(tmp_path, scores=(first, 1.0, 2.0))
    results = group_results(queue, tmp_path / "models", "seoul", "calendar")
    rows, note = comparison_rows(results, "mae", jobs[0].id)
    assert note and all(r["gain"] == "—" for r in rows)
    assert rows[0]["rank"] == 1
    if first is None:
        assert rows[-1]["state"] == "취소" and rows[-1]["rank"] == "—"
        queue.enqueue(jobs[0])
        retry = group_results(queue, tmp_path / "models", "seoul", "calendar")
        assert len(retry) == 3 and retry[0].status == "queued"


@pytest.mark.parametrize("field", ["group_id", "experiment_id"])
def test_matching_model_and_metrics_must_also_match_queue(tmp_path, field):
    queue, jobs = group(tmp_path)
    folder = tmp_path / "models" / jobs[0].model_id
    for filename in ("manifest.json", "metrics.json"):
        path = folder / filename
        payload = json.loads(path.read_bytes())
        payload["workflow_experiment"] = {**jobs[0].experiment_link, field: "other"}
        path.write_text(json.dumps(payload), encoding="utf-8")

    results = group_results(queue, tmp_path / "models", "seoul", "calendar")
    assert results[0].issue and results[0].report is None
    # 그룹 기록을 저장하지 않던 이전 모델은 계속 조회할 수 있다.
    assert all(row.report and not row.issue for row in results[1:])


def test_copied_metrics_and_wrong_group_are_not_ranked(tmp_path):
    queue, jobs = group(tmp_path)
    paths = [tmp_path / "models" / j.model_id / "metrics.json" for j in jobs]
    paths[1].write_bytes(paths[2].read_bytes())
    record = jobs[0].read()
    record["experiment"]["group_id"] = "different"
    jobs[0].write(record)
    results = group_results(queue, tmp_path / "models", "seoul", "calendar")
    assert results[0].issue and results[1].issue and results[2].report
    rows, note = comparison_rows(results, "mae", jobs[0].id)
    assert note and all(r["rank"] == "—" for r in rows)


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_nicegui_comparison_uses_only_current_region_and_switches_metric(
    tmp_path, region
):
    queue, jobs = group(tmp_path, region)
    group(tmp_path, "daejeon" if region == "seoul" else "seoul", name="other")
    assert list(queue.comparison_groups(region)) == ["calendar"]
    group(tmp_path, region, name="newer", scores=(2.0, 2.0, 2.0))

    def page():
        workflow_workspace(
            queue.root,
            tmp_path / "sets",
            tmp_path / "models",
            lambda: tmp_path,
            Operator("tester"),
            lambda: None,
            region=region,
        )

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see(marker="experiment-scores", retries=60)

            def element(marker):
                return user.find(marker=marker).elements.pop()

            assert element("comparison-group").value == "newer"
            with user:
                element("comparison-group").set_value("calendar")
            await user.should_see("검증 결과 3 / 3개 · calendar", retries=60)
            table = element("experiment-scores")
            assert table.rows[0]["gain"] == "+50.00%"
            assert any(c["name"] == "stock60" for c in table.columns) == (
                region == "seoul"
            )
            with user:
                element("workflow-comparison-metric").set_value("mse")
                element("comparison-baseline").set_value(jobs[2].id)
            rows = element("experiment-scores").rows
            assert rows[0]["id"] == jobs[0].id and rows[0]["gain"] == "+25.00%"
            assert rows[0]["demand"] == "2.0000"

    asyncio.run(check())


def test_partial_report_cannot_recreate_withheld_aggregate(tmp_path):
    queue, jobs = group(tmp_path)
    results = group_results(queue, tmp_path / "models", "seoul", "calendar")
    results[0].report["selection_unavailable_reason"] = "평가 기간 불일치"
    rows, note = comparison_rows(results, "mae", jobs[0].id)
    assert "평가 기간 불일치" in note
    assert rows[0]["score"] == rows[0]["demand"] == "—"
    assert rows[1]["score"] != "—"
    assert all(row["rank"] == row["gain"] == "—" for row in rows)
