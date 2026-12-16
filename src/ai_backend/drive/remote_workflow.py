"""원격 요청과 로컬 Prefect 실행 기록 사이의 매핑."""

from concurrent.futures import ThreadPoolExecutor, wait
from contextvars import copy_context
from pathlib import Path

from ai_backend.flows.training_pipeline import execute_workflow
from ai_backend.flows.workflow_state import (
    LABELS,
    WorkflowRecord,
    WorkflowRequest,
    create_workflow,
)

from .job_schema import Pipeline, Resume


def run(worker, task, notify):
    request = worker.active.request
    base = worker.models.parent / "remote_jobs"
    if isinstance(task, Resume):
        original, status = worker.store.get(worker.id, task.job_id)
        if (
            status.state != "failed"
            or original.operator_id != request.operator_id
            or not isinstance(original.operation, Pipeline)
        ):
            raise ValueError("같은 실행자의 실패한 워크플로우만 재개할 수 있습니다.")
        folder = base / task.job_id / "workflows"
        (marker,) = folder.glob("workflow-*/workflow.json")
        job = WorkflowRecord(folder, marker.parent.name)
        saved = job.read()["request"]
        if saved["operator_id"] != request.operator_id or any(
            Path(saved[name]) != value
            for name, value in {
                "drive": worker.drive,
                "datasets": base / task.job_id / "datasets",
                "models": worker.models,
                "tracking": worker.tracking,
            }.items()
        ):
            raise ValueError("원래 실행 환경과 다른 PC 설정입니다.")
    else:
        work = base / request.job_id
        config = WorkflowRequest(
            drive=str(worker.drive),
            datasets=str(work / "datasets"),
            models=str(worker.models),
            tracking=str(worker.tracking),
            training=task.training_months,
            start=task.validation_months[0],
            end=task.validation_months[-1],
            features=task.features,
            prepare_missing=task.prepare_missing,
            algorithm=task.algorithm,
            operator_id=request.operator_id,
            selection_metric=task.metric,
            tuning_trials=task.trials,
            settings=task.settings,
            tuning_space=task.space,
        )
        job = create_workflow(work / "workflows", config)
    notify(3, "Prefect 워크플로우 시작")
    # 부모의 로컬 실행 잠금을 상속하고 Drive 통신은 Worker 스레드에서만 수행한다.
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(copy_context().run, execute_workflow, job)
        previous = None
        while not wait([future], timeout=10).done:
            try:
                steps = job.read()["steps"]
            except OSError:
                # 진행률 표본을 놓쳐도 실행 결과와 최종 기록은 별도로 확인한다.
                continue
            finished = sum(
                s["status"] in ("completed", "reused") for s in steps.values()
            )
            if finished == previous:
                continue
            previous = finished
            stage = next(
                (k.split(":")[0] for k, v in steps.items() if v["status"] == "running"),
                "",
            )
            notify(
                4 + int(92 * finished / len(steps)),
                f"{LABELS.get(stage, 'Prefect')} · {finished}/{len(steps)}",
            )
        future.result()
    result = job.read()
    return {
        "workflow_id": job.id,
        "algorithm": result["request"]["algorithm"],
        "run_id": job.model_id,
        "attempt": result["attempt"],
        "steps": {k: s["status"] for k, s in result["steps"].items()},
    }
