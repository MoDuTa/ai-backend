"""원격 요청과 로컬 Prefect 실행 기록 사이의 매핑."""

import os
import shutil
from concurrent.futures import ThreadPoolExecutor, wait
from contextvars import copy_context
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep

from ai_backend.features.data_versions import checksum
from ai_backend.flows.training_pipeline import execute_workflow
from ai_backend.flows.workflow_state import (
    LABELS,
    WorkflowRecord,
    WorkflowRequest,
    create_workflow,
)
from ai_backend.training.worker_model import inside, publication_checksums

from .job_schema import Pipeline, Resume
from .training_requests import PublicationError


def _read_final(job):
    """완료 직후 파일 잠금이 잠시 남아도 계산을 다시 실행하지 않는다."""
    for delay in (0.1, 0.3):
        try:
            return job.read()
        except OSError:
            sleep(delay)
    return job.read()


def _restore_publication(worker, original, job, snapshot):
    """완료된 Prefect 실행을 재학습하지 않고 최초 게시 때와 같은 파일만 복구한다."""
    algorithm = original.operation.algorithm
    source = inside(worker.models, worker.models / job.model_id)
    pinned = snapshot.get("publication_checksums") or worker.workflow_checksums(
        original, job.id, job.model_id
    )
    try:
        expected = publication_checksums(source)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        raise PublicationError(
            "로컬 모델이 누락되었거나 공유할 수 없습니다. 원본을 확인하고 필요하면 재학습하세요."
        ) from exc
    if pinned is not None and pinned != expected:
        raise PublicationError(
            "로컬 모델이 최초 게시 기록과 다릅니다. 원본 복구 또는 재학습이 필요합니다."
        )
    remote = worker.store.publication_files(algorithm, job.model_id, expected)
    if any(digest != expected[key] for key, digest in remote.items()):
        raise PublicationError(
            "Drive 게시본 체크섬 충돌 · 기존 파일을 보존했습니다. 운영자가 게시본을 확인하세요."
        )
    target = inside(worker.drive, worker.drive / "models" / algorithm / job.model_id)
    artifacts = source / "artifacts" if (source / "artifacts").is_dir() else source
    missing = []
    # 일부라도 충돌하면 다른 파일도 쓰지 않는다. 실행 기록은 마지막에 복구한다.
    for key in sorted(expected):
        dest = inside(worker.drive, target / key)
        if dest.exists():
            if not dest.is_file() or checksum(dest) != expected[key]:
                raise PublicationError(
                    "PC 동기화 폴더의 게시본이 다릅니다. 기존 파일을 덮어쓰지 않았습니다."
                )
        elif key not in remote:
            src = source / key if key == "run.json" else artifacts / Path(key).name
            missing.append((inside(source, src), dest, expected[key]))
    if remote == expected:
        return 0
    if missing and not pinned:
        raise PublicationError(
            "최초 게시 체크섬 기록이 없어 자동 복구할 수 없습니다. 실행 PC의 보관 기록을 확인하세요."
        )
    restored = 0
    for src, dest, digest in missing:
        dest.parent.mkdir(parents=True, exist_ok=True)
        inside(worker.drive, dest)
        # 대용량 복사 중 종료돼도 최종 이름에 불완전한 파일이 남지 않도록 한다.
        with NamedTemporaryFile(
            dir=dest.parent, prefix=".restore-", delete_on_close=False
        ) as tmp:
            with src.open("rb") as reader:
                shutil.copyfileobj(reader, tmp)
            tmp.close()
            staged = Path(tmp.name)
            if checksum(staged) != digest:
                raise PublicationError(
                    "게시 복구 중 로컬 파일이 변경됐습니다. 모델 원본을 확인하세요."
                )
            try:
                # Windows rename과 POSIX link는 대상이 이미 존재하면 실패한다.
                if os.name == "nt":
                    staged.rename(dest)
                else:
                    os.link(staged, dest)
                restored += 1
            except FileExistsError:
                if checksum(inside(worker.drive, dest)) != digest:
                    raise PublicationError(
                        "게시 복구 중 Drive 파일이 변경됐습니다. 동기화 상태를 확인하세요."
                    ) from None
    return restored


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
        snapshot = _read_final(job)
        saved = snapshot["request"]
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
        if snapshot["status"] == "completed":
            notify(95, "완료된 워크플로우 게시본 대조 중")
            restored = _restore_publication(worker, original, job, snapshot)
            return {**_summary(job, snapshot), "restored_files": restored}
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
        future = pool.submit(
            copy_context().run, execute_workflow, job, capture_publication=True
        )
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
    return _summary(job, _read_final(job))


def _summary(job, result):
    return {
        "_publication_checksums": result.get("publication_checksums"),
        "workflow_id": job.id,
        "algorithm": result["request"]["algorithm"],
        "run_id": job.model_id,
        "attempt": result["attempt"],
        "steps": {k: s["status"] for k, s in result["steps"].items()},
    }
