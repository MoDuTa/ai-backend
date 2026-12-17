"""한 PC의 Drive 대기열을 순서대로 처리한다. 직접 실행할 때만 학습 모듈을 불러온다."""

import argparse
import hashlib
import json
import logging
import os
import time
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal
from uuid import uuid4

from pydantic import Field, ValidationError

from ai_backend.local_job import local_job

from .auth import Client, DriveError
from .client import Conflict
from .job_schema import TERMINAL, JobId, Record, Request, Status
from .job_store import V1_REQUEST_EXCLUDE, WORKER, folder_version
from .training_requests import PublicationError, TrainingStore

LOG = logging.getLogger("moduta.worker")
DEFAULT_REQUEST_SYNC_TIMEOUT = 600
DEFAULT_PUBLISH_TIMEOUT = 1800


class SyncWait(Record):
    """대기열 맨 앞 요청을 이 PC에서 처음 확인한 시각. 재시작 후에도 유지한다."""

    job_id: JobId
    started_at: float = Field(ge=0, allow_inf_nan=False)


class Active(Record):
    """재시작 시 로컬에서 이미 훈련한 모델을 재학습하지 않기 위한 처리 기록."""

    request: Request
    run_id: str = Field(pattern=r"^run-[0-9]{8}-[0-9]{6}-[a-f0-9]{8}$")
    phase: Literal[
        "claim", "training", "publish", "sync", "failed", "task", "replay", "result"
    ] = "claim"
    checksums: dict[str, str] | None = None
    error: str = ""
    result: dict | None = None


def _write_record(path: Path, record: Record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as tmp:
        exclude = None
        if isinstance(record, Active) and folder_version(record.request) == "1":
            exclude = {"request": V1_REQUEST_EXCLUDE, "result": True}
        tmp.write(record.model_dump_json(exclude=exclude).encode())
        tmp.close()
        staged = Path(tmp.name)
        try:
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)


class Worker:
    def __init__(
        self,
        store: TrainingStore,
        worker_id: str,
        drive: Path,
        models: Path,
        tracking: Path,
        *,
        publish_timeout: int = DEFAULT_PUBLISH_TIMEOUT,
        request_sync_timeout: int = DEFAULT_REQUEST_SYNC_TIMEOUT,
    ):
        if request_sync_timeout < 1:
            raise ValueError("요청 동기화 제한 시간은 1초 이상이어야 합니다.")
        if publish_timeout < 1:
            raise ValueError("게시 확인 제한 시간은 1초 이상이어야 합니다.")
        self.publish_timeout = publish_timeout
        self.request_sync_timeout = request_sync_timeout
        self.store = store
        self.id = WORKER.validate_python(worker_id)
        self.drive = drive.resolve()
        self.models = models.resolve()
        self.tracking = tracking.resolve()
        if not self.drive.is_dir() or not (self.drive / "training_sets").is_dir():
            raise ValueError(
                "공유 Drive의 bike-ai와 training_sets 동기화 위치를 확인하세요."
            )
        if any(p.is_relative_to(self.drive) for p in (self.models, self.tracking)):
            raise ValueError(
                "모델과 MLflow 작업 폴더는 공유 Drive 밖의 로컬 경로여야 합니다."
            )
        key = hashlib.sha256(f"{store.root}/{self.id}".encode()).hexdigest()[:24]
        self.receipt = self.models / f".worker-{key}.json"
        self.extended_receipt = self.models / f".worker-v2-{key}.json"
        self.wait_record = self.models / f".request-wait-{key}.json"
        self._pending_prefix = f".worker-{key}-pending-"
        self._deferred: dict[Path, tuple[str, Literal["archive", "delete"]]] = {}
        self._publication_start: tuple[str, float] | None = None
        self.seen = set()
        self.active: Active
        self.status: Status

    def queued(self):
        # 한 번 시작된 작업은 대기로 돌아가지 않으므로 다음 조회부터 다운로드를 생략한다.
        waiting = []
        for request, status in self.store.list_jobs(self.id, skip=self.seen):
            if request.kind in {"train", "task"} and status.state == "queued":
                waiting.append(request)
            else:
                self.seen.add(request.job_id)
        return sorted(waiting, key=lambda r: (r.created_at, r.job_id))

    def pending_receipt(self) -> Path | None:
        # 롤백 중 시작된 기본 학습과 보류된 확장 작업이 함께 있으면 기본 학습부터 복구한다.
        for path in (
            self.receipt,
            self.extended_receipt,
            *self.models.glob(f"{self._pending_prefix}*.json"),
        ):
            if not path.exists():
                self._deferred.pop(path, None)
                continue
            if path in self._deferred:
                # 다른 프로세스가 경로를 재사용했다면 새 기록을 무시하지 않는다.
                try:
                    saved = Active.read_saved(path.read_bytes())
                except OSError:
                    # 정리가 보류된 경로는 접근할 수 있을 때까지 재사용하지 않는다.
                    continue
                if saved.request.job_id == self._deferred[path][0]:
                    continue
                del self._deferred[path]
            return path
        return None

    def _receipt_for(self, request: Request) -> Path:
        base = self.receipt if folder_version(request) == "1" else self.extended_receipt
        # 이전 작업의 기록을 이동하지 못했을 때만 작업별 경로로 우회한다.
        pending = self.models / f"{self._pending_prefix}{request.job_id}.json"
        return pending if base in self._deferred or pending.exists() else base

    def _restore(self, path: Path):
        raw = path.read_bytes()
        active = Active.read_saved(raw)
        if active.request.worker_id != self.id or active.request.kind == "probe":
            raise DriveError("로컬 Worker 처리 기록을 확인하세요.")
        target = self._receipt_for(active.request)
        if path != target:
            # 이전 통합 경로에 남은 확장 기록을 원자적으로 분리한다.
            if target.exists():
                raise DriveError("중복된 Worker 처리 기록을 확인하세요.")
            path.rename(target)
        elif path == self.receipt and "result" in active.model_fields_set:
            # 이전 개발 버전에서 기본 학습에도 확장 필드를 저장한 경우.
            _write_record(path, active)
        self.active = active

    def _save(self, phase, **changes):
        active = self.active.model_copy(update={"phase": phase, **changes})
        _write_record(self._receipt_for(active.request), active)
        self.active = active

    def _finish(self):
        self.seen.add(self.active.request.job_id)
        path = self._receipt_for(self.active.request)
        # 실패 상태 게시 직후 종료됐어도 재시작 시 결과와 체크섬을 남긴다.
        if (
            self.status.state == "failed"
            and self.status.progress == 99
            and self.active.checksums
        ):
            self._archive_timeout(path)
        else:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                if self.status.state not in TERMINAL:
                    raise
                job = self.active.request.job_id
                self._deferred[path] = (job, "delete")
                LOG.warning("%s · 종료 기록 삭제 보류 · 재시작 시 재시도", job)
        return self.status.state

    def _timeout_paths(self):
        job = self.active.request.job_id
        return (
            self.models / ".publication-timeouts" / f"{job}.json",
            self.models / f".publication-timeout-{job}.json",
        )

    def _backup_timeout(self):
        # 구버전은 진행 중인 기본 경로만 인수하고, 종료된 경로는 삭제한다.
        # 실패 게시가 확정될 때까지 원본을 유지하고 체크섬 사본만 먼저 만든다.
        for path in self._timeout_paths():
            try:
                _write_record(path, self.active)
                return
            except OSError:
                continue
        LOG.warning(
            "%s · 만료 사본 저장 실패 · 원본 보존 후 보관 재시도",
            self.active.request.job_id,
        )

    def _archive_timeout(self, path: Path):
        job = self.active.request.job_id
        archive, fallback = self._timeout_paths()
        try:
            archive.parent.mkdir(exist_ok=True)
            path.replace(archive)
        except OSError:
            try:
                path.replace(fallback)
            except OSError:
                # 원본을 보존하고 다음 시작 때 보관을 재시도한다. 대기열은 계속 처리한다.
                self._deferred[path] = (job, "archive")
                LOG.warning(
                    "%s · 게시 만료 기록 이동 보류 · Worker 재시작 시 재시도", job
                )
            else:
                LOG.warning("%s · 모델 폴더에 게시 만료 기록을 보관했습니다.", job)

    def workflow_checksums(self, original, workflow_id, run_id):
        """최초 요청 또는 그 재개 요청이 만료될 때 보존한 체크섬만 신뢰한다."""
        paths = (
            (self.models / ".publication-timeouts").glob("job-*.json"),
            self.models.glob(".publication-timeout-job-*.json"),
            (
                path
                for path, (_, action) in self._deferred.items()
                if action == "archive"
            ),
        )
        for group in paths:
            for path in group:
                try:
                    saved = Active.read_saved(path.read_bytes())
                except (OSError, ValidationError):
                    continue
                req = saved.request
                result = saved.result or {}
                if (
                    saved.phase == "result"
                    and req.worker_id == self.id
                    and req.operator_id == original.operator_id
                    and (
                        req == original
                        or (
                            req.operation
                            and req.operation.action == "resume"
                            and req.operation.job_id == original.job_id
                        )
                    )
                    and result.get("workflow_id") == workflow_id
                    and result.get("run_id") == run_id
                    and result.get("algorithm") == original.operation.algorithm
                    and saved.checksums
                ):
                    return saved.checksums
        return None

    def _post(self, state, progress, message):
        req = self.active.request
        self.status = self.store.update(
            self.id,
            req.job_id,
            revision=self.status.revision,
            state=state,
            progress=progress,
            message=message,
            run_id=self.active.run_id
            if state == "succeeded" and req.kind == "train"
            else None,
            **(
                {"result": self.active.result}
                if state == "succeeded" and req.kind == "task"
                else {}
            ),
        )
        LOG.info("%s · %s · %d%% · %s", req.job_id, state, progress, message)

    def _progress(self, event):
        # 반복마다 Drive API를 호출하지 않고 네 모델의 시작과 주요 단계만 기록한다.
        if event.stage == "fit":
            percent = 10 + min(event.fitted, 3) * 18
            message = f"모델 {min(event.fitted + 1, 4)}/4 학습 중"
        elif event.stage == "score":
            percent, message = 85, "검증 지표 계산 중"
        elif event.stage == "save":
            percent, message = 90, "모델과 MLflow 이력 저장 중"
        else:
            return
        if self._progress_paused or percent <= self.status.progress:
            return
        try:
            self._post("running", percent, message)
        except Conflict:
            raise
        except DriveError:
            # 학습 중 일시적인 통신 실패로 계산을 버리지 않는다. 게시 전에 상태를 다시 확인한다.
            self._progress_paused = True
            LOG.warning("진행 상태 전송 실패 · 게시 전 다시 확인합니다.")

    def _current(self):
        req = self.active.request
        saved, status = self.store.get(self.id, req.job_id)
        if saved != req:
            raise DriveError("등록한 작업 내용이 달라졌습니다.")
        self.status = status

    def _execute(self, versions):
        from ai_backend.training import worker_model

        self._save("training")
        self._progress_paused = False
        try:
            worker_model.train(
                self.active.request,
                self.active.run_id,
                self.drive,
                self.models,
                self.tracking,
                versions,
                self._progress,
            )
        except KeyboardInterrupt:
            self._save("failed", error="실행 PC에서 학습을 중단했습니다.")
            raise
        except Exception as exc:
            LOG.exception("로컬 학습 실패 · %s", self.active.run_id)
            self._save(
                "failed",
                error=f"학습 실패 ({type(exc).__name__}) · 실행 PC 로그를 확인하세요.",
            )
        else:
            self._save("publish")

    def _finish_publication(self, algorithm, run_id, message):
        job = self.status.job_id
        if self.status.progress < 99:
            self._post("running", 99, "Drive 동기화 확인 중")
            self._publication_start = (job, self.status.updated_at.timestamp())
        elif self._publication_start is None or self._publication_start[0] != job:
            try:
                first = self.store.first_publication_at(self.status)
            except Conflict:
                raise
            except (DriveError, OSError):
                # 과거 본문 손상은 현재 상태와 게시본 검증을 무효화하지 않는다.
                first = self.status.updated_at
                LOG.warning(
                    "%s · 최초 게시 시각 조회 실패 · 확인한 99%% 시각으로 대조", job
                )
            self._publication_start = (job, first.timestamp())
        deadline = self._publication_start[1] + self.publish_timeout
        try:
            confirmed = self.store.published(algorithm, run_id, self.active.checksums)
        except (DriveError, OSError):
            if time.time() < deadline:
                raise
            confirmed = False
        if confirmed:
            self._post("succeeded", 100, message)
        elif time.time() < deadline:
            return "sync"
        else:
            if self._receipt_for(self.active.request) == self.receipt:
                self._backup_timeout()
            # 상태 기록에 실패하면 활성 기록도 남겨 다음 조회에서 다시 대조한다.
            self._post(
                "failed",
                99,
                f"게시 확인 시간 초과 ({self.publish_timeout}초) · {run_id} · "
                "계산 결과와 체크섬은 실행 PC에 보존했습니다. Drive 동기화를 확인하세요.",
            )
        return self._finish()

    def _task(self):
        workflow = self.active.request.operation.action in ("workflow", "resume")

        def notify(percent, message):
            if self.status.progress >= percent or percent >= 100:
                return
            try:
                self._current()
                if self.status.state != "running":
                    raise Conflict("종료된 요청입니다.")
                if self.status.progress < percent:
                    self._post("running", percent, message)
            except Conflict:
                raise
            except DriveError:
                LOG.warning("진행 상태 전송 실패 · 다음 단계에서 재확인합니다.")

        if self.active.phase == "claim":
            self._save("task")
            try:
                from .platform_tasks import execute

                result = execute(self, notify)
                pinned = (
                    result.pop("_publication_checksums", None) if workflow else None
                )
                raw = json.dumps(result, ensure_ascii=False, allow_nan=False)
                if not isinstance(result, dict) or not result:
                    raise ValueError("작업 결과 본문 누락")
                if len(raw.encode()) > 256 * 1024:
                    raise ValueError("결과 요약 크기 초과")
                hashes = None
                if workflow:
                    from ai_backend.training.worker_model import (
                        inside,
                        publication_checksums,
                    )

                    folder = inside(self.models, self.models / result["run_id"])
                    hashes = publication_checksums(folder)
                    if pinned is not None and pinned != hashes:
                        raise PublicationError(
                            "완료 후 로컬 모델이 변경됐습니다. 최초 게시 기록을 확인하세요."
                        )
                self._save("result", result=json.loads(raw), checksums=hashes)
            except PublicationError as exc:
                self._save("failed", error=str(exc))
            except Exception as exc:
                LOG.exception("원격 작업 실패 · %s", self.active.request.job_id)
                self._save(
                    "failed",
                    error=f"작업 실패 ({type(exc).__name__}) · 실행 PC의 입력 및 로그를 확인하세요.",
                )
            self._current()
        elif self.active.phase == "replay":
            from .simulation_tasks import verify_replay

            try:
                verify_replay(self)
            except (OSError, ValueError):
                self._save(
                    "failed",
                    error="저장된 재생 자료가 없거나 손상됐습니다. 다시 요청하세요.",
                )
            else:
                self._save("result")
        elif self.active.phase == "task":
            self._save(
                "failed",
                error="실행 중 Worker가 종료됐습니다. 결과를 확인한 뒤 다시 요청하세요.",
            )
        if self.status.state in TERMINAL:
            return self._finish()
        if self.active.phase == "result" and not self.active.result:
            self._save("failed", error="저장된 작업 결과 본문이 없습니다.")
        if self.active.phase == "result":
            if workflow:
                result = self.active.result
                if not self.active.checksums or not result.get("algorithm"):
                    self._save(
                        "failed",
                        error="이전 버전에서 게시 확인 정보가 저장되지 않았습니다. 모델 게시 상태를 확인하세요.",
                    )
                    self._post("failed", self.status.progress, self.active.error)
                    return self._finish()
                return self._finish_publication(
                    result["algorithm"], result["run_id"], "작업 완료"
                )
            self._post("succeeded", 100, "작업 완료")
        else:
            self._post("failed", self.status.progress, self.active.error)
        return self._finish()

    def _process(self):
        req = self.active.request
        folder = self.models / self.active.run_id
        self._current()
        if self.status.state in TERMINAL:
            return self._finish()
        if req.kind == "task" and self.active.phase != "claim":
            return self._task()
        if self.active.phase == "claim":
            # 응답을 받기 전에 연결이 끊겼을 때도 이 프로세스의 시작 기록인지 구분한다.
            claim = f"학습 준비 · {self.active.run_id}"
            if req.operation:
                from .job_schema import TASK_LABELS

                claim = (
                    f"{TASK_LABELS[req.operation.action]} 준비 · {self.active.run_id}"
                )
            if self.status.state == "queued":
                try:
                    self._post("running", 1, claim)
                except Conflict:
                    self._current()
            if self.status.revision != 1 or self.status.message != claim:
                return self._finish()
            if req.kind == "task":
                return self._task()
            try:
                req.training.check_submission()
            except ValueError as exc:
                self._save("failed", error=str(exc))
            else:
                try:
                    versions = self.store.input_versions(req.training)
                except ValueError:
                    self._save(
                        "failed", error="공유 학습셋 파일과 체크섬을 확인하세요."
                    )
                else:
                    self._execute(versions)
            self._current()
        elif self.active.phase == "training":
            # 학습기가 완성한 실행 폴더는 원자적으로 나타난다. 부분 결과로는 게시하지 않는다.
            if folder.is_dir():
                self._save("publish")
            else:
                self._save(
                    "failed",
                    error="학습 중 Worker가 종료되었습니다. 새 요청으로 다시 실행하세요.",
                )

        if self.status.state in TERMINAL:
            return self._finish()
        if self.status.state != "running":
            raise DriveError("진행 상태가 아직 동기화되지 않았습니다.")
        if self.active.phase == "publish":
            from ai_backend.training import worker_model

            if self.status.progress < 95:
                self._post("running", 95, "모델과 검증 결과 게시 중")
            try:
                hashes = worker_model.publish(req, folder, self.drive)
            except (ValueError, KeyError, TypeError, FileExistsError):
                LOG.exception("게시 검증 실패 · %s", self.active.run_id)
                self._save(
                    "failed", error="게시 검증 실패 · 로컬 실행 기록을 확인하세요."
                )
            else:
                self._save("sync", checksums=hashes)
        if self.active.phase == "failed":
            self._post("failed", self.status.progress, self.active.error)
            return self._finish()
        return self._finish_publication(
            req.training.algorithm, self.active.run_id, "모델 4개와 검증 결과 게시 확인"
        )

    def _synced(self, req: Request) -> bool:
        source = self.drive / "jobs" / self.id / req.job_id / "request.json"
        if source.resolve() != source:
            raise DriveError("학습 요청 파일이 다른 경로를 가리킵니다.")
        try:
            raw = source.read_bytes()
        except FileNotFoundError:
            return False
        if Request.read_saved(raw) != req:
            raise DriveError("PC 동기화 폴더와 Drive API의 학습 요청이 다릅니다.")
        return True

    def _missing_input(self, req: Request) -> str | None:
        if not self._synced(req):
            return "request.json"
        if req.training and (ref := req.training.tuning_reference):
            from ai_backend.training.study_sharing import read_shared_study

            # 요청과 원본 Study는 별도로 동기화된다. 파일 부재만 대기 대상으로 삼는다.
            try:
                read_shared_study(self.drive, ref.study_uuid, ref.share_digest)
            except FileNotFoundError:
                return "Optuna Study (study.json / trials.json)"
            except (ValueError, OSError):
                # 형식·체크섬 오류 등은 학습 직전의 원본/Trial 검증에서 실패 처리한다.
                pass
        return None

    def _wait_for_request(self, requests: list[Request], missing: str):
        req = requests[0]
        now = time.time()
        try:
            wait = SyncWait.read_saved(self.wait_record.read_bytes())
        except FileNotFoundError:
            wait = None
        if wait is None or wait.job_id != req.job_id or now < wait.started_at:
            _write_record(self.wait_record, SyncWait(job_id=req.job_id, started_at=now))
            LOG.info("%s · %s 동기화 대기 시작", req.job_id, missing)
            return "waiting"
        if now - wait.started_at < self.request_sync_timeout:
            return "waiting"

        # 공유 루트가 끊겼거나 PC 폴더 전체가 보이지 않으면 일괄 실패를 피한다.
        folder = self.drive / "jobs" / self.id / req.job_id
        if not (self.drive / "training_sets").is_dir() or not (
            folder.is_dir() or any(self._synced(other) for other in requests[1:])
        ):
            LOG.warning("%s · Drive 동기화 위치 확인 필요 · 실패 처리 보류", req.job_id)
            return "waiting"
        # 다른 파일 확인 중 도착했으면 다음 조회에서 정상적으로 시작한다.
        if not (missing := self._missing_input(req)):
            return "waiting"
        message = (
            f"{missing} 동기화 시간 초과 ({self.request_sync_timeout}초) · "
            "실행 PC의 Drive 동기화를 확인하고 새 요청을 등록하세요."
        )
        try:
            self.store.update(
                self.id,
                req.job_id,
                revision=0,
                state="failed",
                progress=0,
                message=message,
            )
        except Conflict:
            # 취소 또는 다른 Worker의 시작 기록이 먼저 저장된 경우 덮어쓰지 않는다.
            return "retry"
        LOG.warning("%s · %s", req.job_id, message)
        self.seen.add(req.job_id)
        self.wait_record.unlink(missing_ok=True)
        return "failed"

    def poll(self):
        """PC가 사용 중이면 대기 상태를 그대로 둔다. 한 번에 최대 한 건을 처리한다."""
        self.store.check_job_access()
        requests = []
        if self.pending_receipt() is None:
            requests = self.queued()
            if not requests:
                return "idle"
        with ExitStack() as stack:
            try:
                stack.enter_context(local_job())
            except FileExistsError:
                return "busy"
            if receipt := self.pending_receipt():
                self._restore(receipt)
            elif requests:
                req = requests[0]
                if missing := self._missing_input(req):
                    return self._wait_for_request(requests, missing)
                self.wait_record.unlink(missing_ok=True)
                now = datetime.now(timezone(timedelta(hours=9)))
                self.active = Active(
                    request=req, run_id=f"run-{now:%Y%m%d-%H%M%S}-{uuid4().hex[:8]}"
                )
                self._save("claim")
            else:
                return "idle"
            return self._process()


def run(worker, args):
    if args.check:
        worker.store.check_job_access()
        waiting = worker.queued()
        print(
            f"{worker.id} · 대기 중인 학습 요청 {len(waiting)}건 · 로컬 처리 기록 {'있음' if worker.pending_receipt() else '없음'}"
        )
        return 0
    sync_started = None
    while True:
        try:
            result = worker.poll()
        except (DriveError, OSError, ValidationError) as exc:
            if args.once:
                raise
            LOG.warning(
                "Drive 처리 보류 · %s",
                str(exc) if isinstance(exc, DriveError) else type(exc).__name__,
            )
            result = "retry"
        if result == "sync":
            sync_started = sync_started or time.monotonic()
            if args.once and time.monotonic() - sync_started >= args.sync_timeout:
                LOG.warning(
                    "Drive 동기화 대기 중 · 같은 설정으로 재실행하면 결과 확인을 이어갑니다."
                )
                return 2
        else:
            sync_started = None
            if args.once:
                print(f"{worker.id} · {result}")
                return 0 if result in ("idle", "succeeded") else 1
        if result not in ("succeeded", "failed"):
            if result in ("waiting", "busy"):
                LOG.info("실행 PC 또는 Drive 동기화 대기 · %s", result)
            time.sleep(args.poll_seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--worker", default=os.getenv("MODUTA_WORKER_ID"), help="이 PC에 할당한 고유 ID"
    )
    parser.add_argument(
        "--drive-root", type=Path, default=os.getenv("MODUTA_DRIVE_ROOT") or None
    )
    parser.add_argument("--models-dir", type=Path, default=Path("data/models/model_c"))
    parser.add_argument(
        "--tracking-dir",
        type=Path,
        default=os.getenv("MODUTA_MLFLOW_DIR") or "data/mlflow",
    )
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument(
        "--request-sync-timeout",
        type=int,
        default=DEFAULT_REQUEST_SYNC_TIMEOUT,
        help="대기열 첫 요청의 request.json 및 원본 Optuna Study 동기화 제한 시간(초, 기본 %(default)s)",
    )
    parser.add_argument(
        "--publish-timeout",
        type=int,
        default=DEFAULT_PUBLISH_TIMEOUT,
        help="99%% 도달 후 원격 모델 게시 확인 제한 시간(초, 기본 %(default)s)",
    )
    parser.add_argument(
        "--sync-timeout",
        type=int,
        default=180,
        help="--once에서 결과 동기화를 기다릴 초",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check", action="store_true", help="쓰기나 학습 없이 대기열만 확인"
    )
    mode.add_argument("--once", action="store_true", help="최대 한 건 처리 후 종료")
    args = parser.parse_args()
    if not args.worker or args.drive_root is None:
        parser.error(
            "--worker와 --drive-root 또는 MODUTA_WORKER_ID와 MODUTA_DRIVE_ROOT를 설정하세요."
        )
    if args.publish_timeout < 1:
        parser.error("게시 확인 제한 시간은 1초 이상이어야 합니다.")
    if args.request_sync_timeout < 1:
        parser.error("요청 동기화 제한 시간은 1초 이상이어야 합니다.")
    if args.poll_seconds < 1 or args.sync_timeout < 0:
        parser.error("조회 간격은 1초 이상, 동기화 제한 시간은 0초 이상이어야 합니다.")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    try:
        with Client.load(jobs=True).session() as session:
            worker = Worker(
                TrainingStore(session),
                args.worker,
                args.drive_root,
                args.models_dir,
                args.tracking_dir,
                publish_timeout=args.publish_timeout,
                request_sync_timeout=args.request_sync_timeout,
            )
            LOG.info("학습 Worker · %s", worker.id)
            return run(worker, args)
    except KeyboardInterrupt:
        LOG.info("Worker 종료 · 진행하던 요청은 다음 실행에서 상태를 정리합니다.")
        return 130
    except ValidationError:
        parser.exit(1, "Worker ID 또는 처리 기록의 형식을 확인하세요.\n")
    except (DriveError, OSError, ValueError) as exc:
        parser.exit(1, f"Worker 오류 · {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
