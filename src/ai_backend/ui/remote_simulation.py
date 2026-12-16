"""기존 재생 화면이 요청한 결과만 대기한다. 화면을 닫아도 PC의 작업은 유지된다."""

import asyncio

from ai_backend.drive.auth import DriveError
from ai_backend.drive.job_schema import TERMINAL, Policy, Replay
from ai_backend.drive.remote_replay import read_replay
from ai_backend.drive.training_requests import open_store


def lookup_job(worker, job):
    with open_store() as store:
        return store.get(worker, job)


class RemoteSimulation:
    def __init__(self, actions):
        self.actions = actions
        self.generation = 0
        self.pending = None

    def invalidate(self):
        self.generation += 1
        self.pending = None

    async def restore(self, worker, job):
        from ai_backend.drive.job_store import JOB_ID

        if worker not in self.actions.service.workers:
            raise ValueError("등록된 실행 PC를 선택하세요.")
        try:
            request, state = await self.actions.io(
                lookup_job, worker, JOB_ID.validate_python(job)
            )
            if state.state != "succeeded" or not state.result:
                raise ValueError("완료된 시뮬레이션 작업을 선택하세요.")
            task = request.operation
            if isinstance(task, Policy):
                return task, {
                    **state.result,
                    "traces": {key: (key, job) for key in ("baseline", "fixed")},
                }
            if isinstance(task, Replay):
                data = await self.actions.io(read_replay, request, state.result)
                if data is None:
                    raise ValueError("아직 재생 파일이 동기화되지 않았습니다.")
                return task, data
            raise ValueError("기간 비교 또는 하루 재생 요청만 열 수 있습니다.")
        except DriveError as exc:
            raise ValueError(str(exc)) from exc

    async def submit(self, worker, task, status):
        self.generation += 1
        generation = self.generation

        def current():
            return (
                generation == self.generation
                and not status.is_deleted
                and worker == self.actions.worker.value
            )

        if not current():
            return None
        io = self.actions.io
        service = self.actions.service
        try:
            if self.pending is None or (worker, task) != (
                self.pending.worker_id,
                self.pending.operation,
            ):
                prepared = await io(
                    service.prepare_task, worker, self.actions.email, task
                )
                if not current():
                    return None
                self.pending = prepared
            request = self.pending
            await io(service.publish, request)
            if not current():
                return None
            status.set_text(
                f"{request.job_id} · PC 대기 중 · 화면을 닫아도 작업은 계속됩니다."
            )
            for _ in range(180):
                if not current():
                    return None
                await asyncio.sleep(10)
                if not current() or self.pending != request:
                    return None
                saved, state = await io(lookup_job, worker, request.job_id)
                if not current():
                    return None
                if saved != request:
                    raise ValueError("요청 정보가 변경됐습니다.")
                status.set_text(
                    f"{request.job_id} · {state.progress}% · {state.message}"
                )
                if state.state not in TERMINAL:
                    continue
                if state.state != "succeeded":
                    self.pending = None
                    raise ValueError(state.message or "작업 취소")
                if isinstance(task, Policy):
                    self.pending = None
                    return {
                        **state.result,
                        "traces": {
                            k: (k, request.job_id) for k in ("baseline", "fixed")
                        },
                    }
                result = await io(read_replay, request, state.result)
                if not current():
                    return None
                if result is not None:
                    self.pending = None
                    return result
                status.set_text("재생 파일 동기화 대기 중…")
            raise ValueError("같은 조건으로 다시 누르면 기존 요청을 확인합니다.")
        except (DriveError, ValueError) as exc:
            if not current():
                return None
            raise ValueError(str(exc)) from exc

    async def compare(
        self,
        status,
        worker,
        first,
        last,
        cache,
        reward,
        acceptance,
        radius,
        progress,
        *,
        offer_limit,
        daily_budget,
        rl_factory,
    ):
        return await self.submit(
            worker,
            Policy(
                start=first.isoformat(),
                end=last.isoformat(),
                reward=reward,
                acceptance=acceptance,
                radius=radius,
                limit=offer_limit,
                budget=daily_budget,
            ),
            status,
        )

    async def replay(self, status, worker, day, cache, trace, snapshot_day):
        policy, comparison = trace or ("actual", None)
        return await self.submit(
            worker,
            Replay(day=day.isoformat(), policy=policy, comparison=comparison),
            status,
        )
