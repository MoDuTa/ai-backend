"""PC에서 동일한 서울 엔진으로 계산한다. 원본 이력은 브라우저에 전송하지 않는다."""

import gzip
import json
from datetime import date
from hashlib import sha256

from ai_backend.features.data_versions import checksum
from ai_backend.simulation.policies import compare
from ai_backend.simulation.seoul import replay
from ai_backend.training.worker_model import inside

from .job_schema import Policy, Replay


def simulate(worker, task, notify):
    cache = worker.models.parent / "simulation_cache"
    request = worker.active.request
    trace = None
    if isinstance(task, Policy) or task.comparison:
        if isinstance(task, Policy):
            spec = task
        else:
            previous, state = worker.store.get(worker.id, task.comparison)
            spec = previous.operation
            if not isinstance(spec, Policy) or state.state != "succeeded":
                raise ValueError("완료된 정책 비교를 선택하세요.")
        first, last = date.fromisoformat(spec.start), date.fromisoformat(spec.end)

        def progress(day):
            notify(
                5 + int(75 * (day - first).days / ((last - first).days + 1)),
                f"{day} · 정책 비교",
            )

        report = compare(
            worker.drive,
            first,
            last,
            cache,
            spec.reward,
            spec.acceptance,
            spec.radius,
            progress,
            offer_limit=spec.limit,
            daily_budget=spec.budget,
        )
        traces = report.pop("traces")
        if isinstance(task, Policy):
            return report
        # 정책 이력은 프로세스 객체를 외부에서 역직렬화하지 않고 같은 입력에서 다시 만든다.
        if report != state.result:
            raise ValueError("정책 비교 이후 입력이 변경됐습니다.")
        trace = traces[task.policy]
    notify(81 if trace else 10, "서울 대여·반납 이력 준비")
    data = replay(worker.drive, date.fromisoformat(task.day), cache, trace)
    for number, offer in enumerate(data["offers"], 1):
        offer["trip"] = str(number)
    raw = json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()
    if len(raw) > 24 * 1024 * 1024:
        raise ValueError("하루 재생 용량 제한을 초과했습니다.")
    notify(90, "지도 재생 자료 저장")
    packed = gzip.compress(raw, compresslevel=3)
    block = 1536 * 1024
    root = inside(
        worker.drive, worker.drive / "simulation" / "replays" / request.job_id
    )
    root.mkdir(parents=True, exist_ok=False)
    offsets = range(0, len(packed), block)
    parts = [sha256(packed[pos : pos + block]).hexdigest() for pos in offsets]
    summary = {"day": task.day, "mapped_trips": data["mapped_trips"], "parts": parts}
    # 마지막 조각을 쓴 직후 PC가 꺼져도 같은 요청에서 내용을 검증해 복구한다.
    worker._save("replay", result=summary)
    for i, offset in enumerate(offsets):
        with (root / f"{i}.gz.part").open("xb") as stream:
            stream.write(packed[offset : offset + block])
    return summary


def verify_replay(worker):
    request = worker.active.request
    result = worker.active.result or {}
    parts = result.get("parts")
    if (
        not isinstance(request.operation, Replay)
        or request.operation.day != result.get("day")
        or not isinstance(parts, list)
        or not 1 <= len(parts) <= 17
    ):
        raise ValueError("잘못된 재생 기록입니다.")
    root = inside(
        worker.drive, worker.drive / "simulation" / "replays" / request.job_id
    )
    for i, digest in enumerate(parts):
        if checksum(inside(root, root / f"{i}.gz.part")) != digest:
            raise ValueError("저장된 재생 자료가 다릅니다.")
