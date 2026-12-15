"""복구 단계의 종료 시각을 현재 실행 문맥의 HTTP·rclone 호출에 적용한다."""

import time
from contextlib import contextmanager
from contextvars import ContextVar

_stop: ContextVar[float | None] = ContextVar("collection_stop", default=None)


@contextmanager
def time_limit(until):
    token = _stop.set(until)
    try:
        yield
    finally:
        _stop.reset(token)


def remaining_seconds():
    """일반 수집과 Pages 게시는 기존처럼 별도 복구 마감 없이 실행한다."""
    until = _stop.get()
    if until is None:
        return None
    seconds = until - time.monotonic()
    if seconds <= 0:
        raise TimeoutError("복구 단계 시간 초과")
    return seconds
