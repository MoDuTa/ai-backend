"""수집 요청과 복구 단계의 종료 시각을 현재 실행 문맥의 HTTP·rclone 호출에 적용한다."""

import time
from contextlib import contextmanager
from contextvars import ContextVar

_stop: ContextVar[float | None] = ContextVar("collection_stop", default=None)


@contextmanager
def time_limit(until):
    # 기상 페이지의 제한으로 바깥 복구 작업의 마감을 연장하지 않는다.
    outer = _stop.get()
    if outer is not None:
        until = outer if until is None else min(outer, until)
    token = _stop.set(until)
    try:
        yield
    finally:
        _stop.reset(token)


def remaining_seconds():
    """현재 작업에 남은 초를 반환한다. 제한이 없는 경우에는 None이다."""
    until = _stop.get()
    if until is None:
        return None
    seconds = until - time.monotonic()
    if seconds <= 0:
        raise TimeoutError("수집 단계 시간 초과")
    return seconds
