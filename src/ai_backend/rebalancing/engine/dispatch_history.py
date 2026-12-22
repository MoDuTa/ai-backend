"""현재 에피소드에서 시간 제한 경로 탐색기가 확정한 배차만 보존한다."""

from collections import deque
from contextlib import contextmanager


class DispatchHistory:
    def __init__(self):
        self.records: list[dict] = []
        self._pending: deque[dict] | None = None

    @contextmanager
    def replay(self, records):
        """저장 지점까지 전부 소비하면 이후 결정은 다시 실시간으로 계산한다."""
        if self.records or self._pending is not None or not isinstance(records, list):
            raise ValueError("새 에피소드와 유효한 배차 기록이 필요합니다.")
        self._pending = deque(records)
        try:
            yield
            if self._pending:
                raise ValueError("재개 후 사용하지 않은 배차 기록이 남았습니다.")
        finally:
            self._pending = None

    def next_saved(self, at, center, full):
        if self._pending is None:
            return None
        if not self._pending:
            raise ValueError("재개할 배차 기록이 부족합니다.")
        row = self._pending.popleft()
        if (row["at"], row["center"], row["full"]) != (at.isoformat(), center, full):
            raise ValueError("저장한 배차 시각·센터·계획 종류가 다릅니다.")
        # 이어서 다시 저장해도 최초 시각부터 복원할 수 있어야 한다.
        self.records.append(row)
        return row

    def record(self, at, center, full, status, routes):
        self.records.append(
            {
                "at": at.isoformat(),
                "center": center,
                "full": full,
                "status": status,
                "routes": {
                    key: [visit.visit_id for visit in route]
                    for key, route in routes.items()
                },
            }
        )
