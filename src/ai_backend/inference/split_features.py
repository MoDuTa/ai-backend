"""고정 인코딩 행과 요청 직전 실적을 학습 열 순서로 결합한다."""

from types import SimpleNamespace

from ai_backend.rebalancing.contracts import Usage
from ai_backend.rebalancing.evaluation.dynamic_features import (
    dynamic_columns,
    simulated_values,
)

from .features import _relations


class LiveColumns:
    def __init__(self, region, columns, neighbors, table):
        self.selected = {
            name: i for i, name in enumerate(columns) if name in dynamic_columns(region)
        }
        self.sources = SimpleNamespace(
            neighbors={
                (method, side): links
                for method, groups in neighbors.items()
                for side, links in groups.items()
            }
        )
        self.history = None
        if any(name.startswith(("recorded_", "nd_")) for name in self.selected):
            # 누적 3개로는 거래가 있던 10분 칸 수를 역산할 수 없다.
            self.history = []
            for history in table["usageHistory"].to_pylist():
                if len(history) != 6:
                    raise ValueError("T4에는 마감 직전 여섯 구간 실적이 필요합니다.")
                self.history.append(tuple(Usage(*pair) for pair in history))

    def fill(self, snapshot, keys, items, data):
        numbers, links = _relations(
            self.selected, tuple(snapshot.by_station), self.sources
        )
        history = None
        if self.history is not None:
            history = {}
            for key, row in snapshot.by_station.items():
                if key not in items:
                    history[key] = (Usage(),) * 6
                    continue
                history[key] = self.history[items[key]]
                if history[key][-1] != row.recent_10m:
                    raise ValueError("T4와 최근 10분 입력이 다릅니다.")
        values = simulated_values(
            snapshot, numbers, links, self.selected, history_by_station=history
        )
        index = {key: i for i, key in enumerate(numbers)}
        positions = [index[k] for k in keys]
        for name, col in self.selected.items():
            data[:, col] = values[name][positions]
