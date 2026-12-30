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

    def matches(self, station, index):
        # LightGBM은 결측 입력에도 예측값을 반환하므로 불일치 행은 추론 전에 뺀다.
        return self.history is None or self.history[index][-1] == station.recent_10m

    def fill(self, snapshot, keys, items, data):
        numbers, links = _relations(
            self.selected, tuple(snapshot.by_station), self.sources
        )
        history = None
        if self.history is not None:
            # 만료·불일치 지점의 과거 실적은 정상 이웃의 N-D 집계에도 포함하지 않는다.
            history = dict.fromkeys(snapshot.by_station, (Usage(),) * 6)
            history.update((key, self.history[items[key]]) for key in keys)
        values = simulated_values(
            snapshot, numbers, links, self.selected, history_by_station=history
        )
        index = {key: i for i, key in enumerate(numbers)}
        positions = [index[k] for k in keys]
        for name, col in self.selected.items():
            data[:, col] = values[name][positions]
