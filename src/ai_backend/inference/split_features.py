"""고정 인코딩 행과 요청 직전 실적을 학습 열 순서로 결합한다."""

from types import SimpleNamespace

from pydantic import TypeAdapter

from ai_backend.api.prediction_input import Identifier
from ai_backend.rebalancing.contracts import Usage
from ai_backend.rebalancing.evaluation.dynamic_features import (
    dynamic_columns,
    simulated_values,
)

from .features import MissingFeatures, _relations

_NEIGHBORS = TypeAdapter(dict[str, dict[str, dict[Identifier, list[Identifier]]]])


class LiveColumns:
    def __init__(self, region, columns, neighbors, table):
        self.selected = {
            name: i for i, name in enumerate(columns) if name in dynamic_columns(region)
        }
        neighbors = _NEIGHBORS.validate_python(neighbors, strict=True)
        self.sources = SimpleNamespace(
            neighbors={
                (method, side): links
                for method, groups in neighbors.items()
                for side, links in groups.items()
            }
        )
        # 교체 전에 모든 원본 지점에 대해 요청 시와 같은 방향·중복·자기 연결 검사를 한다.
        owners = {key for links in self.sources.neighbors.values() for key in links}
        try:
            _relations(self.selected, tuple(owners), self.sources)
        except MissingFeatures as exc:
            raise ValueError("모델 C의 필수 이웃 연결 정보를 확인하세요.") from exc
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
