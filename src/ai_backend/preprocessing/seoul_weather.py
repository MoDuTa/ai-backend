"""서울 월별 학습에 쓰는 시간별 실황을 보완한다. 원본과 보완값은 분리한다."""

from collections import Counter, defaultdict
from datetime import datetime, timedelta
from statistics import median

HOUR = timedelta(hours=1)
Grid = tuple[int, int]
# 서울 자료의 이상 후보 선별 범위다. 강수형태 코드 4는 의미 확인 전까지 보존한다.
LIMITS = {
    "temperature_c": (-40, 50),
    "precipitation_1h_mm": (0, 200),
    "relative_humidity_pct": (0, 100),
    "wind_speed_ms": (0, 60),
    "precipitation_type": (0, 4),
}
PREVIOUS_FIRST = {"relative_humidity_pct", "wind_speed_ms"}


def _valid(name: str, value: float | None) -> bool:
    lo, hi = LIMITS[name]
    return (
        value is not None
        and lo <= value <= hi
        and (name != "precipitation_type" or int(value) == value)
    )


def _adjacent(name, values):
    if name == "precipitation_type":
        # 중앙값을 쓰면 관측되지 않은 강수형태가 생긴다. 동률이면 작은 코드로 고정한다.
        counts = Counter(values)
        return min(counts, key=lambda code: (-counts[code], code))
    return median(values)


def repair_grid_hours(
    rows,
    fields: tuple[str, ...],
    start: datetime,
    end: datetime,
    grids: set[Grid],
    fixed_grids: set[Grid],
):
    """관측 기준 [start, end) 구간을 만든다. start 직전 정각도 입력으로 받는다.

    북부 고정 매핑도 재보완 없이 사용할 수 있도록 현재와 직전 원본을 함께 반환한다.
    """
    hours = defaultdict(dict)
    invalid = Counter()
    for at, x, y, *values in rows:
        if not start - HOUR <= at < end or at.minute or at.second or at.microsecond:
            continue
        grid = (x, y)
        if grid in hours[at]:
            raise ValueError(f"서울 실황 중복 키 {at} {grid}")
        for i, name in enumerate(fields):
            if not _valid(name, values[i]):
                if at >= start and values[i] is not None:
                    invalid[name] += 1
                values[i] = None
        hours[at][grid] = values

    # 2022년 두 번 발생한 전 격자 장애만 식별한다. 겨울철 실제 -1°C는 유지한다.
    if "temperature_c" in fields:
        temp = fields.index("temperature_c")
        for at, observed in hours.items():
            if len(observed) == 32 and all(
                v[temp] == -1 and v.count(None) == 3 for v in observed.values()
            ):
                for values in observed.values():
                    values[temp] = None
                if at >= start:
                    invalid["temperature_c"] += len(observed)

    outputs, fills = [], []
    empty = [None] * len(fields)
    at = start
    while at < end:
        observed = hours.get(at, {})
        prior = hours.get(at - HOUR, {})
        # 결측 행 자체가 없어도 학습에 필요한 격자의 해당 시각을 검사한다.
        for x, y in sorted(grids | observed.keys() | prior.keys()):
            grid = (x, y)
            raw = observed.get(grid, empty)
            previous = prior.get(grid, empty)
            result = raw.copy()
            if grid not in fixed_grids and None in raw:
                neighbors = ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1))
                for i, name in enumerate(fields):
                    if raw[i] is not None:
                        continue
                    sources = [
                        g for g in neighbors if observed.get(g, empty)[i] is not None
                    ]
                    if previous[i] is not None and (
                        name in PREVIOUS_FIRST or not sources
                    ):
                        result[i] = previous[i]
                        method, sources = "previous_hour", [grid]
                    elif sources:
                        result[i] = _adjacent(name, [observed[g][i] for g in sources])
                        method = "adjacent"
                    else:
                        continue
                    fills.append(
                        {
                            "observed_at_kst": at.isoformat(),
                            "grid": grid,
                            "column": name,
                            "method": method,
                            "source_grids": sources,
                        }
                    )
            outputs.append((at, x, y, *result, *raw, *previous))
        at += HOUR
    return outputs, {"invalid_counts": dict(invalid), "fills": fills}
