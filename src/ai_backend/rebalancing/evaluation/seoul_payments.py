"""서울 독립형 정책의 지급 경계와 백엔드 배정식 대조. 공용 배정표는 수정하지 않는다."""

from ..contracts.state import _count


def backend_seoul_share(national_limit, stations, previous):
    """전월 계획과 예산이 모두 있는 지역의 (전월 대여소 수, 잠재액)을 받는다."""
    _count(national_limit)
    for value in stations.values():
        _count(value)
    for count, amount in previous.values():
        _count(count)
        _count(amount)
    if "seoul" not in stations:
        raise ValueError("서울 월초 대여소 수가 필요합니다.")
    previous_count = sum(row[0] for row in previous.values())
    previous_points = sum(row[1] for row in previous.values())
    weights = {
        region: previous[region][1]
        if region in previous
        else (n * previous_points // previous_count if previous_count else 0)
        for region, n in stations.items()
    }
    size, total = sum(stations.values()), sum(weights.values())
    n, q = stations["seoul"], weights["seoul"]
    if not total:
        return national_limit * n // size if size else 0
    if not size:
        return national_limit * 9 * q // (10 * total)
    return national_limit * (n * total + 9 * q * size) // (10 * size * total)


class SeoulPayments:
    """같은 처리월의 당일 승인과 종료 정산을 시간순으로 검사한다."""

    def __init__(self, at, budget):
        self.start = at
        self.remaining = budget.remaining if budget else None
        self.times = {
            name: None
            for name in ("below_200_at", "below_100_at", "below_10_at", "zero_at")
        }
        self._check(at)

    def _check(self, at):
        if self.remaining is not None:
            for name, threshold in zip(self.times, (200, 100, 10, 1), strict=True):
                if self.times[name] is None and self.remaining < threshold:
                    self.times[name] = at.isoformat()

    def payment(self, p):
        if (
            self.remaining is not None
            and p.approved
            and (p.at.year, p.at.month) == (self.start.year, self.start.month)
        ):
            self.remaining -= p.approved
            if self.remaining < 0:
                raise ValueError("서울 처리월 잔액을 초과한 지급입니다.")
            self._check(p.at)
