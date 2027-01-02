"""서울 전용 가상 시민 설정. 실제 회원 식별자와 무관하다."""

from collections import Counter
from dataclasses import dataclass
from hashlib import blake2b
from random import Random


def _draw(key: str, size: int) -> int:
    return int.from_bytes(blake2b(key.encode(), digest_size=8).digest(), "big") % size


@dataclass(frozen=True, slots=True)
class SeoulMileage:
    pool_size: int = 50_000
    frequent: bool = False
    history: str = "U0"
    late: str = "L0"

    def __post_init__(self):
        if (
            type(self.pool_size) is not int
            or self.pool_size < 1
            or type(self.frequent) is not bool
            or self.late not in ("L0", "L1", "L2")
            or self.history not in ("U0", "U1", "U2", "U3")
            or ((self.frequent or self.history == "U3") and self.pool_size < 5)
        ):
            raise ValueError("서울 가상 이용자 규모와 반복 배정 조건을 확인하세요.")

    def assumed_late(self, duration):
        # 실제 이용권·유예시간이 없는 모의 대조만 적용한다.
        minutes = {"L0": None, "L1": 120, "L2": 60}[self.late]
        return minutes is not None and duration.total_seconds() > minutes * 60

    def rider(self, seed: int, trip_id: str) -> str:
        key = f"{seed}/seoul/rider/{trip_id}"
        if not self.frequent:
            # 기존 균등 배정과 같은 키를 사용한다.
            return f"sim-{_draw(key, self.pool_size)}"
        # 민감도 가정. 앞 20%의 이용자에게 절반의 요청을 배정한다.
        head = self.pool_size // 5
        if _draw(key + "/group", 2) == 0:
            return f"sim-{_draw(key, head)}"
        return f"sim-{head + _draw(key, self.pool_size - head)}"

    def opening(self, seed, at, spent, upper):
        """기지급액을 100P 칸에 비복원 추출한다. 당일 등장하지 않은 이용자도 포함한다."""
        if self.history not in ("U2", "U3"):
            raise ValueError("예산 기반 초기화만 가능합니다.")
        if self.history == "U2":
            return distribute_opening("seoul", seed, at, spent, upper, self.pool_size)
        units = spent // 100
        if units > upper * self.pool_size:
            raise ValueError(
                "가상 이용자 수와 개인 지급 한도로 기초 집행액을 배분할 수 없습니다."
            )
        rng = Random(f"seoul-opening-v1/{seed}/{at:%Y-%m}")
        monthly = Counter()

        def assign(start, count, tickets):
            for slot in rng.sample(range(count * upper), tickets):
                monthly[f"sim-{start + slot // upper}"] += 100

        # P4의 상위 그룹과 동일한 ID 대역. 그룹별 지급 가능 총량을 넘지 않는다.
        head = self.pool_size // 5
        tail = self.pool_size - head
        first = max(units - tail * upper, min(units // 2, head * upper))
        assign(0, head, first)
        assign(head, tail, units - first)
        return dict(monthly)


def distribute_opening(region, seed, at, spent, upper, pool_size):
    """U2 전체 이용자 풀에서 개인별 100P 칸을 비복원 추출한다."""
    if spent % 100 or spent > upper * pool_size * 100:
        raise ValueError(
            "가상 이용자 수와 개인 지급 한도로 기초 집행액을 배분할 수 없습니다."
        )
    rng = Random(f"{region}-opening-v1/{seed}/{at:%Y-%m}")
    monthly = Counter()
    for slot in rng.sample(range(pool_size * upper), spent // 100):
        monthly[f"sim-{slot // upper}"] += 100
    return dict(monthly)
