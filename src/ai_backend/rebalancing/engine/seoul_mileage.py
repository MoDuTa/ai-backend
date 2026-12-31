"""서울 전용 가상 시민 설정. 실제 회원 식별자와 무관하다."""

from dataclasses import dataclass
from hashlib import blake2b


def _draw(key: str, size: int) -> int:
    return int.from_bytes(blake2b(key.encode(), digest_size=8).digest(), "big") % size


@dataclass(frozen=True, slots=True)
class SeoulMileage:
    pool_size: int = 50_000
    frequent: bool = False

    def __post_init__(self):
        if (
            type(self.pool_size) is not int
            or self.pool_size < 1
            or type(self.frequent) is not bool
            or (self.frequent and self.pool_size < 5)
        ):
            raise ValueError("서울 가상 이용자 규모와 반복 배정 조건을 확인하세요.")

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
