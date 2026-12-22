"""Inference contract for a return incentive at the originally intended station."""

from collections.abc import Callable
from dataclasses import dataclass, field
from importlib import import_module
from numbers import Integral
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ai_backend.simulation.replay import ReplayInputs


@dataclass(frozen=True)
class Candidate:
    station_no: int
    stock: int
    detour_seconds: int


@dataclass(frozen=True)
class ReturnObservation:
    time_kst_seconds: int
    station_no: int
    stock: int
    candidates: tuple[Candidate, ...]
    reward_points: int
    remaining_offers: int
    remaining_budget: int


# None skips the offer. Otherwise return a station_no from observation.candidates.
ReturnPolicy = Callable[[ReturnObservation], int | None]


def load_policy(factory_path: str) -> ReturnPolicy:
    """Load a trusted local Python factory once per comparison, outside the UI loop."""
    try:
        module, name = factory_path.split(":")
        policy = getattr(import_module(module), name)()
        if not callable(policy):
            raise TypeError("팩토리는 호출 가능한 정책을 반환해야 합니다.")
    except Exception as exc:
        raise ValueError(
            f"강화학습 정책을 불러올 수 없습니다 ({factory_path}): {exc}"
        ) from exc
    return policy


def choose(policy: ReturnPolicy, observation: ReturnObservation) -> Candidate | None:
    try:
        action = policy(observation)
    except Exception as exc:
        raise ValueError(f"반납 정책 추론 실패: {exc}") from exc
    if action is None:
        return None
    if isinstance(action, Integral) and not isinstance(action, bool):
        for candidate in observation.candidates:
            if candidate.station_no == action:
                return candidate
    raise ValueError(f"정책이 후보에 없는 대여소 번호를 반환했습니다: {action!r}")


@dataclass(frozen=True)
class Diversion:
    planned_station: int
    target: int
    offered_at: int
    arrived_at: int


@dataclass
class PolicyTrace:
    inputs: "ReplayInputs"
    missed: set[int] = field(default_factory=set)
    diversions: dict[int, Diversion] = field(default_factory=dict)
    declined: dict[int, Diversion] = field(default_factory=dict)
    # Trip IDs contain the source month and CSV row number. Store two event flags
    # in one byte per source row so a multi-day comparison need not keep sets of IDs.
    _events: dict[int, bytearray] = field(default_factory=dict, repr=False)

    DEPARTURE = 1
    RETURN = 2

    def record(self, trip: int, event: int) -> None:
        month, row = divmod(trip, 1 << 32)
        if month not in self._events:
            self._events[month] = bytearray()
        flags = self._events[month]
        if row >= len(flags):
            flags.extend(bytes(row + 1 - len(flags)))
        flags[row] |= event

    def events_for(self, trip: int) -> int:
        month, row = divmod(trip, 1 << 32)
        flags = self._events.get(month)
        return flags[row] if flags is not None and row < len(flags) else 0
