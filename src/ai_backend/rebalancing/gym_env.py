"""선택 의존성 rl 전용. 서울 전역의 한 시각을 Gymnasium 한 단계로 실행한다."""

from bisect import bisect_left
from collections import Counter
from collections.abc import Callable, Collection
from dataclasses import asdict, replace
from datetime import date, timedelta
from operator import attrgetter

import gymnasium as gym
import numpy as np

from .city_value import CITY_COLUMNS, CITY_MASKS, CITY_TRANSFORMS, CITY_VALID_IF
from .contracts.independent import HistoricalMileageView, MileageView, SeparateDecision
from .engine import SimulationEngine
from .engine.core import STEP
from .experiment_settings import DEFAULT_EXPERIMENT, Experiment
from .fieldops.workload import TruckWork
from .joint_policy import ActionSpace
from .observations import (
    CENTER_COLUMNS,
    HISTORY_WIDTH,
    MILEAGE_WIDTHS,
    STATION_COLUMNS,
    TRUCK_WIDTH,
    CityObservation,
    SlotLayout,
    encode_mileage,
    encode_observation,
    state_schema,
)
from .policies import ForecastMileage
from .truck_partner import FixedMileage

DAY_STEPS = timedelta(days=1) // STEP
DATE_SAMPLING = "shuffled-without-replacement-v1"


def policy_spec(layout: SlotLayout, space: ActionSpace, state_width: int = 56) -> dict:
    """저장 시점과 추론 시점에 같은 입출력 계약을 사용한다."""
    columns, transforms, validity = state_schema(state_width)
    if space == ActionSpace.TRUCK or state_width == TRUCK_WIDTH:
        if space != ActionSpace.TRUCK or state_width != TRUCK_WIDTH:
            raise ValueError("T는 트럭 전용 57열과 3개 행동을 사용합니다.")
        return {
            "version": 6,
            "policy": "T",
            "actions_per_station": space.width,
            "columns": list(columns),
            "transforms": list(transforms),
            "valid_if": list(validity),
            "station_ids": list(layout.station_ids),
            "center_ids": list(layout.center_ids),
            "critic": {"pool": "active_station_mean", "masks": ["any_active"]},
        }
    if state_width in MILEAGE_WIDTHS:
        if space != ActionSpace.MILEAGE:
            raise ValueError("E0-A 관측은 마일리지 행동만 지원합니다.")
        return {
            "version": 8 if state_width == HISTORY_WIDTH else 7,
            **(
                {
                    "history": {
                        "windows": [[0, 30], [30, 60]],
                        "missing": -1,
                        "transform": "log1p",
                    }
                }
                if state_width == HISTORY_WIDTH
                else {}
            ),
            "policy": "E0-A",
            "actions_per_station": space.width,
            "columns": list(columns),
            "transforms": list(transforms),
            "valid_if": list(validity),
            "station_ids": list(layout.station_ids),
            "center_ids": list(layout.center_ids),
            "critic": {"pool": "active_station_mean", "masks": ["any_active"]},
            "neighbors": {
                "meters": 300,
                "count": 3,
                "missing_usage": -1,
                "usage": "log1p",
            },
        }
    return {
        "version": 3 if state_width == 56 else 4,
        "critic": {
            "pool": "active_station_mean",
            "columns": list(CITY_COLUMNS),
            "transforms": list(CITY_TRANSFORMS),
            "valid_if": dict(CITY_VALID_IF),
            "masks": list(CITY_MASKS),
        },
        "transforms": list(transforms),
        "valid_if": list(validity),
        "policy": space.value,
        "actions_per_station": space.width,
        "station_ids": list(layout.station_ids),
        "center_ids": list(layout.center_ids),
        "columns": [*STATION_COLUMNS, *CENTER_COLUMNS]
        if state_width == 56
        else list(columns),
    }


class RebalancingEnv(gym.Env[np.ndarray, np.ndarray]):
    """날짜와 난수 시드로 새 엔진을 만들고, 모든 날짜에 같은 슬롯을 사용한다."""

    def __init__(
        self,
        days: Collection[date],
        layout: SlotLayout,
        make_engine: Callable[[date, int], SimulationEngine],
        *,
        space: ActionSpace = ActionSpace.JOINT,
        holidays: Collection[date] = (),
        max_steps: int = DAY_STEPS,
        state_width: int = 56,
        experiment: Experiment = DEFAULT_EXPERIMENT,
        fixed_mileage: FixedMileage | None = None,
        mileage_rule: str = "C1",
    ):
        super().__init__()
        if not days or any(type(day) is not date for day in days):
            raise ValueError("실행할 날짜가 필요합니다.")
        if not layout.station_ids:
            raise ValueError("대여소 슬롯이 필요합니다.")
        if type(max_steps) is not int or not 1 <= max_steps <= DAY_STEPS:
            raise ValueError(f"실행 제한은 1~{DAY_STEPS}단계여야 합니다.")
        self.days = tuple(sorted(set(days)))
        self._date_order: tuple[date, ...] = ()
        self._date_position = 0
        self.layout = layout
        self.space = ActionSpace(space)
        if fixed_mileage is not None and self.space is not ActionSpace.TRUCK:
            raise ValueError("고정 마일리지 상대 정책은 T 학습에서만 사용합니다.")
        if mileage_rule not in ("C0", "C1", "C2", "C3") or (
            mileage_rule != "C1"
            and (self.space is not ActionSpace.TRUCK or fixed_mileage is not None)
        ):
            raise ValueError("T 학습용 마일리지 정책을 확인하세요.")
        self.mileage_rule = mileage_rule
        self.fixed_mileage = fixed_mileage
        self._rule = ForecastMileage()
        if mileage_rule in ("C2", "C3"):
            from .mileage_rules import SeoulRule

            self._rule = SeoulRule(mileage_rule)
        self._make_engine = make_engine
        self.holidays = frozenset(holidays)
        self._max_steps = max_steps
        # 실제 승인액은 원장과 평가표에 보존하고 T의 학습 손실에서만 제외한다.
        self.experiment = (
            replace(experiment, approved_points=0)
            if self.space is ActionSpace.TRUCK
            else experiment
        )
        if self.space is ActionSpace.TRUCK and experiment.lead_minutes != 2:
            raise ValueError("T는 적용 2분 전 입력만 사용합니다.")
        self._city: CityObservation | None = None
        self._truncated_city: CityObservation | None = None
        self._engine: SimulationEngine | None = None
        self.last_monthly_remaining: int | None = None
        n = len(layout.station_ids)
        policy_spec(layout, self.space, state_width)
        self.state_width = state_width
        # 재고 전망은 음수이거나 수용량을 초과할 수 있다. 관측기는 비유한 값을 거부한다.
        limit = np.finfo(np.float32).max
        self.observation_space = gym.spaces.Box(
            -limit, limit, (n, state_width), dtype=np.float32
        )
        self.action_space = gym.spaces.MultiDiscrete(np.full(n, self.space.width))

    def policy_spec(self) -> dict:
        """고정 크기 정책을 로드하기 전 비교할 JSON 호환 입출력 명세."""
        return policy_spec(self.layout, self.space, self.state_width)

    def training_inputs(self) -> dict:
        """날짜별 초기 상태를 같은 시드로 비교한다. 실제 학습용 난수는 소비하지 않는다."""
        return {
            "max_steps": self._max_steps,
            "days": {
                day.isoformat(): self._make_engine(day, 0).training_signature()
                for day in self.days
            },
        }

    def check_policy(self, spec: dict) -> None:
        if self.policy_spec() != spec:
            raise ValueError(
                "정책의 관측 열, 대여소·센터 슬롯 또는 행동 구성이 다릅니다."
            )

    @property
    def current(self) -> CityObservation:
        """정책이 현재 시점의 센터 연결과 활성 슬롯을 같은 순서로 읽는다."""
        if self._city is None:
            raise gym.error.ResetNeeded("먼저 reset()으로 하루를 시작하세요.")
        return self._city

    @property
    def truncated_city(self) -> CityObservation:
        """조기 중단 직후의 가치 계산에만 쓴다. 다음 행동은 reset 이후에 허용한다."""
        if self._truncated_city is None:
            raise gym.error.ResetNeeded("조기 중단 관측이 없습니다.")
        return self._truncated_city

    def action_masks(self) -> np.ndarray:
        """현재 관측과 같은 순서로 펼친 5N 또는 15N개의 허용 여부."""
        return self.space.masks(self.current)

    def _observe(self, engine: SimulationEngine) -> CityObservation:
        state = engine.observe()
        self.observation_region = state.region
        if self.state_width in MILEAGE_WIDTHS:
            if engine.lead_minutes != 2:
                raise ValueError("E0-A는 적용 2분 전 마감이 필요합니다.")
            view_type = (
                HistoricalMileageView
                if self.state_width == HISTORY_WIDTH
                else MileageView
            )
            view = view_type.from_input(state)
            return encode_mileage(view, self.layout, holidays=self.holidays)
        return encode_observation(
            state,
            layout=self.layout,
            holidays=self.holidays,
            state_width=self.state_width,
        )

    def _info(self, city: CityObservation | None, blocked: int) -> dict:
        assert self._engine is not None
        return {
            "day": self._day.isoformat(),
            "episode_seed": self._episode_seed,
            "step": self._steps,
            "at": self._engine.snapshot.at.isoformat(),
            "observation_cutoff": self._engine.observation_cutoff.isoformat(),
            "bike_total": self._engine.balance.total,
            "active": int(city.active.sum()) if city is not None else 0,
            "inactive": dict(Counter(r for r in city.inactive_reason if r))
            if city is not None
            else {},
            "recent_window_counts": (
                city.window_valid[city.active].sum(axis=0).tolist()
                if city is not None
                else [0, 0, 0]
            ),
            "blocked_actions": blocked,
            "total_blocked_actions": self._blocked,
        }

    def replay_proof(self):
        if self._engine is None or self._steps == 0:
            raise ValueError("재개할 운영일 진행 상태가 없습니다.")
        return {
            "day": self._day.isoformat(),
            "seed": self._episode_seed,
            "position": self._steps,
            "schedule": self.date_schedule(),
            **self._engine.replay_proof(),
        }

    def date_schedule(self) -> dict:
        """다음 날짜와 시민 시드를 재현하는 JSON 호환 상태."""
        return {
            "order": [day.isoformat() for day in self._date_order],
            "position": self._date_position,
            "rng": self.np_random.bit_generator.state,
        }

    def restore_date_schedule(self, state: object) -> None:
        if not isinstance(state, dict) or state.keys() != {"order", "position", "rng"}:
            raise ValueError("체크포인트의 날짜 순열이 잘못되었습니다.")
        order = state["order"]
        position = state["position"]
        expected = sorted(day.isoformat() for day in self.days)
        if (
            not isinstance(order, list)
            or not all(isinstance(day, str) for day in order)
            or (order and sorted(order) != expected)
            or type(position) is not int
            or not 0 <= position <= len(order)
        ):
            raise ValueError("체크포인트의 날짜 순열 또는 읽기 위치가 잘못되었습니다.")
        try:
            self.np_random.bit_generator.state = state["rng"]
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError("체크포인트의 날짜 난수 상태가 잘못되었습니다.") from exc
        self._date_order = tuple(date.fromisoformat(day) for day in order)
        self._date_position = position

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.close()
        if seed is not None:
            self._date_order = ()
            self._date_position = 0
        options = options or {}
        if options.keys() - {"day"}:
            raise ValueError("reset 옵션은 day만 지원합니다.")
        # 진행 중인 하루는 날짜 선택 직전 상태부터 복원한다.
        self.episode_schedule = self.date_schedule()
        if "day" in options:
            day = options["day"]
            if day not in self.days:
                raise ValueError("실행 목록에 없는 날짜입니다.")
        else:
            if self._date_position == len(self._date_order):
                self._date_order = tuple(
                    self.days[i] for i in self.np_random.permutation(len(self.days))
                )
                self._date_position = 0
            day = self._date_order[self._date_position]
            self._date_position += 1
        episode_seed = int(self.np_random.integers(2**32))
        engine = self._make_engine(day, episode_seed)
        at = engine.snapshot.at
        hour = 1 if getattr(engine, "operating_day", None) else 0
        if at.date() != day or at.hour != hour or at.minute:
            start = "01시" if hour else "자정"
            raise ValueError(f"선택한 날짜의 한국 시간 {start} 시작 시각을 확인하세요.")
        self.dispatch_history = engine.track_dispatch()
        city = self._observe(engine)
        self._engine, self._city = engine, city
        self._day, self._episode_seed = day, episode_seed
        self._steps = self._blocked = 0
        return city.joined(), self._info(city, 0)

    @property
    def episode_steps(self) -> int:
        return self._max_steps

    def step(self, action: np.ndarray):
        city = self.current
        result = self.simulate_step(action)
        self.after_step(city, result)
        return result

    def after_step(self, city, result) -> None:
        """UI의 진행 집계는 두 병렬 환경에서도 수집 스레드에서 호출한다."""

    def simulate_step(self, action: np.ndarray, *, training: bool = False):
        current = self.current
        if current.tashu_operating:
            # PPO가 기록한 확률과 실제 적용 행동을 일치시킨다.
            actions, blocked = self.space.decode(current, action), 0
        else:
            actions, blocked = self.space.decode_masked(current, action)
        assert self._engine is not None
        # 무결성 오류가 발생한 구간은 다시 진행하지 않는다. 예외는 호출자에게 전달한다.
        self._city = None
        if self.space is ActionSpace.TRUCK and self.mileage_rule != "C0":
            # 두 결정 모두 같은 마감 상태에서 계산한 뒤 엔진을 한 번만 전진한다.
            state = self._engine.observe()
            if self.fixed_mileage is None:
                offers = {k: a.mileage for k, a in self._rule.decide(state).items()}
            else:
                offers = self.fixed_mileage.policy.evaluate(state).offers
            actions = SeparateDecision(
                offers,
                {key: a.intervention for key, a in actions.items()},
            ).actions()
        if self.mileage_rule == "C0":
            result = self._engine.step_campaign_truck(actions)
        else:
            result = self._engine.step(actions)
        self._steps += 1
        self._blocked += blocked
        terminated = self._steps == DAY_STEPS
        truncated = not terminated and self._steps == self._max_steps
        # 하루 끝에는 다음 날 예측을 조회하지 않는다. 조기 중단에는 가치 추정용 관측을 남긴다.
        city = None if terminated else self._observe(self._engine)
        if training:
            observation = None
            info = {"day": self._day.isoformat(), "blocked_actions": blocked}
        else:
            observation = (
                np.zeros(self.observation_space.shape, dtype=np.float32)
                if city is None
                else city.joined()
            )
            info = self._info(city, blocked)
        # 월 잔액은 진행 화면에서만 읽는다. 정책에 전달되는 info에도 싣지 않는다.
        self.last_monthly_remaining = (
            result.closing_budget.remaining if result.closing_budget else None
        )
        if self.observation_region == "seoul" and self.state_width in (
            *MILEAGE_WIDTHS,
            TRUCK_WIDTH,
        ):
            trips = self._engine.input_trips
            end = result.snapshot.at
            start_key = attrgetter("start")
            info["seoul_requests"] = bisect_left(
                trips, end, key=start_key
            ) - bisect_left(trips, end - STEP, key=start_key)
        if not training:
            info["decision_active"] = int(current.active.sum())
            if self.space is ActionSpace.TRUCK:
                free = (
                    self.space.masks(current).reshape(-1, self.space.width).sum(axis=1)
                    > 1
                )
                info["truck_choices"] = int(free.sum())
                info["truck_forced"] = info["decision_active"] - info["truck_choices"]
                info["truck_delegated"] = int(
                    (current.active & current.truck_delegate).sum()
                )
                if current.truck_status:
                    counts = Counter(mode for mode, _ in current.truck_status)
                    info["truck_delegated"] = counts["delegated"]
                    info["truck_forced"] = counts["forced_zero"]
                    info["truck_deferred"] = counts["deferred"]
                    info["truck_excluded"] = counts["excluded"]
                    info["truck_voluntary_zero"] = sum(
                        mode == "choice" and int(action[i]) == 0
                        for i, (mode, _) in enumerate(current.truck_status)
                    )
        reward = result.reward
        work = TruckWork.from_result(result)
        if terminated:
            # 144번째 전이에만 추가한다. 중단·Rollout 경계에는 원장과 차량을 그대로 둔다.
            settlement = self._engine.settle_day()
            # 월말에는 정산 중 월이 바뀔 수 있으므로 지급액을 직접 차감하지 않는다.
            budget = self._engine.budget
            self.last_monthly_remaining = (
                budget.remaining if budget is not None else None
            )
            reward = reward.with_settlement(settlement.reward)
            info["settlement"] = settlement.summary(self.experiment.weights)
            work = TruckWork.total(
                (
                    work,
                    TruckWork(
                        completed_delivery=info["settlement"]["completed_delivery"],
                        completed_pickup=info["settlement"]["completed_pickup"],
                    ),
                )
            )
        info["seoul"] = asdict(reward.seoul)
        info["truck_work"] = asdict(work)
        if not training and self.space is ActionSpace.TRUCK:
            info["truck_loss_terms"] = reward.seoul.losses(
                weights=self.experiment.weights
            )
        if not training:
            info["by_center"] = {
                key: asdict(terms) for key, terms in reward.by_center.items()
            }
        if truncated:
            self._truncated_city = city
        else:
            self._city = city
        return (
            observation,
            reward.seoul.score(weights=self.experiment.weights),
            terminated,
            truncated,
            info,
        )

    def close(self) -> None:
        self._engine = self._city = self._truncated_city = None
        self.last_monthly_remaining = None
