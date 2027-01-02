"""10분 단위 서울 전역 정책 결정과 사건 실행. 외부 서비스나 파일 경로를 참조하지 않는다."""

from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from itertools import chain
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from ..fieldops.workload import DispatchCheck

from ..contracts import (
    CenterState,
    CityBudget,
    DemandPredictor,
    DispatchPolicy,
    MileagePolicy,
    NetworkSnapshot,
    PolicyDecision,
    PolicyInput,
    StationAction,
    TruckTask,
)
from ..contracts.independent import SeparateDecision, SplitPolicy
from ..contracts.state import PendingWork, check_lead
from .balance import BikeBalance, ConservationError, Fleet, _RedirectedReturn
from .citizens import (
    CitizenChoice,
    CitizenResponse,
    OfferNetwork,
    Opportunity,
    RentalWalk,
    ReturnOption,
)
from .cutoff import LEAD, CutoffWindow, Opening
from .dispatch_history import DispatchHistory
from .events import EventKind, EventQueue, EventResult, Outcome, Trip, TruckCompletion
from .inventory import InventoryPlanner, RangeProvider, planning_period
from .mileage import (
    UNSCHEDULED_STATUSES,
    MileageLedger,
    MileageLimits,
    MileageState,
    Payment,
    policy_points,
)
from .network import EMPTY_WORK, Interval, ReturnLimit, with_work
from .operating import (
    MidnightPlan,
    TashuDay,
    available_offers,
    operating_basis,
    rental_allowed,
)
from .rewards import (
    EXCESS_PERCENT,
    RewardState,
    StepReward,
    WalkOpening,
    score_interval,
)
from .seoul_campaign import SEOUL_LIMITS, CampaignState, SeoulCampaign, SeoulLedger
from .seoul_mileage import SeoulMileage
from .settlement import DEFAULT_SETTLEMENT_MINUTES, ClosingState, DaySettlement

STEP = timedelta(minutes=10)


class VehicleOperations(Protocol):
    """차량 상태와 경로 탐색은 엔진 밖에 두고 확정 사건만 시각순으로 처리한다."""

    dispatch_history: DispatchHistory | None
    step_distance_m: Mapping[str, int]
    step_handling_seconds: Mapping[str, int]
    new_assignments: tuple[TruckTask, ...]
    dispatch_checks: tuple["DispatchCheck", ...]

    def input_signature(self) -> dict: ...

    def opening_shift(self, at: datetime) -> bool: ...

    def dispatch_open(self, at: datetime) -> bool: ...

    def dispatch_due(self, at: datetime) -> bool: ...

    def rostered_trucks(self, at: datetime) -> dict[str, int]: ...

    def working_centers(self, at: datetime) -> tuple[CenterState, ...]: ...

    def pending_work(self, at: datetime) -> dict[str, PendingWork]: ...

    def pending_visits(self) -> tuple[tuple[str, TruckTask], ...]: ...

    def dispatch_at(
        self, decision: PolicyDecision, actual: NetworkSnapshot
    ) -> Mapping[str, tuple[TruckTask, ...]]: ...

    def dispatch(
        self, decision: PolicyDecision, *, checked_at: datetime | None = None
    ) -> Mapping[str, tuple[TruckTask, ...]]: ...
    def closing_work(self) -> dict[str, dict]: ...
    def start_settlement(
        self, queue: EventQueue, at: datetime, stop: datetime
    ) -> None: ...

    def start(self, queue: EventQueue, at: datetime, stop: datetime) -> None: ...
    def complete(self, event: TruckCompletion, result: EventResult) -> None: ...
    def finish(self, interval: Interval) -> None: ...


@dataclass(frozen=True, slots=True)
class StepPlan:
    decision: PolicyDecision
    by_center: Mapping[str, tuple[TruckTask, ...]]
    new_assignments: tuple[TruckTask, ...] = ()
    dispatch_checks: tuple["DispatchCheck", ...] = ()
    independent: SeparateDecision | None = None


@dataclass(frozen=True, slots=True)
class StepResult:
    plan: StepPlan
    events: tuple[EventResult, ...]
    snapshot: NetworkSnapshot
    balance: BikeBalance
    reward: StepReward
    choices: tuple[CitizenChoice, ...] = ()
    payments: tuple[Payment, ...] = ()
    completed_tasks: tuple[TruckTask, ...] = ()
    closing_budget: CityBudget | None = None
    midpoint_plan: StepPlan | None = None
    midnight_pending: tuple[CitizenChoice, ...] = ()
    opportunities: tuple[Opportunity, ...] = ()

    @property
    def new_assignments(self) -> tuple[TruckTask, ...]:
        # 기존 방문이 중간 계획에도 남아 있어도 새로 배정된 작업만 한 번씩 센다.
        if self.midpoint_plan is None:
            return self.plan.new_assignments
        return self.plan.new_assignments + self.midpoint_plan.new_assignments

    @property
    def dispatch_checks(self) -> tuple["DispatchCheck", ...]:
        if self.midpoint_plan is None:
            return self.plan.dispatch_checks
        return self.plan.dispatch_checks + self.midpoint_plan.dispatch_checks

    @property
    def approved_points(self) -> int:
        return sum(payment.approved for payment in self.payments)


class SimulationEngine:
    """한 인스턴스는 한 시나리오만 실행한다. 입력 스냅샷과 운행은 재사용할 수 있다."""

    def __init__(
        self,
        initial: NetworkSnapshot,
        trips: Iterable[Trip],
        *,
        predictor: DemandPredictor | None = None,
        safety_stock: int = 2,
        spare_capacity: int = 2,
        shorten_ranges: bool = True,
        seoul_compromise: bool = False,
        seoul_working_loads: bool = False,
        operating_ranges: RangeProvider | None = None,
        policy: MileagePolicy | None = None,
        independent_policy: SplitPolicy | None = None,
        dispatcher: DispatchPolicy | None = None,
        vehicles: VehicleOperations | None = None,
        carry_in: Iterable[Trip] = (),
        external_stations: Iterable[str] = (),
        return_options: Mapping[str, Iterable[ReturnOption]] | None = None,
        offer_options: Mapping[str, Iterable[ReturnOption]] | None = None,
        missing_locations: Iterable[str] = (),
        response: CitizenResponse | None = None,
        mileage_limits: MileageLimits | None = None,
        mileage_opening: MileageState | None = None,
        walk_opening: WalkOpening | None = None,
        rider_ids: Mapping[str, str] | None = None,
        mileage_seed: int = 0,
        seoul_mileage: SeoulMileage | None = None,
        midpoint_dispatch: bool = False,
        return_limit: ReturnLimit = ReturnLimit.RACKS,
        lead_minutes: int = 0,
        opening: Opening | None = None,
        settlement_minutes: int = DEFAULT_SETTLEMENT_MINUTES,
        operating_day: TashuDay | None = None,
        capacity_evidence: dict[str, str] | None = None,
        midnight_snapshot: NetworkSnapshot | None = None,
        midnight_plan: MidnightPlan | None = None,
        midnight_input_id: str | None = None,
    ) -> None:
        check_lead(lead_minutes)
        if initial.lead_minutes:
            raise ValueError("선행 관측을 환경 초기 재고로 사용할 수 없습니다.")
        if opening is not None and not lead_minutes:
            raise ValueError("이전 관측은 2분 선행 모드에서만 사용합니다.")
        self.lead_minutes = lead_minutes
        self._opening = opening or Opening()
        self._window = CutoffWindow(initial, self._opening) if lead_minutes else None
        self._first = initial.at
        self.operating_day = operating_day
        self._capacity_evidence = dict(capacity_evidence or {})
        self.operating_end = None
        self.boundary_audit = None
        self._end_ledger = None
        if (
            type(settlement_minutes) is not int
            or not 10 <= settlement_minutes < 1440
            or settlement_minutes % 10
        ):
            raise ValueError("정산 시한은 하루 미만의 양수 10분 단위로 지정하세요.")
        self._settlement_minutes = settlement_minutes
        self._settlement: DaySettlement | None = None
        self._midnight_ledger: MileageState | None = None
        self._recover = False
        self._observed_full = False
        self._return_limit = ReturnLimit(return_limit)
        if midpoint_dispatch and vehicles is None:
            raise ValueError("5분 점검에는 실제 차량 배차 모듈이 필요합니다.")
        self._midpoint_dispatch = midpoint_dispatch
        if vehicles is not None:
            pending = vehicles.pending_work(initial.at)
            rows = []
            for station in initial.stations:
                work = pending.get(station.station_no, EMPTY_WORK)
                if station.pending_delivery not in (
                    None,
                    work.delivery,
                ) or station.pending_pickup not in (None, work.pickup):
                    raise ValueError(
                        f"대여소 {station.station_no}의 관측 잔량과 미완료 방문이 다릅니다."
                    )
                # 원본의 미기재 잔량은 이후 별도 경로 검증에서도 미기재로 유지한다.
                if station.station_no in pending:
                    rows.append(with_work(station, work))
                else:
                    rows.append(
                        replace(
                            station,
                            in_progress=False,
                            arrival_protected=False,
                            next_eta=None,
                        )
                    )
            initial = replace(initial, stations=tuple(rows))
        if operating_day:
            trips = (trip for trip in trips if rental_allowed(trip.start))
        self._queue = EventQueue(trips)
        # Fleet은 외부 출발 건을 반납 큐로 옮긴다. 그 전에 정렬·중복 제거된 전체 입력을 고정한다.
        self._input_trips = tuple(self._queue.trips)
        carry_in = tuple(carry_in)
        if mileage_opening and mileage_opening.pending:
            # 반납까지 끝나 심사만 보류된 건에는 새 반납 예약이 필요 없다.
            arrivals = {trip.trip_id: trip for trip in carry_in}
            for key, claim in mileage_opening.pending.items():
                if claim.returned is not None:
                    continue
                if claim.status in UNSCHEDULED_STATUSES:
                    if key in arrivals:
                        raise ValueError(
                            "반납 보류·외부 유출 운행에 이월 반납 예약이 있습니다."
                        )
                    continue
                trip = arrivals.get(key)
                if (
                    trip is None
                    or trip.start != claim.rental.at
                    or trip.origin != claim.rental.station_no
                ):
                    raise ValueError(
                        "미결 대여와 일치하는 이월 반납 예약이 필요합니다."
                    )
        campaign = isinstance(policy, SeoulCampaign)
        if (
            campaign
            and (mileage_opening is not None or walk_opening is not None)
            and not isinstance(mileage_opening, CampaignState)
        ):
            raise ValueError("서울 C0 전용 원장만 이어갈 수 있습니다.")
        if mileage_limits is None:
            mileage_limits = SEOUL_LIMITS if campaign else MileageLimits()
        response = response or CitizenResponse(
            region="daejeon" if operating_day else "seoul"
        )
        if operating_day:
            response = response.for_operating_day()
        elif response.tashu_operating:
            raise ValueError("대전 신규 시민 반응에는 01시 운영일이 필요합니다.")
        self._reward_state = RewardState(
            walks=walk_opening.restore(initial) if walk_opening is not None else []
        )
        rentals = walk_opening.rentals if walk_opening else ()
        if mileage_opening and any(
            w.trip.trip_id in mileage_opening.pending
            or w.trip.trip_id in mileage_opening.finished
            for w in rentals
        ):
            raise ValueError("이미 거래된 운행에 이월 대여 예약이 있습니다.")
        self._region = response.region
        if operating_day:
            self.operating_end = operating_day.end(
                initial,
                self._region,
                lead_minutes,
                self.return_limit,
                settlement_minutes,
            )
            if any(
                t.start < initial.at or t.start >= self.operating_end
                for t in self._input_trips
            ):
                raise ValueError("다음 운영일의 신규 요청이 포함됐습니다.")
            if any(
                s.capacity != initial.by_station[s.station_no].capacity
                or s.operating != initial.by_station[s.station_no].operating
                for s in self._opening.stations
            ):
                raise ValueError("대전 첫 관측의 기준판 또는 K가 다릅니다.")
            if seoul_compromise or (safety_stock, spare_capacity) != (2, 2):
                raise ValueError("대전 재고 판본과 안전 재고를 확인하세요.")
            shorten_ranges = False
        self._excess_percent = 200 if operating_day else EXCESS_PERCENT[response.region]
        ledger_type = SeoulLedger if campaign else MileageLedger
        self._ledger = ledger_type(
            initial.at,
            (
                trip.trip_id
                for trip in chain(
                    self._queue.trips, carry_in, (w.trip for w in rentals)
                )
            ),
            limits=mileage_limits,
            rider_ids=rider_ids,
            opening=mileage_opening,
            seed=mileage_seed,
            seoul=seoul_mileage,
            region=response.region,
            **({"campaign": policy} if campaign else {}),
            **({"operating": True} if operating_day else {}),
        )
        if operating_day and mileage_opening and operating_day.mode == "independent":
            self._ledger.assumptions["history"] = mileage_opening.tashu_history
        if (
            mileage_limits.show_available
            or mileage_limits.city_monthly is not None
            or mileage_limits.allocation_pending
        ):
            if response.quote is not None:
                raise ValueError(
                    "사용자 표시액 함수와 한도 반영 표시를 동시에 설정할 수 없습니다."
                )
            response = replace(response, quote=self._ledger.quote)
        self._fleet = Fleet(
            initial,
            self._queue,
            carry_in,
            external_stations,
            return_options or {},
            response,
            offer_options,
            rentals,
        )
        for walk in rentals:
            if walk.retry_context is not None:
                self._reward_state.retries[EventKind.RENTAL, walk.trip.trip_id] = (
                    walk.retry_context
                )
        for trip in carry_in:
            if isinstance(trip, _RedirectedReturn) and trip.retry_context is not None:
                self._reward_state.retries[EventKind.RETURN, trip.trip_id] = (
                    trip.retry_context
                )
        self._offer_network = OfferNetwork(
            self._fleet.offer_options, self.return_limit, frozenset(missing_locations)
        )
        self._balance = self._fleet.measure(initial)
        self._snapshot = initial
        self._predictor = predictor
        self._planner = InventoryPlanner(
            safety_stock,
            spare_capacity,
            operating_ranges,
            shorten_ranges=shorten_ranges,
            seoul_compromise=seoul_compromise,
            tashu_conflict=operating_day.conflict if operating_day else None,
        )
        self.plan_source = None
        if midnight_plan is not None:
            if (
                not operating_day
                or operating_day.preparing
                or not isinstance(midnight_plan, MidnightPlan)
            ):
                raise ValueError("대전 01시 저장 계획의 판본이 다릅니다.")
            if midnight_plan.restore(
                initial, midnight_input_id, operating_day.conflict, self._planner
            ):
                self.plan_source = {
                    "saved": midnight_plan.plan_id,
                    "input": midnight_input_id,
                }
        if midnight_snapshot is not None and not self.plan_source:
            self.plan_source = {"reconstructed": midnight_input_id}
            if (
                not operating_day
                or operating_day.preparing
                or predictor is None
                or midnight_snapshot.at != initial.at - timedelta(hours=1)
                or midnight_snapshot.lead_minutes != 2
                or {
                    (s.station_no, s.center_id, s.capacity)
                    for s in midnight_snapshot.stations
                }
                != {(s.station_no, s.center_id, s.capacity) for s in initial.stations}
            ):
                raise ValueError("자정 전체 계획의 시각·기준판이 다릅니다.")
            self._planner.observe(
                midnight_snapshot,
                predictor.predict(midnight_snapshot, full_plan=True),
                full_plan=True,
                region=self._region,
            )
            self._planner.stats.clear()
        if policy is not None and independent_policy is not None:
            raise ValueError("공동 정책과 독립 정책을 동시에 실행할 수 없습니다.")
        self._policy = policy
        self._independent_policy = independent_policy
        # 자정의 최초 원장은 마감 이후 값일 수 있어 선행 관측에서 보류한다.
        self._cutoff_budget: CityBudget | None = None
        if dispatcher is not None and vehicles is not None:
            raise ValueError("모의 배차와 차량 배차는 동시에 사용할 수 없습니다.")
        self._dispatcher = dispatcher
        # 실행 시간은 관측·행동·체크포인트 입력과 분리한다.
        self.measure: Callable = nullcontext
        if seoul_working_loads and (
            self._region != "seoul" or vehicles is None or self._window is None
        ):
            raise ValueError("서울 근무 차량 집계에 2분 마감과 배차기가 필요합니다.")
        self._seoul_working_loads = seoul_working_loads
        self._vehicles = vehicles
        self._visit_trace: dict[datetime, tuple[tuple[str, TruckTask], ...]] | None = (
            None
        )
        self._observation: PolicyInput | None = None
        self._plan: StepPlan | None = None
        self._failed = False

    @property
    def failed(self) -> bool:
        """부분 처리된 실행은 진단만 가능하며, 같은 입력으로 새 엔진을 만들어야 한다."""
        return self._failed or self._fleet.failed

    def _ensure_usable(self) -> None:
        if self._settlement is not None:
            raise RuntimeError("이미 정산한 독립 실행은 이어갈 수 없습니다.")
        if self._fleet.failed:
            raise ConservationError("수량 불일치로 중단한 실행입니다.")
        if self._failed:
            raise RuntimeError(
                "배차 또는 구간 처리가 중단되었습니다. 새 엔진으로 다시 실행하세요."
            )

    @contextmanager
    def _mutating(self) -> Iterator[None]:
        # 큐·차량·정산은 스냅샷보다 먼저 바뀌므로 예외 후 같은 구간을 다시 실행할 수 없다.
        try:
            yield
        except BaseException:
            self._failed = True
            raise

    def track_dispatch(self) -> DispatchHistory:
        """학습할 때만 경로 결정을 기록한다. 차량이 없는 환경의 기록은 비어 있다."""
        history = DispatchHistory()
        if self._vehicles is not None:
            self._vehicles.dispatch_history = history
        return history

    def track_pending_visits(self) -> dict[datetime, tuple[tuple[str, TruckTask], ...]]:
        """평가 도구에만 마감 당시의 방문 ID·잔량을 제공한다. 정책 입력에는 포함하지 않는다."""
        if self._visit_trace is None:
            self._visit_trace = {}
        return self._visit_trace

    def _trace_pending(self, at: datetime) -> None:
        if self._visit_trace is not None and self._vehicles is not None:
            self._visit_trace[at] = self._vehicles.pending_visits()

    @property
    def input_trips(self) -> tuple[Trip, ...]:
        """최초 이용 요청의 불변 사본이다. 재시도와 우회를 분모에 중복해서 넣지 않는다."""
        return self._input_trips

    @property
    def settlement(self) -> DaySettlement | None:
        """실행한 정산만 조회한다. 연속 실행의 중간 날짜를 종료하지 않는다."""
        return self._settlement

    @property
    def citizen_audit(self):
        return {
            kind.name.lower(): dict(counts)
            for kind, counts in self._fleet.citizen_audit.items()
        }

    @property
    def retry_profile(self) -> str | None:
        return self._fleet.response.retry_profile

    @property
    def excess_percent(self) -> int:
        return self._excess_percent

    @property
    def return_limit(self) -> ReturnLimit:
        return self._return_limit

    @property
    def snapshot(self) -> NetworkSnapshot:
        return self._snapshot

    @property
    def observation_cutoff(self) -> datetime:
        return self.snapshot.at - timedelta(minutes=self.lead_minutes)

    def training_signature(self):
        row = self.input_signature()
        if self.operating_day:
            from .citizens import EMPTY_RETRY_BANDS, EMPTY_RETRY_RADIUS_M

            settings = self.mileage_assumptions
            row["training_ledger"] = {
                k: settings[k]
                for k in (
                    "riders",
                    "pool_size",
                    "seed",
                    "tashu_history",
                    "eligibility",
                    "opening_city_source",
                )
            }
            row["training_response"] = {
                "radius_m": EMPTY_RETRY_RADIUS_M,
                "bands": list(EMPTY_RETRY_BANDS),
                "draw": "blake2b-day-attempt-v1",
            }
        return row

    def replay_proof(self):
        """재생한 운영일의 숨은 상태를 검증한다. 원장 원문과 이용자 키는 내보내지 않는다."""
        from hashlib import sha256

        def digest(*values):
            h = sha256()
            for value in values:
                h.update(repr(value).encode() + b"\n")
            return h.hexdigest()

        if not self.operating_day or self._vehicles is None:
            raise ValueError("대전 운영일 배차 상태가 필요합니다.")
        fleet = self._vehicles
        return {
            "ledger": self._ledger.input_digest(),
            "citizens": digest(
                self.walk_opening,
                sorted(self.in_transit.items()),
                sorted(self.held.items()),
                sorted(self.pending_choices.items()),
                sorted(
                    self._reward_state.retries.items(), key=lambda pair: repr(pair[0])
                ),
            ),
            "inventory": digest(
                self.snapshot.stations,
                self.snapshot.centers,
                sorted(self.observe().range_plans.items()),
                self.balance,
            ),
            "fleet": digest(
                fleet.input_signature(),
                sorted((k, t.work_until) for k, t in fleet.trucks.items()),
                fleet.events,
                sorted(fleet.metrics.items()),
                fleet.pending_visits(),
            ),
        }

    def input_signature(self, *, include_opening_evidence: bool = False) -> dict:
        """학습 재개 전 초기 상태와 실제 운행·배차 입력을 대조한다. 원본 행은 남기지 않는다."""
        from hashlib import sha256

        def digest(rows):
            h = sha256()
            for row in rows:
                h.update(repr(row).encode("utf-8") + b"\n")
            return h.hexdigest()

        snapshot = self.snapshot
        observation = self.observe()
        fleet = self._vehicles
        return {
            "lead_minutes": self.lead_minutes,
            "settlement_minutes": self._settlement_minutes,
            **(
                {
                    "fleet_basis_sha256": digest(
                        (
                            sorted(fleet.depots.items()),
                            sorted(fleet.locations.items()),
                            sorted(
                                (key, t.center_id) for key, t in fleet.trucks.items()
                            ),
                        )
                    )
                    if fleet is not None
                    else None,
                    "operating_basis_sha256": operating_basis(snapshot.stations),
                    **(
                        {"capacity_evidence": dict(self._capacity_evidence)}
                        if self._capacity_evidence
                        else {}
                    ),
                    "operating_day": {
                        "start": self._first.isoformat(),
                        "end": self.operating_end.isoformat(),
                        "block": self.operating_day.block,
                        "mode": self.operating_day.mode,
                        "dj": self.operating_day.dj,
                        "conflict": self.operating_day.conflict,
                        "terminal": self.operating_day.terminal,
                        "history": self.mileage_assumptions["history"],
                        "midnight_plan": self.plan_source,
                    },
                }
                if self.operating_day
                else {}
            ),
            "excess_percent": self.excess_percent,
            # 기존 E/F 체크포인트의 입력 식별값은 유지한다.
            **(
                {"opening_evidence": self._opening.evidence()}
                if include_opening_evidence or self._opening.replay_cutoff is not None
                else {}
            ),
            "opening_sha256": digest(
                (
                    self._opening.observed_at,
                    self._opening.received_at,
                    self._opening.assumed_receipt,
                    sorted(self._opening.covered),
                    *(
                        (sorted(self._opening.observed_slots),)
                        if self._opening.observed_slots is not None
                        else ()
                    ),
                    *self._opening.stations,
                    *self._opening.centers,
                    *self._opening.trades,
                )
            )
            if self._window
            else None,
            "center_mapping_sha256": digest(
                sorted((s.station_no, s.center_id) for s in snapshot.stations)
            ),
            "network_sha256": digest((*snapshot.stations, *snapshot.centers)),
            "trips_sha256": digest(self._input_trips),
            "carry_in_sha256": digest(self.in_transit.values()),
            "walks_sha256": digest(
                (*sorted(self._reward_state.walks), *self.walk_opening.rentals)
            ),
            "external_sha256": digest(sorted(self._fleet.external)),
            "returns_sha256": digest(sorted(self._fleet.options.items())),
            "offers_sha256": digest(sorted(self._fleet.offer_options.items())),
            "predictor": type(self._predictor).__qualname__,
            "forecast_inference": getattr(self._predictor, "inference_mode", None),
            "forecast_model": getattr(self._predictor, "metadata", {}).get("model"),
            # B 실행 후 새 달이 열려도 C·학습·재개는 같은 게시 근거를 사용한다.
            # 실제 전망 값은 각 마감이 지난 뒤에만 예측기가 읽는다.
            "profiles_sha256": self._predictor.training_profiles_sha256()
            if self.operating_day
            and hasattr(self._predictor, "training_profiles_sha256")
            else getattr(self._predictor, "profiles_sha256", None),
            **(
                {
                    "mileage_average_sha256": self._predictor.mileage_average.profiles_sha256
                }
                if getattr(self._predictor, "mileage_average", None) is not None
                else {}
            ),
            "initial_forecast_sha256": digest(sorted(observation.forecasts.items())),
            "initial_ranges_sha256": digest(sorted(observation.ranges.items())),
            "inventory": [self._planner.safety_stock, self._planner.spare_capacity],
            "shorten_ranges": self._planner.shorten_ranges,
            **(
                {"seoul_operations": "working-loads-v1"}
                if self._seoul_working_loads
                else {}
            ),
            **({"seoul_inventory": "I02-v1"} if self._planner.seoul_compromise else {}),
            "return_limit": self.return_limit.value,
            "citizen_intercept": self._fleet.response.intercept,
            "citizen_response": self._fleet.response.settings(),
            "citizen_seed": self._fleet.response.seed,
            "ledger_sha256": self._ledger.input_digest(),
            **(
                {"seoul_campaign": self._policy.signature()}
                if isinstance(self._policy, SeoulCampaign)
                else {}
            ),
            "limits": self.mileage_assumptions["limits"],
            "routes": fleet.input_signature()
            if fleet is not None
            else type(self._dispatcher).__qualname__,
        }

    @property
    def balance(self) -> BikeBalance:
        return self._balance

    @property
    def budget(self) -> CityBudget | None:
        """예측을 실행하거나 개인 원장을 복사하지 않고 현재 도시 잔액을 확인한다."""
        return self._ledger.budget

    @property
    def daily_budget(self) -> CityBudget | None:
        return getattr(self._ledger, "daily_budget", None)

    @property
    def policy_budget(self) -> CityBudget | None:
        """적용 시점의 실제 승인 가능액과 분리한 정책 마감 직전 잔액."""
        return self._cutoff_budget if self._window else self.budget

    def _capture_cutoff(self, interval: Interval, stop: datetime) -> None:
        assert self._window is not None
        self._window.capture(interval, stop)
        if self._seoul_working_loads or (
            self.operating_day and self._vehicles is not None
        ):
            # 실제 잔고·실행 가능성 검사는 계속 전체 보유 차량으로 한다.
            assert self._vehicles is not None
            self._window.snapshot = replace(
                self._window.snapshot,
                centers=self._vehicles.working_centers(stop - LEAD),
            )
        self._trace_pending(stop - LEAD)
        self._cutoff_budget = (
            self.budget
            if stop.month == (stop - LEAD).month
            and not self._ledger.limits.allocation_pending
            else None
        )

    @property
    def walk_opening(self) -> WalkOpening:
        """다음 구간에 반영할 보행을 현재 엔진의 가변 목록과 분리한다."""
        rentals = tuple(
            RentalWalk(
                trip,
                self._fleet.pending[trip.trip_id],
                self._reward_state.retries.get((EventKind.RENTAL, trip.trip_id)),
            )
            for trip in self._queue.pending_rentals()
        )
        return WalkOpening(self.snapshot.at, tuple(self._reward_state.walks), rentals)

    @property
    def mileage_state(self) -> MileageState:
        """현재 경계 직전의 승인 이력을 다음 실행에 전달할 때만 복사한다."""
        return self._ledger.snapshot()

    @property
    def mileage_counts(self) -> dict[str, int]:
        return self._ledger.counts

    @property
    def mileage_assumptions(self) -> dict:
        return self._ledger.assumptions.copy()

    @property
    def in_transit(self) -> Mapping[str, Trip]:
        return MappingProxyType(self._fleet.riding)

    @property
    def held(self) -> Mapping[str, Trip]:
        return MappingProxyType(self._fleet.held)

    @property
    def pending_choices(self) -> Mapping[str, CitizenChoice]:
        """아직 대안 지점에 도착하지 않은 이동. 정책 관측과 분리한다."""
        return MappingProxyType(self._fleet.pending)

    @property
    def range_statistics(self) -> dict[str, int]:
        return dict(self._planner.stats)

    @property
    def full_plan(self) -> bool:
        at = self.snapshot.at
        if self._observation is not None:
            return self._observed_full
        if self.operating_day:
            return at == planning_period(at)
        if at == planning_period(at):
            return True
        if (
            self._vehicles
            and self._vehicles.opening_shift(at)
            and not self._planner.has_plan(at)
        ):
            # 첫 근무에는 유효한 직전 계획을 재사용한다. 전부 없으면 이번 회차만 복구한다.
            return True
        # 첫 계획의 예측·재고가 전부 빠지면 02시까지 기다리지 않고 한 번 복구한다.
        return bool(self._window and at == self._first + STEP and self._recover)

    def observe(self) -> PolicyInput:
        """현재 구간의 사건을 처리하기 전에 전역 상태를 한 번만 예측한다."""
        self._ensure_usable()
        if self.operating_end and self.snapshot.at >= self.operating_end:
            raise ValueError("운영일 종료 후 새 판단을 할 수 없습니다.")
        if self._observation is None:
            at = self.snapshot.at
            window = self._window
            visible = window.snapshot if window else self.snapshot
            full_plan = self.full_plan
            self._observed_full = full_plan
            internal_120m = getattr(self._predictor, "internal_120m", False)
            forecasts = (
                self._predictor.predict(
                    visible,
                    full_plan=full_plan
                    or internal_120m
                    or self._planner.needs_refresh(at),
                )
                if self._predictor is not None
                else {}
            )
            roster = self._vehicles.rostered_trucks(at) if self._vehicles else None
            self._observation = self._planner.observe(
                visible,
                forecasts,
                rostered_trucks={
                    c.center_id: roster.get(c.center_id, 0) for c in visible.centers
                }
                if roster is not None
                else None,
                full_plan=full_plan,
                region=self._region,
                offer_network=self._offer_network,
                dispatch_due=self._vehicles.dispatch_due(at)
                if self._vehicles
                else True,
                dispatch_open=self._vehicles.dispatch_open(at)
                if self._vehicles
                else None,
                internal_120m=internal_120m,
                complete_routes=self._vehicles is not None
                and (not window or at != self._first),
            )
            if self.operating_day:
                self._observation = replace(self._observation, tashu_operating=True)
            average = getattr(self._predictor, "mileage_average", None)
            if average is not None:
                self._observation = replace(
                    self._observation,
                    mileage_averages=average.predict(visible, full_plan=False),
                )
            if window and at == self._first:
                self._recover = full_plan and not self._observation.projections
        return self._observation

    def _campaign_offers(self):
        if not isinstance(self._policy, SeoulCampaign):
            raise TypeError("서울 C0 학습에는 지정 명단과 C0 원장이 필요합니다.")
        return {
            key: action.mileage
            for key, action in self._policy.decide(self.observe()).items()
        }

    def step_campaign_truck(self, actions):
        # T의 개입률만 허용한다. 지급액은 명단으로 다시 결정한다.
        decision = SeparateDecision(
            self._campaign_offers(),
            {
                key: row.intervention
                for key, row in actions.items()
                if row.intervention is not None
            },
        )
        plan = self._plan_actions(decision.actions())
        with self._mutating():
            return self._execute_step(plan)

    def plan(self, actions: Mapping[str, StationAction] | None = None) -> StepPlan:
        """직접 전달한 행동이 있으면 내장 정책 대신 사용한다. 계획만으로 재고는 바뀌지 않는다."""
        if isinstance(self._policy, SeoulCampaign) and actions is not None:
            raise ValueError(
                "서울 C0의 지정 마일리지를 외부 행동으로 바꿀 수 없습니다."
            )
        return self._plan_actions(actions)

    def _plan_actions(self, actions):
        self._ensure_usable()
        if self._plan is not None:
            if actions is not None and actions != self._plan.decision.actions:
                raise ValueError("이미 확정한 구간의 행동을 바꿀 수 없습니다.")
            return self._plan

        observation = self.observe()
        independent = None
        if self._independent_policy is not None:
            if actions is not None:
                raise ValueError("독립 정책에 외부 행동을 중복 지정할 수 없습니다.")
            independent = self._independent_policy.evaluate(observation)
            actions = independent.actions()
        if actions is None:
            actions = (
                self._policy.decide(observation) if self._policy is not None else {}
            )
        decision = PolicyDecision(observation, actions)
        if self.operating_day and not rental_allowed(observation.snapshot.at):
            decision = replace(
                decision,
                actions=available_offers(observation.snapshot.at, decision.actions),
            )
        if self._midpoint_dispatch and any(
            a.intervention is not None for a in actions.values()
        ):
            raise ValueError("중간 점검은 규칙 배차에만 적용합니다.")
        # 행동 검증 오류는 수정 후 재시도할 수 있다. 차량 상태 변경은 여기서 시작한다.
        with self._mutating(), self.measure("dispatch"):
            return self._dispatch(decision, independent)

    def _dispatch(
        self, decision: PolicyDecision, independent: SeparateDecision | None
    ) -> StepPlan:
        plans = {}
        if not self._window:
            self._trace_pending(self.snapshot.at)
        if self._vehicles is not None:
            if self._window:
                plans.update(self._vehicles.dispatch_at(decision, self.snapshot))
            else:
                plans.update(self._vehicles.dispatch(decision))
        elif self._dispatcher is not None:
            for center_id in sorted(c.center_id for c in self.snapshot.centers):
                tasks = tuple(self._dispatcher.plan(center_id, decision))
                for task in tasks:
                    station = self.snapshot.by_station.get(task.station_no)
                    if station is None or station.center_id != center_id:
                        raise ValueError(
                            f"센터 {center_id} 관할 밖의 배차입니다: {task.station_no}"
                        )
                plans[center_id] = tasks
        assigned = (
            self._vehicles.new_assignments
            if self._vehicles is not None
            else tuple(task for tasks in plans.values() for task in tasks)
        )
        self._plan = StepPlan(
            decision,
            MappingProxyType(plans),
            assigned,
            self._vehicles.dispatch_checks if self._vehicles else (),
            independent,
        )
        return self._plan

    def schedule_completion(self, event: TruckCompletion) -> None:
        """현재 또는 이후 구간의 확정 상하차를 등록한다. 동일한 재전송은 무시한다."""
        self._ensure_usable()
        if self._vehicles is not None:
            raise ValueError("차량 배차 중에는 수동 완료 사건을 등록할 수 없습니다.")
        station = self.snapshot.by_station.get(event.task.station_no)
        if station is None or station.center_id is None:
            raise ValueError(f"담당 센터를 확인할 수 없습니다: {event.task.station_no}")
        self._queue.schedule(event, self.snapshot.at)

    def step(self, actions: Mapping[str, StationAction] | None = None) -> StepResult:
        """[현재 시각, 현재 시각 + 10분) 안의 사건만 처리해 다음 상태를 반환한다."""
        plan = self.plan(actions)
        with self._mutating():
            return self._execute_step(plan)

    def _execute_step(self, plan: StepPlan) -> StepResult:
        stop = self.snapshot.at + STEP
        interval = Interval(self.snapshot, self.return_limit)
        distance = Counter()
        handling = Counter()
        plans = [plan]
        events = self._interval_events(plans, interval, stop, distance, handling)
        with self.measure("citizen_and_vehicle_events"):
            results, choices, opportunities, payments, completed, ongoing = (
                self._apply_events(interval, events, plan.decision.actions)
            )
            payments.extend(self._ledger.release_before(stop))

        # 아직 시도하지 못한 우회는 미결로 남긴다. 실제 도착 때에만 결과를 판정한다.
        midnight_pending = ()
        if (
            stop == self.operating_end
            if self.operating_day
            else stop.date() != self.snapshot.at.date()
        ):
            midnight_pending = tuple(
                move
                for move in self._fleet.pending.values()
                if not move.retry
                and (
                    move.at >= self._first
                    if self.operating_day
                    else move.at.date() == self.snapshot.at.date()
                )
            )
        reward = score_interval(
            plan.decision.observation,
            stop,
            results,
            payments,
            (*ongoing, *choices),
            distance,
            actual=self.snapshot,
            state=self._reward_state,
            handling_seconds=handling,
            excess_percent=self.excess_percent,
        )
        if self._window:
            self._window.close(interval)
        updated = interval.finish(stop)
        self._balance = self._fleet.measure(updated)
        # 23:50 구간의 승인 결과는 다음 날 일 한도 초기화 전에 고정한다.
        closing_budget = self.budget
        self._midnight_ledger = (
            self.mileage_state
            if not self.operating_day and stop.date() != self.snapshot.at.date()
            else None
        )
        self._ledger.advance(stop)
        if stop == self.operating_end:
            self._end_ledger = self.mileage_state
        self._snapshot = updated
        self._observation = None
        self._plan = None
        return StepResult(
            plan,
            tuple(results),
            self.snapshot,
            self.balance,
            reward,
            tuple(choices),
            tuple(payments),
            tuple(completed),
            closing_budget,
            midpoint_plan=plans[1] if len(plans) > 1 else None,
            midnight_pending=midnight_pending,
            opportunities=tuple(opportunities),
        )

    def _apply_events(self, interval, events, actions, *, closing=False):
        results, choices, opportunities, payments, completed = [], [], [], [], []
        ongoing = tuple(self._fleet.pending.values())
        if closing:
            # 대여 전 이동은 자전거를 인수하지 않았으므로 미결로만 남긴다.
            ongoing = tuple(m for m in ongoing if m.trip_id in self.in_transit)
        for kind, event in events:
            result = self._fleet.apply(
                interval, kind, event, actions, choices, opportunities, closing=closing
            )
            if result is None:
                continue
            results.append(result)
            if isinstance(event, Trip):
                # 0P도 원장에 기록한다. 정산은 이전 대여 조건을 유지하고 새 반납 제안은 하지 않는다.
                payments.extend(
                    self._ledger.settle(
                        result,
                        policy_points(actions.get(result.station_no), kind),
                        start=event.start,
                        origin=event.origin,
                    )
                )
                # Fleet이 재탐색 여부까지 결정한 후에만 미결 대여의 상태를 바꾼다.
                if kind is EventKind.RETURN and event.trip_id in self._fleet.held:
                    self._ledger.mark_unscheduled(event.trip_id, "held")
                elif (
                    kind is EventKind.RENTAL
                    and result.outcome is Outcome.APPLIED
                    and event.destination in self._fleet.external
                ):
                    self._ledger.mark_unscheduled(event.trip_id, "outgoing")
            else:
                if result.outcome is Outcome.APPLIED:
                    completed.append(event.task)
                if self._vehicles is not None:
                    self._vehicles.complete(event, result)
        return results, choices, opportunities, payments, completed, ongoing

    def _closing_state(self, ledger: MileageState) -> ClosingState:
        return ClosingState(
            self.snapshot,
            self.balance,
            ledger,
            tuple(self.in_transit.values()),
            tuple(self.held.values()),
            tuple(self.pending_choices.values()),
            self._vehicles.closing_work() if self._vehicles is not None else {},
            self._queue.pending_trucks(),
            self.walk_opening,
        )

    def settle_day(self) -> DaySettlement:
        """블록 마지막 운영일 종료 직후 한 번만 지급·차량 사건을 처리한다."""
        if self._settlement is not None:
            return self._settlement
        self._ensure_usable()
        if self.operating_day:
            if (
                not self.operating_day.terminal
                or self.operating_day.preparing
                or self._end_ledger is None
                or self.snapshot.at != self.operating_end
            ):
                raise ValueError("마지막 운영일 01시 직후에만 정산할 수 있습니다.")
            closing_ledger = self._end_ledger
        else:
            if self._midnight_ledger is None or self._observation is not None:
                raise ValueError(
                    "마지막 자정 도달 직후에만 종료 정산을 할 수 있습니다."
                )
            closing_ledger = self._midnight_ledger
        with self._mutating(), self.measure("settlement"):
            boundary = self._closing_state(closing_ledger)
            start = self.snapshot.at
            stop = start + timedelta(minutes=self._settlement_minutes)
            interval = Interval(self.snapshot, self.return_limit)
            self._queue.close_requests(set(self.in_transit))
            vehicles = self._vehicles
            if vehicles is not None:
                vehicles.start_settlement(self._queue, start, stop)
            results, choices, _, payments, completed, ongoing = self._apply_events(
                interval, self._queue.before(stop), {}, closing=True
            )
            payments.extend(self._ledger.release_before(stop))
            if vehicles is not None:
                vehicles.finish(interval)

            reward = score_interval(
                None,
                stop,
                results,
                payments,
                (*ongoing, *choices),
                vehicles.step_distance_m if vehicles is not None else {},
                handling_seconds=vehicles.step_handling_seconds
                if vehicles is not None
                else {},
                actual=self.snapshot,
                state=self._reward_state,
            )
            self._snapshot = interval.finish(stop, closing=True)
            self._balance = self._fleet.measure(self.snapshot)
            self._ledger.advance(stop)
            self._settlement = DaySettlement(
                boundary,
                self._closing_state(self.mileage_state),
                reward,
                tuple(results),
                tuple(payments),
                tuple(completed),
            )
            if self.operating_day or (
                self._region == "seoul" and self._seoul_working_loads
            ):
                from .settlement import check_seoul_settlement

                check_seoul_settlement(
                    self._settlement, campaign=isinstance(self._policy, SeoulCampaign)
                )
            return self._settlement

    def _interval_events(self, plans, interval, stop, distance, handling):
        """G는 같은 지급 행동을 유지한다. 중간 점검에는 5분 경계 직전까지의 사건만 보인다."""
        vehicles = self._vehicles
        cutoff = stop - LEAD
        if vehicles is None:
            if self._window:
                yield from self._queue.before(cutoff)
                self._capture_cutoff(interval, stop)
            yield from self._queue.before(stop)
            return
        start = self.snapshot.at
        ends = []
        if self._midpoint_dispatch and vehicles.dispatch_open(start + STEP / 2):
            ends.append(start + STEP / 2)
        if self._window:
            ends.append(cutoff)
        ends.append(stop)
        for end in ends:
            vehicles.start(self._queue, start, end)
            yield from self._queue.before(end)
            vehicles.finish(interval)
            distance.update(vehicles.step_distance_m)
            handling.update(vehicles.step_handling_seconds)
            if end == cutoff:
                self._capture_cutoff(interval, stop)
            elif end != stop:
                observation = PolicyInput(
                    interval.dispatch_state(),
                    {},
                    plans[0].decision.observation.ranges,
                    complete_routes=True,
                )
                decision = PolicyDecision(observation, {})
                by_center = vehicles.dispatch(decision, checked_at=end)
                plans.append(
                    StepPlan(
                        decision,
                        MappingProxyType(dict(by_center)),
                        vehicles.new_assignments,
                        vehicles.dispatch_checks,
                    )
                )
            start = end
