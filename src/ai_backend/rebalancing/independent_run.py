"""E0-A 학습과 검증에서 같은 자료·차량 조건과 용도별 예산으로 하루를 구성한다."""

import json
from dataclasses import replace
from datetime import date, datetime, time, timedelta
from pathlib import Path

from .engine.budget import KST, load_plan
from .engine.inventory import independent_inventory
from .engine.mileage import TRAINING_BUDGET_MODE, TrainingLimits, planned_limits
from .engine.seoul_campaign import SEOUL_LIMITS, SeoulCampaign
from .engine.seoul_mileage import SeoulMileage
from .evaluation.day_conditions import _holidays
from .evaluation.fleet import routed_engine
from .evaluation.independent_preflight import (
    load_independent_preflight,
    run_independent_preflight,
)
from .evaluation.p68 import Criteria
from .fieldops.routing_settings import (
    DEFAULT_DISPATCH,
    TASHU_DISPATCH,
    DispatchSettings,
)
from .fieldops.supply import FleetPlan, seoul_fleet_path
from .joint_policy import IndependentPolicy
from .mileage_rules import RULES, SeoulRule
from .policies import ForecastMileage, NoMileage
from .regions import SEOUL
from .resource_scenario import ResourceScenario


def preregistration(area, run_id):
    area.run_path(run_id)
    return area.directory("preflight") / f"{run_id}.baseline.json"


def diagnostic_days(days):
    days = sorted(set(days))
    if len(days) <= 14:
        return days
    chosen = {days[round(i * (len(days) - 1) / 13)] for i in range(14)}
    for weekday in (True, False):
        if not any((d.weekday() < 5) == weekday for d in chosen):
            extra = next((d for d in days if (d.weekday() < 5) == weekday), None)
            if extra:
                chosen.remove(sorted(chosen)[1])
                chosen.add(extra)
    return sorted(chosen)


class IndependentDays:
    """입력은 훈련/평가 시작 시 한 번만 읽는다. 거래·차량·원장은 매번 새로 만든다."""

    def __init__(
        self,
        drive,
        area,
        days,
        purpose,
        store,
        experiment,
        *,
        supply=None,
        delay=0,
        resources: ResourceScenario | None = None,
        training=False,
        training_policy=None,
        dispatch: DispatchSettings | None = None,
        campaign: SeoulCampaign | None = None,
        daily_budget: bool = False,
        date_split=None,
        conflict="I00",
    ):
        self.date_split = date_split
        if conflict not in ("I00", "I02") or (
            conflict != "I00" and not (date_split and date_split.calendar)
        ):
            raise ValueError("대전 운영일의 충돌 판본을 확인하세요.")
        self.conflict = conflict
        if date_split is not None and date_split.region != area.id:
            raise ValueError("운영 지역과 날짜표가 다릅니다.")
        self.root = Path(drive) / "config" / "rebalancing"
        self.area = area
        self.experiment = experiment
        operating = bool(date_split and date_split.calendar)
        if supply is None:
            supply = 100 if operating else 80
        self.dispatch = dispatch or (TASHU_DISPATCH if operating else DEFAULT_DISPATCH)
        if resources and resources.tashu_roster and not operating:
            raise ValueError("TRK 편성에는 대전 운영일 날짜표가 필요합니다.")
        if (
            resources
            and resources.tashu_roster == "TRK-03"
            and (training or training_policy is not None)
        ):
            raise ValueError("TRK-03은 공급 확대 진단용입니다.")
        if operating and (
            supply != 100
            or delay
            or (
                self.dispatch.routing_preset != "T08"
                and not (
                    purpose == "development"
                    and not training
                    and training_policy is None
                    and self.dispatch.routing_preset == "R02"
                    and self.dispatch.cadence == "R1"
                )
            )
        ):
            raise ValueError("대전 운영일은 T08 고정 분할과 TRK 편성을 사용하세요.")
        self.store = store
        self.purpose = purpose
        self.supply = supply
        self.delay = delay
        self.resources = resources
        if resources is not None and (
            resources.region != area.id or delay or (area.id == SEOUL and supply != 80)
        ):
            raise ValueError(
                "운영 자원 진단은 같은 지역의 기본 배차 조건에서 실행하세요."
            )
        self.fleets = {}
        self.opening_plans = {}
        # 독립일 종료 정산은 다음 날 자정부터 24시간 미만이다. 월말에는
        # 제한 예산 평가에서만 다음 달 표를 미리 읽고 검증 조건에 기록한다.
        days = tuple(days)
        if campaign is not None and (
            self.area.id != SEOUL or training or days != (campaign.day,)
        ):
            raise ValueError("C0는 서울 지정일 하루 평가 전용입니다.")
        self.campaign = campaign
        if training_policy is not None and (
            training_policy not in ("T", "E0-A")
            or training != (training_policy == "E0-A")
        ):
            raise ValueError("독립 정책과 학습 원장이 다릅니다.")
        if type(daily_budget) is not bool or (
            daily_budget and (training or training_policy is not None)
        ):
            raise ValueError("지자체 일일 한도는 비교 평가 전용입니다.")
        self.daily_budget = daily_budget
        months = {
            at.strftime("%Y-%m")
            for day in days
            for at in (day, day + timedelta(days=1))
        }
        self.training = training
        self.plans = (
            ()
            if training or campaign is not None
            else tuple(
                load_plan(self.root / "budgets", month) for month in sorted(months)
            )
        )
        self.holidays = set()
        for year in sorted({d.year for d in days}):
            holidays, complete = _holidays(drive, year)
            if not complete:
                raise ValueError(f"{year}년 전체 공휴일 자료가 필요합니다.")
            self.holidays.update(holidays)
        if campaign is not None and campaign.holiday != (campaign.day in self.holidays):
            raise ValueError("서울 C0 명단의 공휴일 여부가 다릅니다.")

    def add(
        self,
        day,
        raw,
        forecast,
        *,
        midnight_snapshot=None,
        midnight_plan=None,
        midnight_input_id=None,
    ):
        if any(
            x is not None for x in (midnight_snapshot, midnight_plan, midnight_input_id)
        ):
            if not self.date_split or not self.date_split.calendar:
                raise ValueError("대전 01시 전용 계획입니다.")
            self.opening_plans[day] = {
                "midnight_snapshot": midnight_snapshot,
                "midnight_plan": midnight_plan,
                "midnight_input_id": midnight_input_id,
            }
        if raw.region != self.area.id:
            raise ValueError("입력 지역이 선택한 지역과 다릅니다.")
        if (
            self.date_split
            and self.date_split.calendar
            and (raw.initial.at != datetime.combine(day, time(1), KST))
        ):
            raise ValueError(
                "신규 대전은 01시 운영일 입력이 필요합니다. 자정 구판을 사용할 수 없습니다."
            )
        if self.area.id == SEOUL:
            from .evaluation.seoul_horizon import check_inputs

            check_inputs(day, raw)
            path = seoul_fleet_path(self.root, day, self.purpose)
            params = {"supply_percent": self.supply, "delay_percent": self.delay}
            if self.resources is not None:
                params["staffing_percent"] = self.resources.staffing_percent
            if self.purpose == "development" and not path.exists():
                fleet = FleetPlan.synthetic(raw, **params)
            else:
                fleet = FleetPlan.from_manifest(raw, path, **params)
        else:
            if self.date_split and self.date_split.calendar:
                fleet = FleetPlan.tashu(
                    raw,
                    self.resources.tashu_roster
                    if self.resources and self.resources.tashu_roster
                    else "TRK-02",
                )
            else:
                fleet = FleetPlan.daejeon(raw)
        self.store.add(day, fleet.prepare(raw), forecast)
        self.fleets[day] = fleet

    def engine(self, day, seed, policy=None):
        return self.build(day, seed, policy)[0]

    def build(
        self,
        day,
        seed,
        policy,
        *,
        model=None,
        carry=None,
        continuation=None,
        comparison_campaign=None,
        operating=None,
    ):
        if comparison_campaign is not None and (
            self.area.id != SEOUL
            or self.training
            or self.campaign is not None
            or not isinstance(comparison_campaign, SeoulCampaign)
            or comparison_campaign.day != day
            or comparison_campaign.holiday != (day in self.holidays)
            or policy != "C0"
            or model is not None
        ):
            raise ValueError("서울 C0 비교 명단과 검증 조건 불일치")
        if (policy == "C0") != (
            self.campaign is not None or comparison_campaign is not None
        ):
            raise ValueError("C0 독립일 평가에만 서울 지정 명단을 사용하세요.")
        if self.campaign is not None and (
            self.campaign.day != day
            or carry is not None
            or continuation is not None
            or model is not None
        ):
            raise ValueError("C0는 해당 날짜의 서울 명단과 독립일 평가가 필요합니다.")
        data, forecast = self.store.get(day)
        options = independent_inventory(self.area.id)
        if self.date_split and self.date_split.calendar:
            from .engine.operating import TashuDay
            from .evaluation.seoul_continuity import TashuContinuation

            if self.dispatch.routing_preset == "R02" and policy != "C":
                raise ValueError("대전 운영일 R02는 규칙 C 전환 대조 전용입니다.")
            if operating is None:
                operating = TashuDay(str(day), policy or "rule", conflict=self.conflict)
            if (
                operating.preparing
                or operating.policy != (policy or "rule")
                or carry is not None
                or (
                    continuation is not None
                    and not isinstance(continuation, TashuContinuation)
                )
            ):
                raise ValueError("대전 정책과 운영일·이월 설정을 확인하세요.")
            if continuation is None:
                options.update(self.opening_plans.get(day, {}))
                initial, _ = operating.adjust(data.initial, first=True)
                data = replace(data, initial=initial)
            options.update(shorten_ranges=False, operating_day=operating)
        elif operating is not None:
            raise ValueError("대전 운영일 날짜표가 필요합니다.")
        if self.area.id == SEOUL:
            options["seoul_working_loads"] = True
            # C0에는 지자체 월 배정액이 없어 U2 대신 가상 월 누계 U1을 쓴다.
            history = "U0" if self.training else "U2"
            options["seoul_mileage"] = SeoulMileage(
                history="U1" if policy == "C0" else history
            )
        if continuation is not None:
            if (
                (self.area.id != SEOUL and operating is None)
                or (self.training and not (operating and continuation.source.preparing))
                or carry is not None
            ):
                raise ValueError(
                    "연속 검증 또는 대전 초기 준비 상태에만 이월할 수 있습니다."
                )
            carry = continuation.carry
            options["continuation"] = continuation
        if carry is not None:
            ledger, walks, rides = carry
            data = replace(data, carry_in=rides)
            options.update(mileage_opening=ledger, walk_opening=walks)
        if policy == "C0":
            options["policy"] = comparison_campaign or self.campaign
        elif policy == "E0-A":
            options["independent_policy"] = IndependentPolicy.from_model(model)
        elif policy in ("T0", "T", "T+E0-A"):
            from .truck_inference import TruckInference

            if (
                not isinstance(model, TruckInference)
                or model.name != policy
                or model.region != self.area.id
                or model.purpose != self.purpose
                or model.holidays != self.holidays
                or self.experiment.lead_minutes != 2
            ):
                raise ValueError("T 조합·지역·용도·공휴일·마감 시각을 확인하세요.")
            current_model = getattr(forecast, "metadata", {}).get("model")
            if model.predictor_version.startswith("model-c:") or current_model:
                if (
                    model.predictor_version != f"model-c:{current_model}"
                    or getattr(forecast, "inference_mode", None) != "dynamic-v1"
                    or forecast.metadata.get("model_period_sha256")
                    != model.model_period_sha256
                ):
                    raise ValueError("T 학습과 검증의 모델 C 판본이 다릅니다.")
                if (
                    getattr(model.policy, "historical_mileage", False)
                    and getattr(forecast, "mileage_average", None) is None
                ):
                    raise ValueError("서울 28열 E0-A에는 별도 과거 평균이 필요합니다.")
            options["independent_policy"] = model.policy
        elif policy in ("B", "C"):
            options["policy"] = NoMileage() if policy == "B" else ForecastMileage()
        elif policy in RULES:
            if (
                self.area.id != SEOUL
                or self.training
                or carry is not None
                or model is not None
            ):
                raise ValueError(
                    "서울 규칙 비교는 모델 없는 독립일 제한 예산 실험입니다."
                )
            options["policy"] = SeoulRule(policy)
        elif policy is not None:
            raise ValueError("지원하지 않는 독립 비교 정책입니다.")
        if self.training:
            limits = TrainingLimits(region=self.area.id, month=day.strftime("%Y-%m"))
        elif policy == "C0":
            limits = SEOUL_LIMITS
        else:
            limits = planned_limits(self.area.id, data.initial.at, self.plans)
            if self.daily_budget:
                limits = replace(limits, city_daily=True)
        engine, fleet = routed_engine(
            data,
            forecast,
            experiment=self.experiment,
            dispatch=self.dispatch,
            fleet_plan=self.fleets[day],
            response=(self.resources or ResourceScenario(self.area.id)).response(
                seed, operating=operating is not None
            ),
            mileage_seed=seed,
            mileage_limits=limits,
            **options,
        )
        if operating and continuation is not None:
            data = replace(data, initial=engine.snapshot, opening=None)
        return engine, fleet, data

    def register(self, request, progress, saved):
        if self.training != (request.policy == "E0-A"):
            raise ValueError("학습용 원장에서만 기준선을 등록할 수 있습니다.")
        from .date_split import load_registered_split

        split = load_registered_split(self.area.id, request.split_version)
        if self.date_split != split and (split.calendar or self.date_split is not None):
            raise ValueError("검산과 학습의 날짜표가 다릅니다.")
        split.require_training_days(request.days)
        path = preregistration(self.area, request.run_id)
        main = self.purpose == "main"
        days = diagnostic_days(request.days) if main else request.days[:1]
        if saved:
            report = load_independent_preflight(
                path,
                region=self.area.id,
                expected_digest=saved.spec["independent"]["preflight_sha256"],
                require_main=main,
            )
        else:
            folder = self.root / self.area.id
            if split.calendar:
                folder /= split.version
            criteria_path = folder / "criteria.json"
            if main or criteria_path.exists():
                criteria = Criteria(
                    **json.loads(criteria_path.read_text(encoding="utf-8-sig"))
                )
                if split.calendar:
                    from .evaluation.calibrate import basis, check_report

                    report = json.loads((folder / "criteria-c-v1.json").read_bytes())
                    check_report(split, report)
                    months = {
                        row["day"][:7]: row.get("capacity_evidence")
                        for row in report["days"]
                    }
                    for d in days:
                        signature = self.engine(d, request.seed).input_signature()
                        month = d.strftime("%Y-%m")
                        if (
                            basis(signature) != report["days"][0]["basis"]
                            or month in months
                            and signature.get("capacity_evidence") != months[month]
                        ):
                            raise ValueError("대전 보정과 검산의 선정 조건이 다릅니다.")
                    if Criteria(**report["criteria"]) != criteria:
                        raise ValueError("판정표와 보정 근거가 다릅니다.")
            else:
                # 개발용으로 숫자 형식만 검사한다. 채택 판정에는 사용할 수 없다.
                criteria = Criteria(1, 1, 1, 1, 0, 0, 0, 0)
            report = run_independent_preflight(
                self.engine,
                days,
                request.seed,
                region=self.area.id,
                criteria=criteria,
                registration=path,
                purpose=self.purpose,
                historical=main and not split.calendar,
                split_version=split.version,
                progress=progress,
            )
        if (
            report["purpose"] != self.purpose
            or report["seed"] != request.seed
            or report["split"] != split.identity()
            or (split.calendar and set(report["inputs"]) != {str(d) for d in days})
        ):
            raise ValueError("진단 시드·용도·날짜표를 확인하세요.")
        for key, expected in report["inputs"].items():
            current = self.engine(
                date.fromisoformat(key), request.seed
            ).input_signature(include_opening_evidence=main)
            if json.loads(json.dumps(current)) != expected:
                raise ValueError(f"{key} 기준선과 학습의 입력·차량 조건이 다릅니다.")
        return {
            "region": self.area.id,
            "input_sha256": report["input_sha256"],
            "preflight_sha256": report["sha256"],
            "simulated_fleet": any(f.simulated for f in self.fleets.values()),
            "criteria": report["criteria"],
            **(
                {"budget_mode": TRAINING_BUDGET_MODE}
                if self.training
                else {"plans": {p.month: p.digest for p in self.plans}}
            ),
        }
