"""A07 · 검증 날짜를 열기 전 학습일 B/C의 조건·보상 신호·판정 기준을 고정한다."""

import json
import re
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import asdict
from datetime import date, datetime, time
from hashlib import sha256
from math import fsum, isclose, isfinite
from pathlib import Path
from statistics import pstdev

from ..date_split import load_registered_split
from ..engine import EventKind, Outcome, SimulationEngine
from ..engine.budget import KST, _encoded, _publish_once
from ..engine.cutoff import HISTORICAL_OPENING, LEAD, opening_issues
from ..engine.mileage import TRAINING_BUDGET_MODE, TrainingLimits
from ..engine.rewards import REWARD_WEIGHTS
from ..policies import ForecastMileage, NoMileage
from ..resource_scenario import ResourceScenario
from .day import STEPS, run_day
from .p68 import Criteria

VERSION = "independent-baseline-v2"
UNITS = {
    "failures": "first_attempt",
    "abandonments": "rental",
    "empty_minutes": "station_min",
    "excess_minutes": "station_min",
    "approved_points": "P",
    "distance_km": "km",
    "handling_minutes": "truck_min",
    "detour_minutes": "rider_min",
}


def _digest(data):
    return sha256(_encoded(data)).hexdigest()


def _split(region, days, purpose, seed, version="v001"):
    if purpose not in ("development", "main") or type(seed) is not int:
        raise ValueError("진단 목적과 정수 시드를 확인하세요.")
    split = load_registered_split(region, version)
    split.require_training_days(days)
    if split.calendar and len(set(days)) != len(days):
        raise ValueError("검산일 중복")
    if purpose == "main" and (
        not 7 <= len(days) <= 14 or len({day.weekday() < 5 for day in days}) < 2
    ):
        raise ValueError("본 진단은 평일·주말을 포함한 학습일 7~14일이 필요합니다.")
    return split.identity()


def _check_inputs(data, region, day, seed, main, *, historical=False):
    if (
        data["citizen_seed"] != seed
        or data["citizen_response"]
        != ResourceScenario(region)
        .response(seed, operating=bool(data.get("operating_day")))
        .settings()
    ):
        raise ValueError(
            "지역별 R2 시민 반응과 시드를 확인하세요. 구판과 다르면 B/C 진단부터 다시 실행하세요."
        )
    limits = data["limits"]
    if limits.get("budget_mode") == TRAINING_BUDGET_MODE:
        if limits != asdict(TrainingLimits(region=region, month=day.strftime("%Y-%m"))):
            raise ValueError("학습 원장의 지역·월·개인 한도를 확인하세요.")
    elif (
        limits.get("region") != region
        or limits.get("month") != day.strftime("%Y-%m")
        or not limits.get("schedule")
        or limits["city_monthly"] is None
        or not any(
            month == limits["month"]
            and amount == limits["city_monthly"]
            and len(digest) == 64
            for month, amount, digest in limits["schedule"]
        )
        or limits["allocation_pending"]
        or (limits["per_trip"], limits["daily"], limits["monthly"]) != (300, 600, 6000)
    ):
        raise ValueError("진단 지역의 고정 월 예산표와 개인 한도가 필요합니다.")
    operating = data.get("operating_day")
    if operating and (
        region != "daejeon"
        or operating["start"] != datetime.combine(day, time(1), KST).isoformat()
        or operating["mode"] != "independent"
        or operating["history"]
        != ("U0" if limits.get("budget_mode") == TRAINING_BUDGET_MODE else "U2")
        or operating["dj"] != 5
        or data["excess_percent"] != 200
        or data["shorten_ranges"]
        or data["return_limit"] != "unlimited"
        or limits.get("city_daily")
        or data["lead_minutes"] != 2
    ):
        raise ValueError("대전 독립일 B/C 입력 조건이 다릅니다.")
    if operating:
        from ..fieldops.supply import verify_tashu_routes

        verify_tashu_routes(data.get("routes"), str(day))
    expected = "OperatingAverage" if operating else "HistoricalAveragePredictor"
    average = data["predictor"] == expected and not data.get("forecast_model")
    dynamic = (
        not operating
        and data["predictor"] == "DynamicForecast"
        and data.get("forecast_inference") == "dynamic-v1"
        and data["lead_minutes"] == 2
        and re.fullmatch("model-[0-9a-f]{64}", data.get("forecast_model") or "")
        and re.fullmatch("[0-9a-f]{64}", data.get("profiles_sha256") or "")
    )
    if not (average or dynamic) or not data["profiles_sha256"]:
        raise ValueError("B/C 공통 과거 평균 또는 동적 모델 C 입력이 필요합니다.")
    if main:
        if data["lead_minutes"] != 2 or not data["opening_sha256"]:
            raise ValueError("본 진단은 적용 2분 전 관측 근거가 필요합니다.")
        evidence = data.get("opening_evidence")
        if not isinstance(evidence, dict):
            raise ValueError("본 진단에 전날 23:58 관측 근거가 없습니다.")
        if operating and not evidence.get("first_stock_count"):
            issues = (
                []
                if not evidence.get("assumed_receipt")
                else ["대전 첫 회차 보류 근거 오류"]
            )
        else:
            issues = opening_issues(
                evidence,
                datetime.combine(day, time(1 if operating else 0), KST) - LEAD,
                historical=historical and not operating,
            )
        if issues:
            raise ValueError(" · ".join(issues))
        routes = data["routes"]
        schedule = routes.get("schedule", {}) if isinstance(routes, dict) else {}
        if schedule.get("region") != region or schedule.get("day") != day.isoformat():
            raise ValueError("본 진단은 지역·날짜별 규칙 차량 배차표가 필요합니다.")
    if not all(
        data[key]
        for key in ("network_sha256", "trips_sha256", "ledger_sha256", "routes")
    ):
        raise ValueError("재고·이용·원장·배차 근거가 없습니다.")


def _baseline(engine, name):
    """실제 사건과 센터·도시 합계를 대조한다. 정산 보상은 144번째 칸에만 더한다."""
    rule = NoMileage() if name == "B" else ForecastMileage()
    stock = engine.balance.total - engine.balance.net_inflow
    approved = Counter()
    potential = 0
    seen = set()
    scores = []
    operating = bool(getattr(engine, "operating_day", None))
    fresh = {t.trip_id for t in engine.input_trips} if operating else set()
    signals = Counter()

    def check(result, balance):
        nonlocal potential
        if balance.total - balance.net_inflow != stock:
            raise ValueError("대여소·이동·차량·센터·외부 유출입 수량 보존 오류")
        for row in result.payments:
            key = row.trip_id, row.kind
            if key in seen:
                raise ValueError("한 거래에서 같은 방향을 중복 심사했습니다.")
            seen.add(key)
            if operating and row.trip_id in fresh:
                signals["new_approved"] += row.approved
            approved[row.trip_id] += row.approved
            potential += row.potential
            if not 0 <= row.approved <= row.requested or approved[row.trip_id] > 300:
                raise ValueError("거래당 승인 한도를 초과했습니다.")
        city = result.reward.seoul
        failures = sum(
            not e.retry
            and e.kind is not EventKind.TRUCK
            and e.outcome not in (Outcome.APPLIED, Outcome.UNKNOWN_INVENTORY)
            for e in result.events
        )
        if city.failures != failures or city.approved_points != sum(
            p.approved for p in result.payments
        ):
            raise ValueError("첫 실패·승인액과 보상 원항목이 다릅니다.")
        for key in UNITS:
            value = getattr(city, key)
            total = fsum(getattr(row, key) for row in result.reward.by_center.values())
            if not isfinite(value) or value < 0 or not isclose(value, total):
                raise ValueError(f"보상 센터 합계 오류 · {key}")
        return city.score()

    def collect(result):
        decision = result.plan.decision
        expected = rule.decide(decision.observation)
        if getattr(engine, "operating_day", None):
            from ..engine.operating import available_offers

            expected = available_offers(decision.observation.snapshot.at, expected)
        if decision.actions != expected:
            raise ValueError(f"기준선 {name}의 지급·배차 규칙과 다릅니다.")
        if operating:
            from ..observations import TRUCK_WIDTH, encode_observation

            city = encode_observation(decision.observation, state_width=TRUCK_WIDTH)
            signals["truck_choices"] += sum(
                status == "choice" for status, _ in city.truck_status
            )
            signals["offers"] += sum(
                bool(a.mileage.points) for a in decision.actions.values()
            )
        scores.append(check(result, result.balance))

    report = run_day(engine, mock=False, on_step=collect)
    end = engine.settle_day()
    scores[-1] += check(end, end.final.balance)
    reward = report["reward"]
    terms = {key: reward["seoul"][key] for key in UNITS}
    losses = {key: value * REWARD_WEIGHTS[key] for key, value in terms.items()}
    score = -fsum(losses.values())
    if (
        len(scores) != STEPS
        or report["balance_error"]
        or not isclose(score, fsum(scores))
        or not isclose(score, reward["seoul"]["score"])
        or losses != reward["losses"]
        or approved.total() != terms["approved_points"]
        or report["mileage"]["episode_approved_points"] != approved.total()
        or report["mileage"]["episode_potential_points"] != potential
    ):
        raise ValueError("하루 144회와 정산의 8항 보상 검산에 실패했습니다.")
    if (
        not report["first_rental"]["attempts"]
        or not report["coverage"]["forecast_and_range"]
    ):
        raise ValueError("판정 가능한 최초 대여·예측 기준 표본이 없습니다.")
    return {
        **(
            {
                "signals": {
                    k: signals[k] for k in ("offers", "new_approved", "truck_choices")
                }
            }
            if operating
            else {}
        ),
        "steps": len(scores),
        "terms": terms,
        "losses": losses,
        "score": score,
        "loss_share": {
            key: value / -score if score else None for key, value in losses.items()
        },
        "step_stddev": pstdev(scores),
        "nonzero_steps": sum(s != 0 for s in scores),
        "first_rental": report["first_rental"],
        "first_return": report["first_return"],
        "coverage": report["coverage"],
        "budget": report["mileage"]["budget"],
        "potential_points": report["mileage"]["potential_points"],
        "settlement_potential": report["mileage"]["settlement_potential"],
        "episode_potential_points": report["mileage"]["episode_potential_points"],
        "settlement_approved": end.reward.seoul.approved_points,
        "unsettled_trips": report["settlement"]["final"]["unsettled_trips"],
    }


def _check_signals(results, criteria):
    for policy in ("B", "C"):
        rows = [pair[policy] for pair in results.values()]
        if (
            sum(row["first_rental"]["attempts"] for row in rows)
            < (
                max(1000, criteria.min_count)
                if "signals" in rows[0]
                else criteria.min_count
            )
            or not any(row["step_stddev"] for row in rows)
            or not any(row["terms"]["distance_km"] for row in rows)
        ):
            raise ValueError(
                f"{policy}의 학습일 공통 표본·보상 신호·차량 실적을 확인하세요."
            )
    if any("signals" in pair["C"] for pair in results.values()) and (
        any(
            pair["B"]["signals"]["offers"] or pair["B"]["signals"]["new_approved"]
            for pair in results.values()
        )
        or not any(
            pair["C"]["signals"]["new_approved"] and pair["C"]["signals"]["offers"]
            for pair in results.values()
        )
    ):
        raise ValueError("대전 신규 요청의 B 무지급과 C 승인 신호를 확인하세요.")
    if not any(pair["C"]["terms"]["approved_points"] for pair in results.values()):
        raise ValueError("C에서 실제 승인된 지급 신호가 없습니다.")


def _check_operating(inputs, results):
    histories = {r["operating_day"]["history"] for r in inputs.values()}
    if (
        len(histories) != 1
        or len(
            {
                (
                    r["operating_day"]["conflict"],
                    r["routes"]["schedule"]["roster"],
                    r["operating_basis_sha256"],
                )
                for r in inputs.values()
            }
        )
        != 1
    ):
        raise ValueError("대전 검산 원장·충돌·편성이 섞였습니다.")
    from ..fieldops.supply import verify_tashu_routes

    for day, r in inputs.items():
        verify_tashu_routes(r["routes"], day, calibration=True)
    if histories == {"U2"} and not any(
        pair["C"]["signals"]["truck_choices"] for pair in results.values()
    ):
        raise ValueError("대전 T의 선택 가능한 정기 회차가 없습니다.")


def check_paired_ledgers(mileage, truck):
    """두 정책에서 따로 등록한 U0·U2 진단의 원장 외 입력을 대조한다."""
    if (
        any(mileage[k] != truck[k] for k in ("split", "purpose", "seed", "criteria"))
        or mileage["inputs"].keys() != truck["inputs"].keys()
    ):
        raise ValueError("U0·U2 검산의 날짜·시드·판정표가 다릅니다.")
    for day, a in mileage["inputs"].items():
        b = truck["inputs"][day]
        if (
            a["operating_day"]["history"] != "U0"
            or b["operating_day"]["history"] != "U2"
            or a["operating_day"]["conflict"] != b["operating_day"]["conflict"]
            or any(
                a[k] != b[k]
                for k in (
                    "operating_basis_sha256",
                    "trips_sha256",
                    "profiles_sha256",
                    "citizen_response",
                    "routes",
                    "opening_sha256",
                    "network_sha256",
                    "carry_in_sha256",
                )
            )
        ):
            raise ValueError("U0·U2 검산의 입력·편성 또는 원장이 다릅니다.")


def _check_saved_row(row, data, *, legacy=False):
    terms = row["terms"]
    if data.get("operating_day"):
        signals = row.get("signals", {})
        if (
            any(
                type(signals.get(k)) is not int or signals[k] < 0
                for k in ("offers", "new_approved", "truck_choices")
            )
            or signals["new_approved"] > terms["approved_points"]
            or row["unsettled_trips"]
        ):
            raise ValueError("대전 검산의 신규 승인·배차 기회·종료 미결을 확인하세요.")
    if not legacy:
        daily = row.get("potential_points")
        extra = row.get("settlement_potential")
        total = row.get("episode_potential_points")
        if (
            any(type(n) is not int or n < 0 for n in (daily, extra, total))
            or daily + extra != total
            or extra < row["settlement_approved"]
            or daily < terms["approved_points"] - row["settlement_approved"]
        ):
            raise ValueError("기준선의 당일·정산 잠재 지급액 합계가 일치하지 않습니다.")
    budget = row["budget"]
    if data["limits"].get("budget_mode") == TRAINING_BUDGET_MODE:
        valid_budget = budget is None
    elif data.get("operating_day"):
        from .operating_budget import check_calendar_budget

        check_calendar_budget(budget, terms["approved_points"])
        valid_budget = (
            budget["limit"] == data["limits"]["city_monthly"]
            and budget["settlement_approved"] == row["settlement_approved"]
        )
    else:
        valid_budget = (
            budget is not None
            and budget["limit"] == data["limits"]["city_monthly"]
            and budget["opening_remaining"]
            - budget["closing_remaining"]
            + row["settlement_approved"]
            == terms["approved_points"]
        )
    if (
        row["steps"] != STEPS
        or set(terms) != set(UNITS)
        or any(not isfinite(x) or x < 0 for x in terms.values())
        or row["losses"] != {key: terms[key] * REWARD_WEIGHTS[key] for key in UNITS}
        or not isclose(row["score"], -fsum(row["losses"].values()))
        or not valid_budget
        or not row["first_rental"]["attempts"]
        or not row["coverage"]["forecast_and_range"]
    ):
        raise ValueError("저장한 기준선의 보상 또는 승인 근거가 일치하지 않습니다.")


def run_independent_preflight(
    factory: Callable[[date, int, str], SimulationEngine],
    days: Iterable[date],
    seed: int,
    *,
    region: str,
    criteria: Criteria,
    registration: Path,
    purpose: str = "development",
    historical: bool = False,
    split_version: str = "v001",
    progress: Callable[[int, int], None] | None = None,
) -> dict:
    """B/C를 같은 날짜·시드로 실행한다. 다른 설정으로 기존 판정표를 덮어쓸 수 없다."""
    if not isinstance(criteria, Criteria):
        raise TypeError("검증 전에 판정 기준을 명시하세요.")
    days = tuple(days)
    split = _split(region, days, purpose, seed, split_version)
    if split.get("calendar"):
        from ..date_split import DateRole
        from .periods import check_operating_dates

        check_operating_dates(
            load_registered_split(region, split_version), days, DateRole.TRAIN
        )
    inputs, results, budget = {}, {}, {}
    main = purpose == "main"
    if historical and (not main or split.get("calendar")):
        raise ValueError("과거 실험의 자정 보류 판본은 독립 본 진단에만 등록합니다.")
    for i, day in enumerate(sorted(days)):
        key = day.isoformat()
        results[key] = {}
        for index, policy in enumerate(("B", "C"), 1):
            engine = factory(day, seed, policy)
            if engine.snapshot.at != datetime.combine(
                day, time(1 if split.get("calendar") else 0), KST
            ):
                raise ValueError("진단 날짜와 초기 재고 시각이 다릅니다.")
            data = engine.input_signature(include_opening_evidence=main)
            if bool(data.get("operating_day")) != bool(split.get("calendar")):
                raise ValueError("운영일과 날짜표가 다릅니다.")
            _check_inputs(data, region, day, seed, main, historical=historical)
            if inputs.setdefault(key, data) != data:
                raise ValueError(f"{day} B/C 입력·차량 설정이 다릅니다.")
            for month, amount, digest in data["limits"].get("schedule", ()):
                if budget.setdefault(month, (amount, digest)) != (amount, digest):
                    raise ValueError(f"{month} 예산표 판본이 일치하지 않습니다.")
            results[key][policy] = _baseline(engine, policy)
            _check_saved_row(results[key][policy], data)
            if progress:
                progress(2 * i + index, 2 * len(days))
    if main:
        _check_signals(results, criteria)
        if split.get("calendar"):
            _check_operating(inputs, results)
    # 개인별 지급 내역, 호출 시각, 경과 시간은 저장·재개 식별에 쓰지 않는다.
    record = {
        "version": VERSION,
        "region": region,
        "split": split,
        "seed": seed,
        "purpose": purpose,
        "main_ready": main,
        **({"opening_mode": HISTORICAL_OPENING} if historical else {}),
        "criteria": asdict(criteria),
        "weights": dict(REWARD_WEIGHTS),
        "units": UNITS,
        "failure_definition": "known_first_attempt_excluding_retries",
        "inputs": inputs,
        "input_sha256": _digest(inputs),
        "results": results,
    }
    record["sha256"] = _digest(record)
    path = Path(registration)
    path.parent.mkdir(parents=True, exist_ok=True)
    _publish_once(path, _encoded(record))
    return load_independent_preflight(
        path, region=region, expected_digest=record["sha256"], require_main=main
    )


def load_independent_preflight(
    path: Path,
    *,
    region: str,
    expected_digest: str | None = None,
    require_main: bool = True,
) -> dict:
    """학습 재개 시 기준선 재실행 없이 등록 판본과 날짜표를 확인한다."""
    try:
        record = json.loads(Path(path).read_bytes())
        if not isinstance(record, dict):
            raise TypeError("진단 판정표 형식이 다릅니다.")
        digest = record.pop("sha256")
        if (
            digest != _digest(record)
            or expected_digest is not None
            and expected_digest != digest
        ):
            raise ValueError("진단 판정표 해시가 일치하지 않습니다.")
        results = record["results"]
        main = record["purpose"] == "main"
        historical = "opening_mode" in record
        if historical and (not main or record["opening_mode"] != HISTORICAL_OPENING):
            raise ValueError("본 진단의 첫 관측 판본이 다릅니다.")
        # 이전 개발 체크포인트는 정산 잠재액이 미기록인 상태 그대로 재개한다.
        legacy = record["version"] == "independent-baseline-v1" and not main
        days = tuple(date.fromisoformat(k) for k in results)
        split = _split(
            region, days, record["purpose"], record["seed"], record["split"]["version"]
        )
        if (
            (record["version"] != VERSION and (not legacy or split.get("calendar")))
            or (historical and split.get("calendar"))
            or record["region"] != region
            or record["split"] != split
            or record["units"] != UNITS
            or record["weights"] != REWARD_WEIGHTS
            or record["failure_definition"] != "known_first_attempt_excluding_retries"
            or record["main_ready"] is not main
            or require_main
            and not main
            or record["input_sha256"] != _digest(record["inputs"])
            or results.keys() != record["inputs"].keys()
            or any(set(pair) != {"B", "C"} for pair in results.values())
        ):
            raise ValueError("진단 지역·용도·기준선·판본을 확인하세요.")
        if split.get("calendar"):
            from ..date_split import DateRole
            from .periods import check_operating_dates

            check_operating_dates(
                load_registered_split(region, split["version"]), days, DateRole.TRAIN
            )
        if len({d.get("forecast_model") for d in record["inputs"].values()}) != 1:
            raise ValueError("진단 기간의 예측기 판본이 다릅니다.")
        criteria = Criteria(**record["criteria"])
        for day in days:
            key = day.isoformat()
            data = record["inputs"][key]
            if bool(data.get("operating_day")) != bool(split.get("calendar")):
                raise ValueError("저장한 운영일과 날짜표가 다릅니다.")
            _check_inputs(
                data, region, day, record["seed"], main, historical=historical
            )
            for row in results[key].values():
                _check_saved_row(row, data, legacy=legacy)
        if main:
            _check_signals(results, criteria)
            if split.get("calendar"):
                _check_operating(record["inputs"], results)
        return {**record, "sha256": digest}
    except (KeyError, TypeError, AttributeError, OSError) as err:
        raise ValueError("진단 판정표의 필수 근거가 없습니다.") from err
