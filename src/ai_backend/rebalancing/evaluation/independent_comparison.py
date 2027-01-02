"""E0-A 검증일은 두 주다. 주마다 원장을 열고 정책별 실제 미결 운행만 넘긴다."""

import gzip
import json
import re
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict, replace
from datetime import date, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import ortools

from ai_backend.features.publish_directory import publish_directory
from ai_backend.simulation.archive_batch import archive_batch

from ..date_split import FORMAL_STARTS, DateRole, comparison_dates, registered_identity
from ..date_split_sharing import verify_registered_split
from ..day_cache import DayCache
from ..engine.budget import KST
from ..engine.operating import capacity_basis, capacity_months
from ..experiment_settings import Experiment
from ..fieldops.dispatch_checkpoint import (
    dispatch_record,
    evaluation_dispatch,
    recorded_dispatch,
)
from ..independent_run import IndependentDays, preregistration
from ..regions import (
    SEOUL,
    TASHU_ASSUMPTIONS,
    TASHU_FLEET_VERSION,
    TASHU_INPUT_VERSION,
    get_region,
)
from ..resource_scenario import RESOURCE_SCHEMA, ResourceScenario, comparison_scenarios
from ..truck_inference import TruckInference
from ..truck_partner import MileageReference
from ..version import code_hash, execution_version
from . import tashu_comparison as tashu
from .citizen_analysis import citizen_evidence, summarize
from .day import run_day
from .economics import CostDay, compare_costs, costs_csv
from .holdout import check_unused
from .independent_decisions import DecisionAudit
from .independent_metrics import (
    BATCH_SCHEMA,
    MATRIX_POLICIES,
    POLICIES,
    SampleCollector,
    aggregate_days,
    common_day,
    common_matrix,
    report_totals,
    settlement_status,
    weekly_boundaries_match,
)
from .independent_overlap import _CASES, OverlapDiagnostic, compare_sensitivity
from .independent_preflight import load_independent_preflight
from .p68 import Criteria
from .policy_analysis import PAIRS, analyze, pairs_csv
from .preflight import Preflight
from .recording import Recorder, checksum, encode, publish, read_manifest, root

MATRIX_SCHEMA = "policy-matrix-v4"
_OLD_RESOURCES = ("resource-v1", "resource-v2")
_OLD_MATRICES = ("policy-matrix-v2", "policy-matrix-v3")
_LEGACY_MATRIX = "policy-matrix-v2"
_WITH_DISPATCH = (
    10,
    BATCH_SCHEMA,
    RESOURCE_SCHEMA,
    MATRIX_SCHEMA,
    "resource-v2",
    "policy-matrix-v3",
)
_WITH_PRESET = (9, "resource-v1", _LEGACY_MATRIX)
STARTS = FORMAL_STARTS


def validation_days(region, identity=None):
    return comparison_dates(region, identity)


def batch_days(batch):
    region = batch["region"]
    identity = batch.get("split")
    if batch.get("calendar") or (identity and identity.get("calendar")):
        if batch.get("schema") not in (BATCH_SCHEMA, RESOURCE_SCHEMA, MATRIX_SCHEMA):
            raise ValueError("신규 날짜표에 구판 비교 형식을 사용할 수 없습니다.")
        split = registered_identity(region, identity)
        if not split.calendar or split.calendar != batch.get("calendar"):
            raise ValueError("비교표의 운영일 판본이 다릅니다.")
        days = split.comparison_days()
        if {row["day"] for row in batch["rows"]} != {str(d) for d in days} or any(
            row.get("split") != identity for row in batch["rows"]
        ):
            raise ValueError("비교표의 검증일·날짜표가 등록된 두 주와 다릅니다.")
        return days
    if (identity and identity.get("version") != "v001") or any(
        row.get("split") for row in batch["rows"]
    ):
        raise ValueError("신규 비교표의 달력 근거가 없습니다.")
    return validation_days(region)


def _digest(data):
    return sha256(
        json.dumps(data, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _common(signature, previous_hash):
    # 첫날 원장은 동일해야 한다. 이후는 각각의 실제 거래에 따른 차이를 허용한다.
    if previous_hash:
        if signature.get("operating_day"):
            routes = signature["routes"]
            if isinstance(routes, dict) and signature.get("fleet_basis_sha256"):
                # 차량 위치·적재·잔여 경로가 포함된 해시는 각 정책의 상태다.
                signature = {
                    **signature,
                    "routes": {
                        k: v for k, v in routes.items() if k != "network_sha256"
                    },
                }
            # 정책별 결과 상태는 자신의 직전 01시와 대조한다. 고정 기준판·K와 원 요청은 계속 대조한다.
            signature = {
                k: v
                for k, v in signature.items()
                if k
                not in (
                    "network_sha256",
                    "initial_forecast_sha256",
                    "initial_ranges_sha256",
                    "opening_sha256",
                )
            }
        signature = {
            k: v
            for k, v in signature.items()
            if k not in ("ledger_sha256", "walks_sha256", "carry_in_sha256")
        }
    return _digest([previous_hash, signature])


def _stock(data, amount):
    if amount is None or amount == 5:
        return data
    stations = tuple(
        replace(s, inventory=amount) if s.operating else s
        for s in data.initial.stations
    )
    return replace(data, initial=replace(data.initial, stations=stations))


def _costs(rows, expected, region, condition, verdict, pairs=None):
    if not weekly_boundaries_match(rows, expected):
        return []
    statuses = {settlement_status(r) for r in rows}
    if "금액 미정산" in statuses:
        return []
    provisional = "운행 미결" in statuses
    records = {r["policy"]: [] for r in rows}
    for r in rows:
        records[r["policy"]].append(
            CostDay(
                region=region,
                condition=condition,
                policy_id=r["policy"],
                run_id=r["replay_id"],
                day=r["day"],
                seed=r["seed"],
                input_hash=r["input_hash"],
                source_hash=r["source_hash"],
                distance_m=r["distance_m"],
                approved_points=r["approved_points"],
                work_seconds=r["work_seconds"],
                # CostDay는 승인 원장과 금액의 대조 여부만 나타낸다.
                settled=not r["terminal"] or r["unsettled_points"] == 0,
                model_id=r["model_id"],
            )
        )
    if pairs is None:
        pairs = [("C", "E0-A")]
        if condition == "baseline":
            pairs.extend([("B", "E0-A"), ("B", "C")])
    results = [
        row
        for name, candidate in pairs
        for row in compare_costs(
            records[name],
            records[candidate],
            expected=[(d, s, 0) for d, s in expected],
            service_result=verdict
            if name != "B" or verdict == "진단 전용"
            else "무지급 대비 참고",
        )
    ]
    for row in results:
        row["provisional"] = provisional
        if provisional:
            row.update(cost_result="참고용 · 운행 미결", service_result="보류")
    return results


def _play(
    prepared, day, seed, name, model, carry, meta, terminal, progress, meter=None
):
    operating = meta.get("calendar")
    if operating:
        from ..engine.operating import TashuDay
        from .seoul_continuity import TashuContinuation

        block = carry[4].source.block if carry else str(day)
        config = TashuDay(
            block,
            name,
            mode=meta.get("carry_mode", "basic"),
            dj=meta.get("dj", 5),
            conflict=meta.get("conflict", "I00"),
            terminal=terminal,
        )
        engine, fleet, data = prepared.build(
            day,
            seed,
            name,
            model=model,
            operating=config,
            continuation=carry[4] if carry else None,
        )
    else:
        engine, fleet, data = prepared.build(
            day, seed, name, model=model, carry=carry[:3] if carry else None
        )
    signature = engine.input_signature()
    exposure = tashu.Exposure(engine.snapshot) if operating else None
    if operating:
        signature["districts_sha256"] = _digest(data.districts)
        if meta.get("operating_basis") and (
            capacity_basis(signature) != meta["operating_basis"]
            or signature.get("capacity_evidence")
            != meta.get("capacity_months", {}).get(str(day)[:7])
        ):
            raise ValueError("학습과 비교의 대전 K·지점·센터 구성이 다릅니다.")
    if (
        dispatch_record({day.isoformat(): signature}, prepared.dispatch)
        != meta["dispatch"]
    ):
        raise ValueError(f"{day} {name}의 실제 배차 조건이 학습 기록과 다릅니다.")
    collector = SampleCollector(
        engine,
        signature=signature,
        originals=carry[3] if carry else None,
        districts=data.districts if operating else None,
    )
    overlap = OverlapDiagnostic(engine)
    key = uuid4().hex
    activity = Counter()
    if "truck_model" in meta:

        def observe(at, seconds):
            if seconds:
                activity[at] += 1
                activity[at + timedelta(seconds=seconds)] -= 1

        fleet.activity_observer = observe
    kind = {"B": "none", "C": "rule", "E0-A": "E0-A"}.get(name, "T")
    execution = execution_version(
        prepared.area.id,
        prepared.purpose,
        meta["forecast"]["version"],
        kind,
        split=meta.get("split"),
        history=name == "E0-A" and model.width == 28,
        truck_comparison="truck_model" in meta,
    )
    policy = {"kind": kind, "execution": execution}
    if name == "E0-A":
        policy.update(
            run_id=meta["model_id"],
            steps=meta["model_steps"],
            checksum=meta["policy_sha256"],
        )
    if kind == "T":
        policy.update(
            **meta["truck_model"],
            mileage=model.mileage.metadata()
            if model.mileage
            else {"policy": "B" if name == "T0" else "C"},
        )
    meta = {
        **meta,
        "block_input_hash": _common(signature, meta.get("previous_hash")),
        "id": key,
        "day": day.isoformat(),
        "scenario": name,
        "preset": "independent-" + name,
        "ortools": ortools.__version__,
        "execution": execution,
        "policy": policy,
        "budget": engine.budget.limit,
        "inputs": data.summary(),
        "signature": signature,
    }
    # 임시 파일은 개인 원장을 담지 않는다. 144단계와 지급·거리·보존을 모두 확인한 뒤만 게시한다.
    replay_root = root(prepared.area.id)
    replay_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=replay_root, prefix=".pending-") as tmp:
        stage = Path(tmp) / "recording"
        stage.mkdir()
        with gzip.open(
            stage / "timeline.jsonl.gz", "wt", encoding="utf-8", compresslevel=2
        ) as stream:
            recorder = Recorder(stream, data, fleet)
            if carry:
                recorder.rides.update(
                    (w.trip.trip_id, w.trip) for w in carry[1].rentals
                )

            decisions = DecisionAudit(name) if operating and name != "B" else None
            audit = None
            if prepared.area.id == "seoul" and "truck_model" in meta:
                from .seoul_trucks import SeoulInterventionAudit

                audit = SeoulInterventionAudit()

            def step(result):
                if audit is not None:
                    audit.observe(result)
                if meter:
                    meter.record(result)
                if exposure:
                    exposure.step(result)
                collector.on_step(result)
                overlap.on_step(result)
                if decisions:
                    recorder(result, policy_decisions=decisions.record(result.plan))
                else:
                    recorder(result)

            report = run_day(
                engine,
                mock=False,
                on_step=step,
                include_stations=True,
                terminal=terminal,
                progress=progress,
                weights=prepared.experiment.weights,
            )
        if decisions:
            report["policy_decisions"] = decisions.summary()
        if meter and terminal:
            meter.payments(engine.settlement.payments)
        if audit is not None:
            report["dispatch"]["seoul_interventions"] = audit.summary(
                fleet, report["dispatch"]
            )
        report.update(
            citizen_activity=citizen_evidence(
                report,
                engine.settlement,
                retry_profile=signature["citizen_response"].get("retry_profile"),
            ),
            scenario=name,
            shifts=fleet.shift_report(),
            overlap=overlap.summary(),
            dispatch_rounds=dict(fleet.dispatch_rounds),
        )
        operations = {}
        if exposure or "truck_model" in meta:
            active = peak = 0
            for at in sorted(activity):
                active += activity[at]
                peak = max(peak, active)
            operations = {
                "active_peak": peak,
                **{
                    k: report["reward"]["seoul"][k]
                    for k in ("empty_minutes", "excess_minutes")
                },
            }
            if exposure:
                operations.update(exposure.totals)
            report["operations"] = operations
        paid = report["mileage"]["episode_approved_points"]
        if (
            report["balance_error"]
            or report["steps"] != 144
            or report["overlap"]["approved_points"] != paid
            or round(report["reward"]["seoul"]["distance_km"] * 1000)
            != fleet.metrics["distance_m"]
        ):
            raise ValueError("자전거 보존·단계·마일리지 승인·차량 거리를 확인하세요.")
        state = engine.mileage_state
        initial = report["mileage"]["budget"]["opening_remaining"]
        if operating:
            from .operating_budget import check_calendar_budget

            check_calendar_budget(report["mileage"]["budget"], paid)
        elif not engine.budget or initial - engine.budget.remaining != paid:
            raise ValueError("정산 포함 승인액이 월 원장과 다릅니다.")
        if (
            not operating
            and carry
            and initial != engine.budget.limit - carry[0].city_spent
        ):
            raise ValueError("전날 마감 잔액과 오늘 시작 잔액이 다릅니다.")
        sample = collector.finish(report, day=day.isoformat(), seed=seed, policy=name)
        meta["dispatch_rounds"] = report["dispatch_rounds"]
        publish(stage, meta, report)
    next_carry = None
    if not terminal:
        walks, rides = engine.walk_opening, tuple(engine.in_transit.values())
        next_carry = (state, walks, rides, collector.next_originals(rides, walks))
        if operating:
            next_carry += (TashuContinuation(engine),)
    return (
        sample,
        next_carry,
        signature,
        {
            "replay_id": key,
            **({"split": meta["split"]} if meta.get("calendar") else {}),
            "source_hash": meta["files"]["report.json"],
            **({"policy_decisions": report["policy_decisions"]} if decisions else {}),
            "model_id": policy.get("run_id"),
            **operations,
            **(_seoul_exposure(report) if prepared.area.id == SEOUL else {}),
            "citizen_activity": report["citizen_activity"],
            "overlap": report["overlap"],
            **_budget_evidence(report),
            "dispatch_rounds": report["dispatch_rounds"],
        },
    )


def _seoul_exposure(report):
    # 기존 사건 시각 적분값을 사용한다. 400% 시간은 200% 시간의 부분집합이다.
    sensitivity = report["seoul_reward"]["sensitivity"]
    return {
        "empty_minutes": report["reward"]["seoul"]["empty_minutes"],
        "excess_minutes": report["reward"]["seoul"]["excess_minutes"],
        "above_400_minutes": sensitivity["above_400_minutes"],
    }


def _budget_evidence(report):
    mileage = report["mileage"]
    budget = mileage["budget"]
    potential = mileage["episode_potential_points"]
    approved = mileage["episode_approved_points"]
    operating = budget.get("period") == "operating-day-v1"
    if operating:
        from .operating_budget import check_calendar_budget

        check_calendar_budget(budget, approved)
    if not 0 <= approved <= potential or (
        not operating and approved > budget["opening_remaining"]
    ):
        raise ValueError("정산 포함 잠재 지급액·승인액과 시작 잔액을 확인하세요.")
    return {
        "potential_points": potential,
        "opening_remaining": budget["opening_remaining"],
        "remaining_after_settlement": budget["remaining_after_settlement"]
        if operating
        else budget["opening_remaining"] - approved,
        **(
            {
                "calendar_days": budget["calendar_days"],
                "operating_day": report["operating_day"],
            }
            if operating
            else {}
        ),
        "exhausted_at": budget["exhausted_at"],
        **({"daily": budget["daily"]} if "daily" in budget else {}),
        **mileage.get("seoul_thresholds", {}),
        **mileage.get("seoul_efficiency", {}),
    }


def _sample_days(
    prepared,
    days,
    seed,
    condition,
    model,
    meta,
    progress,
    names,
    variants,
    comparison=None,
):
    carry = {}
    c0_carry = None
    previous_ids = {}
    previous = None
    for index, day in enumerate(days):
        terminal = index + 1 == len(days) or days[index + 1] != day + timedelta(days=1)
        if not carry:
            previous = None
        items = {}
        samples = []
        common = None
        meters = {}
        for name in names:

            def tick(n, day=day, name=name):
                progress(f"{condition} · {day} · {name} · {n}/144")

            tick(0)
            if comparison:
                meters[f"{condition}:{name}"] = comparison.meter(day)
            sample, following, signature, extra = _play(
                prepared,
                day,
                seed,
                name,
                variants.get(name, model),
                carry.get(name),
                {
                    **meta,
                    "previous_hash": previous,
                    **(
                        {"previous_replay": previous_ids.get(name)}
                        if meta.get("protocol")
                        else {}
                    ),
                },
                terminal,
                tick,
                meters.get(f"{condition}:{name}"),
            )
            current = _common(signature, previous)
            if prepared.resources is not None:
                extra["available_peak"] = prepared.resources.verify(
                    day.isoformat(), signature
                )
            if common is not None and common != current:
                raise ValueError(
                    f"{day} 정책별 초기 재고·시드·원장·배차 조건이 다릅니다."
                )
            common = current
            if meta.get("protocol"):
                extra["previous_replay"] = previous_ids.get(name)
                previous_ids[name] = None if terminal else extra["replay_id"]
            items[name] = extra
            samples.append(sample)
            carry[name] = following
        if comparison:
            from .seoul_episodes import _play as play_c0

            meter = meters[f"{condition}:C0"] = comparison.meter(day)
            link, originals = c0_carry or (None, None)

            def c0_progress(step, day=day):
                progress(f"{condition} · {day} · C0 · {step}/144")

            c0_progress(0)
            c0, _, _, _, c0_carry, _ = play_c0(
                prepared,
                day,
                "C0",
                None,
                meta,
                c0_progress,
                link,
                originals,
                terminal,
                meter=meter,
                weekly=True,
            )
            comparison.add(
                day,
                [
                    replace(
                        s, meta={**s.meta, "policy": f"{condition}:{s.meta['policy']}"}
                    )
                    for s in [*samples, c0]
                ],
                meters,
            )
        yield samples, items, common
        previous = common
        if terminal:
            carry.clear()


def _case(prepared, days, seed, condition, model, meta, progress, comparison=None):
    supply, delay, stock = _CASES[prepared.area.id][condition]
    names = POLICIES if condition == "baseline" else POLICIES[1:]
    rows = []
    for samples, items, common in _sample_days(
        prepared,
        days,
        seed,
        condition,
        model,
        {**meta, "dj": stock or 5} if meta.get("calendar") else meta,
        progress,
        names,
        {},
        comparison,
    ):
        for row in common_day(samples, policies=names):
            rows.append(
                {
                    **row,
                    **items[row["policy"]],
                    "condition": condition,
                    "input_hash": common,
                    "supply_percent": supply,
                    "delay_percent": delay,
                    "stock": stock,
                }
            )
    return rows


def _matrix(
    originals,
    drive,
    area,
    days,
    experiment,
    model,
    variants,
    meta,
    progress,
    *,
    dispatch,
    comparison=None,
):
    """동일한 원본에서 편성과 시민 반응만 바꾸고 정책별 주간 원장은 분리한다."""
    generators = {}
    fixed = None
    with ExitStack() as stack:
        cases = meta.get("cases")
        settings_by_label = (
            {k: v["resources"] for k, v in cases.items()} if cases else meta["matrix"]
        )
        for condition, settings in settings_by_label.items():
            case = cases[condition] if cases else {}
            progress(f"{condition} · 편성 준비")
            scenario = ResourceScenario.restore(area.id, settings)
            cache = stack.enter_context(DayCache(days))
            prepared = IndependentDays(
                drive,
                area,
                days,
                meta["purpose"],
                cache,
                experiment,
                dispatch=dispatch,
                resources=scenario,
                daily_budget=case.get("daily_budget", meta.get("daily_budget", False)),
                date_split=registered_identity(area.id, meta["split"])
                if meta.get("calendar")
                else None,
            )
            if prepared.holidays != variants.get("T", model).holidays:
                raise ValueError("공휴일 판본이 달라졌습니다.")
            for index, day in enumerate(days, start=1):
                progress(f"{condition} · {day} · 입력 준비 {index}/{len(days)}")
                prepared.add(day, *originals.get(day))
            frozen = _fixed(prepared)
            if fixed is None:
                fixed = frozen
            elif fixed != frozen:
                raise ValueError("자원 조건 사이 월 예산표·센터 설정이 변경됐습니다.")
            generators[condition] = _sample_days(
                prepared,
                days,
                meta["seed"],
                condition,
                model,
                {**meta, **case, "condition": condition, "resources": settings},
                progress,
                tuple(case.get("policies", MATRIX_POLICIES)),
                variants,
                comparison,
            )
        rows = []
        movement_carry = {}
        for day in days:
            groups = {}
            evidence = {}
            for condition, stream in generators.items():
                groups[condition], items, common = next(stream)
                evidence[condition] = (items, common)
            daily = (
                tashu.matched_rows(groups, cases, movement_carry)
                if cases
                else common_matrix(groups, movement_carry)
            )
            for row in daily:
                condition = row["condition"]
                items, common = evidence[condition]
                rows.append({**row, **items[row["policy"]], "input_hash": common})
    return rows, fixed


def _fixed(prepared):
    if not prepared.plans:
        raise ValueError("제한 예산 평가에는 월 예산표가 필요합니다.")
    return {
        "plans": {p.month: p.digest for p in prepared.plans},
        "assignments": {
            str(d): {
                k: v
                for k, v in plan.signature.items()
                if k
                not in (
                    "schedules",
                    "delay_percent",
                    "supply_percent",
                    "staffing_percent",
                )
            }
            for d, plan in prepared.fleets.items()
        },
    }


def _root(area):
    return area.directory("experiments") / "independent"


def _save(area, report):
    report["citizen_summary"] = summarize(report)
    folder = _root(area)
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder, prefix=".pending-") as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        (stage / "summary.json").write_text(encode(report), encoding="utf8")
        if "analysis" in report:
            (stage / "pairs.csv").write_text(
                pairs_csv(report["analysis"]), encoding="utf-8-sig", newline=""
            )
        if report["costs"]:
            (stage / "costs.csv").write_text(
                costs_csv(report["costs"]), encoding="utf-8-sig", newline=""
            )
        (stage / "COMPLETE").write_text(
            checksum(stage / "summary.json"), encoding="ascii"
        )
        publish_directory(stage, folder / report["batch_id"])


def read_batch(region, key, *, verify=True):
    if not re.fullmatch("[0-9a-f]{32}", key):
        raise ValueError("비교 ID를 확인하세요.")
    folder = _root(get_region(region)) / key
    for file in (folder / "summary.json", folder / "COMPLETE"):
        if file.resolve() != file or not file.is_file():
            raise ValueError("완료된 비교 기록을 찾을 수 없습니다.")
    raw = (folder / "summary.json").read_bytes()
    if sha256(raw).hexdigest() != (folder / "COMPLETE").read_text(encoding="ascii"):
        raise ValueError("비교표가 변경되었습니다.")
    batch = json.loads(raw)
    if batch.get("schema") == "policy-matrix-v1":
        raise ValueError(
            "구판에는 공통 요청의 이동 근거가 없습니다. 여섯 정책 비교를 다시 실행하세요."
        )
    if (
        batch["batch_id"] != key
        or batch["region"] != region
        or batch["schema"]
        not in (1, 2, 3, 4, 5, 6, 7, 8, *_WITH_PRESET, *_WITH_DISPATCH)
    ):
        raise ValueError("비교표 지역·ID·판본이 다릅니다.")
    if region == "daejeon" and (
        batch.get("calendar")
        or (batch.get("split") or {}).get("version") not in (None, "v001")
        or any("split" in row for row in batch.get("rows", ()))
    ):
        batch_days(batch)
    if (batch["schema"] in (*_OLD_RESOURCES, RESOURCE_SCHEMA)) != (
        "resources" in batch
    ):
        raise ValueError("운영 자원 진단 판본과 설정이 일치하지 않습니다.")
    if batch["schema"] in _WITH_DISPATCH:
        dispatch = recorded_dispatch(batch.get("dispatch"))
        if batch["minutes"] != dispatch.cadence.minutes:
            raise ValueError("비교표의 배차 주기가 저장된 설정과 다릅니다.")
    elif "dispatch" in batch and (
        batch["schema"] not in _WITH_PRESET or "preset" not in batch["dispatch"]
    ):
        raise ValueError("구판 비교표에 새 배차 설정이 섞였습니다.")
    legacy = batch["schema"] in (*_OLD_RESOURCES, *_OLD_MATRICES)
    resources = (
        ResourceScenario.restore(region, batch["resources"], legacy=legacy)
        if "resources" in batch
        else None
    )
    matrix = batch["schema"] in (*_OLD_MATRICES, MATRIX_SCHEMA)
    if matrix != ("matrix" in batch) or matrix != ("truck_model" in batch):
        raise ValueError("정책 비교 판본과 모델 설정이 다릅니다.")
    protocol = batch.get("protocol")
    if (
        protocol
        and (
            protocol != tashu.PROTOCOL
            or not batch.get("calendar")
            or region != "daejeon"
        )
        or ("cases" in batch) != bool(protocol)
        or bool(batch.get("calendar")) != bool(protocol)
    ):
        raise ValueError("비교 판본 또는 조건표가 다릅니다.")
    if verify:
        current = batch["schema"] in (BATCH_SCHEMA, RESOURCE_SCHEMA, MATRIX_SCHEMA)
        if current and (
            not batch.get("citizen_summary")
            or any("citizen_activity" not in row for row in batch["rows"])
            or batch["citizen_summary"] != summarize(batch)
        ):
            raise ValueError("시민 반응 요약과 일별 근거가 다릅니다.")
        summary = (
            tashu.results(batch, batch_days(batch))
            if protocol
            else _matrix_results(batch)
            if matrix
            else {}
        )
        if any(batch[k] != v for k, v in summary.items()):
            raise ValueError("정책 분석과 일별 근거가 다릅니다.")
        if matrix or protocol:
            csv_path = folder / "pairs.csv"
            if csv_path.resolve() != csv_path or csv_path.read_bytes() != pairs_csv(
                batch["analysis"]
            ).encode("utf-8-sig"):
                raise ValueError("정책 차이 CSV와 비교표가 다릅니다.")
        if batch["costs"]:
            csv_path = folder / "costs.csv"
            if csv_path.resolve() != csv_path or csv_path.read_bytes() != costs_csv(
                batch["costs"]
            ).encode("utf-8-sig"):
                raise ValueError("비용 CSV와 비교표가 다릅니다.")
        inputs_by_id = (
            {r["replay_id"]: r["input_hash"] for r in batch["rows"]} if protocol else {}
        )
        for row in batch["rows"]:
            record = read_manifest(row["replay_id"], region)
            if (
                record.get("calendar") != batch.get("calendar")
                or batch.get("calendar")
                and record.get("split") != batch["split"]
            ):
                raise ValueError("재생 기록과 비교표의 날짜표가 다릅니다.")
            if record.get("forecast") != batch.get("forecast"):
                raise ValueError("재생 기록과 비교표의 예측기 판본이 다릅니다.")
            if record.get("dispatch") != batch.get("dispatch") or (
                batch["schema"] in _WITH_DISPATCH
                and (
                    not isinstance(row.get("dispatch_rounds"), dict)
                    or row["dispatch_rounds"] != record.get("dispatch_rounds")
                )
            ):
                raise ValueError("지도 기록과 비교표의 배차 설정이 다릅니다.")
            settings = batch.get("resources")
            daily = batch.get("daily_budget", False)
            if protocol:
                case = batch["cases"][row["condition"]]
                settings = case["resources"]
                daily = case["daily_budget"]
                resources = ResourceScenario.restore(region, settings)
                if (
                    any(
                        record.get(k) != batch[k]
                        for k in (
                            "cases",
                            "protocol",
                            "options",
                            "conflict",
                            "operating_basis",
                        )
                    )
                    or any(record.get(k) != v for k, v in case.items())
                    or any(
                        record.get(k) != batch.get(k)
                        for k in (
                            "code_sha256",
                            "preflight_sha256",
                            "truck_preflight_sha256",
                            "capacity_months",
                            "input_version",
                            "mapping_version",
                        )
                    )
                    or record.get("previous_replay") != row["previous_replay"]
                    or record["previous_hash"]
                    != inputs_by_id.get(row["previous_replay"])
                    or capacity_basis(record["signature"]) != batch["operating_basis"]
                    or record["signature"].get("capacity_evidence")
                    != batch.get("capacity_months", {}).get(row["day"][:7])
                    or record.get("model_steps") != batch["model_steps"]
                    or record["policy"].get("run_id") != row["model_id"]
                    or (
                        row["policy"] == "E0-A"
                        and (
                            record["policy"]["checksum"] != batch["policy_sha256"]
                            or record["policy"]["steps"] != batch["model_steps"]
                        )
                    )
                    or _common(record["signature"], record["previous_hash"])
                    != row["input_hash"]
                ):
                    raise ValueError("운영일 재생의 조건표·주간 연결이 다릅니다.")
            if matrix:
                if row["policy"].startswith("T"):
                    mileage = (
                        MileageReference(
                            batch["model_id"],
                            batch["model_steps"],
                            batch["policy_sha256"],
                        ).metadata()
                        if row["policy"] == "T+E0-A"
                        else {"policy": "B" if row["policy"] == "T0" else "C"}
                    )
                    if record["policy"].get("mileage") != mileage or any(
                        record["policy"].get(k) != v
                        for k, v in batch["truck_model"].items()
                    ):
                        raise ValueError(
                            "지도 기록의 두 정책과 비교표의 가중치가 다릅니다."
                        )
                settings = batch["matrix"][row["condition"]]
                resources = ResourceScenario.restore(region, settings, legacy=legacy)
                if (
                    record.get("truck_model") != batch["truck_model"]
                    or record.get("matrix") != batch["matrix"]
                    or record.get("sweep") != batch["sweep"]
                    or record.get("model_steps") != batch["model_steps"]
                    or record["policy"].get("run_id") != row["model_id"]
                ):
                    raise ValueError("재생 기록의 T 실행 정보가 다릅니다.")
            if batch.get("calendar"):
                signature = record["signature"]
                scenario = resources or ResourceScenario(region)
                scenario.verify(row["day"], signature)
                if (
                    signature.get("citizen_response")
                    != scenario.response(row["seed"], operating=True).settings()
                    or signature.get("excess_percent") != 200
                    or signature.get("limits", {}).get("city_daily", False) is not daily
                ):
                    raise ValueError(
                        "대전 운영일 시민 반응·보상·일 한도 판본이 다릅니다."
                    )
            if record.get("resources") != settings or (
                resources is not None
                and (
                    (not matrix and not protocol and row["condition"] != "baseline")
                    or resources.verify(row["day"], record["signature"], legacy=legacy)
                    != row["available_peak"]
                )
            ):
                raise ValueError("지도 기록과 운영 자원 실험 조건이 다릅니다.")
            replay_dir = root(region) / row["replay_id"]
            if (
                record["independent_batch"] != key
                or record["block_input_hash"] != row["input_hash"]
                or record["model_id"] != batch["model_id"]
                or record["policy_sha256"] != batch["policy_sha256"]
                or record["scenario"] != row["policy"]
                or record["condition"] != row["condition"]
                or record["day"] != row["day"]
                or record["seed"] != row["seed"]
                or record.get("daily_budget", False) is not daily
                or record["files"]["report.json"] != row["source_hash"]
                or checksum(replay_dir / "report.json") != row["source_hash"]
                or checksum(replay_dir / "timeline.jsonl.gz")
                != record["files"]["timeline.jsonl.gz"]
            ):
                raise ValueError("지도 기록과 비교표의 조건이 다릅니다.")
            if current or matrix or batch["schema"] in (9, 10):
                report = json.loads((replay_dir / "report.json").read_bytes())
                if ("daily" in row) is not daily or row.get("daily") != report[
                    "mileage"
                ]["budget"].get("daily"):
                    raise ValueError("재생 기록과 지자체 일일 한도 근거가 다릅니다.")
                if (
                    region == SEOUL
                    and "above_400_minutes" in row
                    and any(row.get(k) != v for k, v in _seoul_exposure(report).items())
                ):
                    raise ValueError("서울 고갈·과잉 시간과 재생 기록이 다릅니다.")
                if current and row["citizen_activity"] != report["citizen_activity"]:
                    raise ValueError("재생 기록과 시민 반응 근거가 다릅니다.")
                if protocol and (
                    any(row[k] != v for k, v in report_totals(report).items())
                    or report["steps"] != 144
                    or report["balance_error"]
                    or report["scenario"] != row["policy"]
                    or (
                        report["settlement"] is not None
                        and row["pending_trips"]
                        != report["settlement"]["operating_end"]["unsettled_trips"]
                    )
                    or row.get("policy_decisions") != report.get("policy_decisions")
                    or any(row[k] != v for k, v in report["operations"].items())
                ):
                    raise ValueError("대전 재생의 판단·운영 근거가 다릅니다.")
                if matrix and any(
                    row[k] != report["operations"][k]
                    for k in ("empty_minutes", "excess_minutes", "active_peak")
                ):
                    raise ValueError("재생 기록의 운영량과 다릅니다.")
                if row["approved_points"] != report["mileage"][
                    "episode_approved_points"
                ] or any(row.get(k) != v for k, v in _budget_evidence(report).items()):
                    raise ValueError("지도 기록과 비교표의 예산 근거가 다릅니다.")
    if "campaign" in batch:
        from .campaign_comparison import verify_comparison

        verify_comparison(batch)
    return batch


def list_batches(region):
    folder = _root(get_region(region))
    labels = {}
    if folder.is_dir():
        for path in folder.iterdir():
            if not re.fullmatch("[0-9a-f]{32}", path.name):
                continue
            try:
                batch = read_batch(region, path.name, verify=False)
                labels[path.name] = (
                    f"{batch['created']} · {batch['model_id']} · {len(batch['rows'])}건"
                )
                if "campaign" in batch:
                    labels[path.name] = (
                        f"{batch['created']} · {batch['model_id']} · {len(batch['campaign']['rows'])}건 · C0 포함"
                    )
                if batch.get("options", {}).get("budget_pair"):
                    labels[path.name] += " · 일일 한도 ON/OFF"
                elif batch.get("daily_budget"):
                    labels[path.name] += " · 일일 한도 ON"
                if settings := batch.get("dispatch"):
                    labels[path.name] += (
                        f" · {settings.get('routing_preset', settings.get('preset')) or '직접 설정'} · {settings['cadence']}"
                    )
                if "truck_model" in batch:
                    labels[path.name] += (
                        f" · {7 if 'campaign' in batch else 6}개 정책 · T {batch['truck_model']['run_id']}"
                    )
                if "resources" in batch:
                    labels[path.name] += " · 자원 진단 · " + ResourceScenario.restore(
                        region,
                        batch["resources"],
                        legacy=batch["schema"] in _OLD_RESOURCES,
                    ).comparison_label(bool(batch.get("calendar")))
            except (KeyError, TypeError, ValueError, OSError):
                labels[path.name] = f"손상된 기록 · {path.name[:8]}"
    return dict(sorted(labels.items(), key=lambda item: item[1], reverse=True))


def _evaluation_seed(region, purpose, training_seed, override):
    if override is None:
        return training_seed
    if (
        region != SEOUL
        or purpose != "development"
        or type(override) is not int
        or not 0 <= override < 2**32
    ):
        raise ValueError(
            "평가 시드 변경은 서울 개발 검증의 32비트 부호 없는 정수만 가능합니다."
        )
    return override


def compare_independent(
    drive,
    region,
    run_id,
    steps,
    policy_sha256,
    *,
    purpose,
    stress=False,
    resources: ResourceScenario | None = None,
    truck: dict | None = None,
    sweep: str = "selected",
    evaluation_seed: int | None = None,
    episode_days: int | None = None,
    campaign_source: str | Path | None = None,
    models_dir: Path = Path("data/models"),
    daily_budget: bool = False,
    carry_mode=None,
    capacities=None,
    candidate=None,
    budget_pair=False,
    progress=lambda message: None,
):
    """검증일을 임의로 교체하지 않는다. 마지막 시험 구간은 열지 않는다."""
    from ..policy_checkpoints import load_recorded_policy

    if region == SEOUL and truck is None and sweep != "selected":
        raise ValueError("일괄 진단에는 T 모델을 지정하세요.")
    if resources is not None and (
        not isinstance(resources, ResourceScenario)
        or resources.region != region
        or (stress and region == SEOUL)
    ):
        raise ValueError(
            "운영 자원 진단은 같은 지역에서 기존 민감도 검사와 따로 실행하세요."
        )
    area = get_region(region)
    if campaign_source is not None and region != SEOUL:
        raise ValueError("C0 비교는 서울에서만 지원합니다.")
    if episode_days is not None:
        from . import seoul_episodes

        if region != SEOUL or stress or resources is not None or sweep != "selected":
            raise ValueError("서울 연속 진단은 기본 편성에서만 실행하세요.")
        days = tuple(d for group in seoul_episodes.blocks(episode_days) for d in group)
    model, record = load_recorded_policy(
        run_id, step=steps, region=region, purpose=purpose
    )
    spec = record["spec"]
    if (
        spec["policy"]["policy"] != "E0-A"
        or record["sha256"]["policy.pt"] != policy_sha256
    ):
        raise ValueError("선택한 E0-A 모델과 체크포인트가 다릅니다.")
    dispatch, dispatch_meta = evaluation_dispatch(spec)
    split = verify_registered_split(drive, region, spec["date_split"]["version"])
    if split.identity() != spec["date_split"]:
        raise ValueError("학습 날짜표가 변경되었습니다.")
    if episode_days is None:
        days = split.comparison_days() if split.calendar else validation_days(region)
    split.require_days(days, DateRole.VALIDATION)
    training = tuple(date.fromisoformat(k) for k in spec["inputs"]["days"])
    split.require_training_days(training)
    if split.calendar:
        from .periods import check_operating_dates

        check_operating_dates(split, training, DateRole.TRAIN)
        check_operating_dates(split, days, DateRole.VALIDATION)
    check_unused(days, region)
    reg = load_independent_preflight(
        preregistration(area, run_id),
        region=region,
        expected_digest=spec["independent"]["preflight_sha256"],
        require_main=purpose == "main",
    )
    if (
        reg["split"] != split.identity()
        or reg["purpose"] != purpose
        or reg["seed"] != spec["seed"]
        or reg["input_sha256"] != spec["independent"]["input_sha256"]
        or reg["criteria"] != spec["independent"]["criteria"]
    ):
        raise ValueError("기준선 등록과 모델의 조건이 다릅니다.")
    criteria = Criteria(**reg["criteria"])
    inputs = area.inputs()
    if split.calendar:
        if carry_mode not in (None, "basic", "full"):
            raise ValueError("대전 주간 이월 방식이 다릅니다.")
        if any(r["operating_day"]["history"] != "U0" for r in reg["inputs"].values()):
            raise ValueError("E0-A는 U0 검산을 등록하세요.")
        inputs = inputs.for_operating_day(split, capacities)
    elif (
        carry_mode is not None
        or capacities is not None
        or candidate is not None
        or budget_pair
        or (truck is None and sweep != "selected")
        or (resources is not None and stress)
    ):
        raise ValueError("신규 대전 날짜표에만 운영일 입력을 지정할 수 있습니다.")
    if spec["predictor_version"] != inputs.average_version:
        raise ValueError("학습과 검증의 과거 평균 판본이 다릅니다.")
    seed = _evaluation_seed(region, purpose, spec["seed"], evaluation_seed)
    experiment = Experiment(**spec["experiment"])
    comparison = None
    if campaign_source is not None:
        from .campaign_comparison import CampaignComparison

        progress("C0 적용 기간 및 대상 대여소 확인")
        comparison = CampaignComparison(
            drive,
            days,
            {date.fromisoformat(k) for k in spec["holidays"]},
            campaign_source,
        )
    batch_id = uuid4().hex
    expected = [(d.isoformat(), seed) for d in days]
    meta = {
        "schema": 2,
        "phase": "validation",
        "local_only": True,
        "region": region,
        "purpose": purpose,
        "independent_batch": batch_id,
        **(
            {
                "split": split.identity(),
                "calendar": split.calendar,
                "carry_mode": carry_mode or "basic",
            }
            if split.calendar
            else {}
        ),
        "daily_budget": daily_budget,
        "created": datetime.now(KST).isoformat(timespec="seconds"),
        "model_id": run_id,
        "model_steps": steps,
        "policy_sha256": policy_sha256,
        "seed": seed,
        "intercept": -1.5,
        "experiment": asdict(experiment),
        "minutes": dispatch.cadence.minutes,
        "dispatch": dispatch_meta,
        "forecast": {"version": inputs.average_version},
        "input_version": TASHU_INPUT_VERSION if split.calendar else area.input_version,
        "mapping_version": TASHU_FLEET_VERSION
        if split.calendar
        else "regional-supply-v1",
        "assumptions": TASHU_ASSUMPTIONS if split.calendar else area.assumptions,
        "code_sha256": code_hash(),
        "preflight_sha256": reg["sha256"],
        **({"opening_mode": reg["opening_mode"]} if "opening_mode" in reg else {}),
    }
    if region == SEOUL:
        meta["training_seed"] = spec["seed"]
        meta["evaluation_seed"] = seed
    if truck is not None:
        if (
            (stress and not split.calendar)
            or not isinstance(truck, dict)
            or set(truck) != {"run_id", "steps", "checksum"}
        ):
            raise ValueError(
                "T 실행·단계·해시를 지정하고 기존 민감도 검사를 해제하세요."
            )
        joint = TruckInference.load(
            drive,
            region=region,
            purpose=purpose,
            **truck,
            expected_dispatch=dispatch_meta,
            mileage=MileageReference(run_id, steps, policy_sha256),
        )
        if split.calendar:
            from .independent_preflight import check_paired_ledgers

            truck_reg = load_independent_preflight(
                preregistration(area, truck["run_id"]),
                region=region,
                expected_digest=joint.preflight_sha256,
                require_main=purpose == "main",
            )
            check_paired_ledgers(reg, truck_reg)
            meta["truck_preflight_sha256"] = truck_reg["sha256"]
        target = resources or ResourceScenario(region)
        scenarios = comparison_scenarios(target, sweep, operating=bool(split.calendar))
        meta["sweep"] = sweep
        meta["matrix"] = {
            c.comparison_label(bool(split.calendar)): asdict(c) for c in scenarios
        }
        meta["truck_model"] = {**truck, "training_partner": joint.training_partner}
    elif resources is not None:
        meta["resources"] = asdict(resources)
    if split.calendar:
        from ..engine.operating import training_basis

        months = capacity_months(spec["inputs"]["days"], reg["inputs"])
        basis = training_basis(spec["inputs"]["days"])
        if basis != training_basis(reg["inputs"]):
            raise ValueError("학습과 검산의 편성·충돌 조건·K가 다릅니다.")
        roster, conflict, operating_basis = basis
        if resources and (
            resources.tashu_roster not in (None, roster)
            or resources.response_multiplier != 1
            or resources.behavior != "regional"
            or resources.staffing_percent != 100
        ):
            raise ValueError(
                "선정 편성을 유지하고 시민 반응은 민감도 조건으로 지정하세요."
            )
        options = {
            "roster": roster,
            "candidate": candidate
            if candidate is not None
            else "T+E0-A"
            if truck
            else "E0-A",
            "truck": truck is not None,
            "stress": stress,
            "sweep": sweep,
            "daily_budget": daily_budget,
            "budget_pair": budget_pair,
            "carry_mode": meta["carry_mode"],
        }
        meta.pop("resources", None)
        meta.update(
            protocol=tashu.PROTOCOL,
            options=options,
            cases=tashu.schedule(**options),
            sweep=sweep,
            conflict=conflict,
            operating_basis=operating_basis,
        )
        if truck:
            meta["matrix"] = {k: v["resources"] for k, v in meta["cases"].items()}
    rows = []
    reports = {}
    costs = []
    cases = _CASES[region]
    with (
        DayCache(days) as originals,
        Preflight(
            area,
            days,
            "validation",
            purpose,
            batch_id,
            lead_minutes=2,
            historical="opening_mode" in reg,
        ) as audit,
    ):
        audit.report["date_split"] = split.identity()
        audit.policy(spec["inputs"]["days"], [seed])
        from .supervised import truck_forecast, truck_model_source

        with archive_batch(), ExitStack() as stack:
            source = None
            if truck and joint.predictor_version.startswith("model-c:"):
                from ai_backend.training.model_catalog import list_model_runs

                selected = joint.predictor_version.removeprefix("model-c:")
                progress("T 학습에 사용한 모델 C와 검증 월 피처 확인")
                runs, _ = list_model_runs(models_dir, drive, region=region)
                folder = next((r.folder for r in runs if r.identity == selected), None)
                if folder is None:
                    raise ValueError(
                        "T 학습에 사용한 모델 C를 찾지 못했습니다. 동일 판본을 복원하세요."
                    )
                scratch = Path(
                    stack.enter_context(TemporaryDirectory(prefix="rl-t-validation-"))
                )
                source = truck_model_source(
                    folder,
                    selected,
                    drive,
                    area,
                    days,
                    purpose,
                    audit,
                    scratch,
                    label="T 검증일",
                    expected_period_sha256=joint.model_period_sha256,
                )
                meta["forecast"] = {
                    "version": joint.predictor_version,
                    "model": selected,
                    "algorithm": source.metadata["algorithm"],
                    "model_period_mode": "retrospective-targets-v1",
                    "model_period_sha256": source.metadata["model_period_sha256"],
                    "months": source.months,
                }
            for day in days:
                progress(f"{day} 입력 확인")
                audit.begin(day)
                forecast = truck_forecast(
                    source,
                    inputs,
                    drive,
                    region,
                    day,
                    "validation",
                    split=split,
                    history=model.width == 28,
                )
                data = audit.load_day(inputs, drive, day, area.directory("cache"))
                if split.calendar:
                    item = data.capacity_evidence
                    month = day.strftime("%Y-%m")
                    if item is not None:
                        if (
                            item["plan"] != operating_basis
                            or item["month"] != month
                            or months.setdefault(month, item) != item
                        ):
                            raise ValueError(
                                "학습과 비교의 월별 기준판 또는 K가 다릅니다."
                            )
                        meta.setdefault("capacity_months", {})[month] = item
                    elif months:
                        raise ValueError("비교 월별 K 근거가 없습니다.")
                audit.inspect(data, selected=forecast)
                originals.add(day, data, forecast)
        if episode_days is not None:
            seoul_episodes.evaluate(
                episode_days,
                drive,
                area,
                originals,
                experiment,
                dispatch,
                model,
                joint.variants() if truck else {},
                {**meta, "split": split.identity()},
                spec["holidays"],
                progress,
                comparison,
            )
            audit.published = True
            return batch_id
        if truck is not None or split.calendar:
            rows, fixed = _matrix(
                originals,
                drive,
                area,
                days,
                experiment,
                model,
                joint.variants() if truck else {},
                meta,
                progress,
                dispatch=dispatch,
                comparison=comparison,
            )
            batch = {
                **({"campaign": comparison.report()} if comparison else {}),
                **meta,
                "schema": MATRIX_SCHEMA if truck else BATCH_SCHEMA,
                "batch_id": batch_id,
                "fixed": fixed,
                "split": split.identity(),
                "criteria": asdict(criteria),
                "rows": rows,
            }
            summary = (
                tashu.results(batch, batch_days(batch))
                if split.calendar
                else _matrix_results(batch)
            )
            _save(area, {**batch, **summary})
            audit.published = True
            return batch_id
        baseline = None
        for condition, (supply, delay, stock) in cases.items():
            if condition != "baseline" and not stress:
                continue
            with DayCache(days) as cache:
                prepared = IndependentDays(
                    drive,
                    area,
                    days,
                    purpose,
                    cache,
                    experiment,
                    supply=supply,
                    delay=delay,
                    resources=resources,
                    dispatch=dispatch,
                    daily_budget=daily_budget,
                    date_split=split,
                )
                if set(spec["holidays"]) != {d.isoformat() for d in prepared.holidays}:
                    raise ValueError("공휴일 판본이 달라졌습니다.")
                for day in days:
                    data, forecast = originals.get(day)
                    prepared.add(day, _stock(data, stock), forecast)
                frozen = _fixed(prepared)
                if baseline is None:
                    baseline = frozen
                elif frozen != baseline:
                    raise ValueError(
                        "민감도 검증 중 월 예산표·센터 설정이 변경됐습니다."
                    )
                case_rows = _case(
                    prepared,
                    days,
                    seed,
                    condition,
                    model,
                    {**meta, "condition": condition},
                    progress,
                    comparison,
                )
                report = aggregate_days(
                    case_rows,
                    expected=expected,
                    policies=POLICIES if condition == "baseline" else POLICIES[1:],
                    criteria=criteria,
                )
                reports[condition] = report
                costs.extend(
                    _costs(
                        case_rows,
                        expected,
                        region,
                        condition,
                        report["judgment"]["verdict"],
                    )
                )
                rows.extend(case_rows)
        if resources is not None:
            for item in costs:
                item.update(
                    staffing_percent=resources.staffing_percent,
                    response_multiplier=resources.response_multiplier,
                )
        result = {
            **meta,
            "schema": RESOURCE_SCHEMA if resources is not None else BATCH_SCHEMA,
            "batch_id": batch_id,
            "fixed": baseline,
            **({"campaign": comparison.report()} if comparison else {}),
            "split": split.identity(),
            "criteria": asdict(criteria),
            "rows": rows,
            "reports": reports,
            "costs": costs,
            "sensitivity": compare_sensitivity(region, rows),
        }
        _save(area, result)
        audit.published = True
    return batch_id


def _matrix_results(batch):
    """저장·다시 열기 모두 같은 집계 경로를 이용한다."""
    region = batch["region"]
    expected = [(d.isoformat(), batch["seed"]) for d in batch_days(batch)]
    criteria = Criteria(**batch["criteria"])
    reports = {}
    costs = []
    rows = batch["rows"]
    if (
        {r["condition"] for r in rows} != set(batch["matrix"])
        or len({r["replay_id"] for r in rows}) != len(rows)
        or ResourceScenario(region).comparison_label(bool(batch.get("calendar")))
        not in batch["matrix"]
    ):
        raise ValueError("기준 편성·정책별 재생 기록을 확인하세요.")
    legacy = batch.get("schema") in _OLD_MATRICES
    target = ResourceScenario.restore(
        region, list(batch["matrix"].values())[-1], legacy=legacy
    )
    requested = {
        s.comparison_label(bool(batch.get("calendar"))): asdict(s)
        for s in comparison_scenarios(
            target, batch["sweep"], operating=bool(batch.get("calendar"))
        )
    }
    if legacy:
        for config in requested.values():
            config.pop("behavior")
    if batch["matrix"] != requested:
        raise ValueError("요청한 일괄 검증 조건이 누락되거나 섞였습니다.")
    for label, settings in batch["matrix"].items():
        if (
            ResourceScenario.restore(region, settings, legacy=legacy).comparison_label(
                bool(batch.get("calendar"))
            )
            != label
        ):
            raise ValueError("편성 조건과 표시 이름이 다릅니다.")
        group = [row for row in rows if row["condition"] == label]
        reports[label] = aggregate_days(
            group, expected=expected, policies=MATRIX_POLICIES, criteria=criteria
        )
        for row in group:
            expected_model = (
                batch["truck_model"]["run_id"]
                if row["policy"].startswith("T")
                else batch["model_id"]
                if row["policy"] == "E0-A"
                else None
            )
            if row["region"] != region or row["model_id"] != expected_model:
                raise ValueError("정책의 모델 또는 지역이 다릅니다.")
        costs.extend(_costs(group, expected, region, label, "진단 전용", PAIRS))
    return {
        "reports": reports,
        "costs": costs,
        "analysis": analyze(batch, reports, criteria, expected),
    }
