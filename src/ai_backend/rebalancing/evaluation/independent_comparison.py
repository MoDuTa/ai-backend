"""E0-A 검증일은 두 주다. 주마다 원장을 열고 정책별 실제 미결 운행만 넘긴다."""

import gzip
import json
import re
from dataclasses import asdict, replace
from datetime import date, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import ortools

from ai_backend.features.publish_directory import publish_directory
from ai_backend.simulation.archive_batch import archive_batch

from ..date_split import DateRole
from ..date_split_sharing import verify_registered_split
from ..day_cache import DayCache
from ..engine.budget import KST
from ..experiment_settings import Experiment
from ..fieldops.dispatch_checkpoint import (
    dispatch_record,
    evaluation_dispatch,
    recorded_dispatch,
)
from ..independent_run import IndependentDays, preregistration
from ..regions import SEOUL, get_region
from ..resource_scenario import RESOURCE_SCHEMA, ResourceScenario
from ..version import code_hash, execution_version
from .day import run_day
from .economics import CostDay, compare_costs, costs_csv
from .holdout import check_unused, record_usage
from .independent_metrics import (
    BATCH_SCHEMA,
    SampleCollector,
    aggregate_days,
    common_day,
    settlement_status,
    weekly_boundaries_match,
)
from .independent_overlap import _CASES, OverlapDiagnostic, compare_sensitivity
from .independent_preflight import load_independent_preflight
from .p68 import Criteria
from .preflight import Preflight
from .recording import Recorder, checksum, encode, publish, read_manifest, root

POLICIES = ("B", "C", "E0-A")
STARTS = {
    SEOUL: (date(2025, 1, 13), date(2025, 9, 4)),
    "daejeon": (date(2026, 1, 12), date(2026, 8, 8)),
}


def validation_days(region):
    return tuple(
        start + timedelta(days=i) for start in STARTS[region] for i in range(7)
    )


def _digest(data):
    return sha256(
        json.dumps(data, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _common(signature, previous_hash):
    # 첫날 원장은 동일해야 한다. 이후는 각각의 실제 거래에 따른 차이를 허용한다.
    if previous_hash:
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


def _costs(rows, expected, region, condition, verdict):
    if not weekly_boundaries_match(rows, expected):
        return []
    statuses = {settlement_status(r) for r in rows}
    if "금액 미정산" in statuses:
        return []
    provisional = "운행 미결" in statuses
    records = {name: [] for name in POLICIES}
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
            service_result=verdict if name == "C" else "무지급 대비 참고",
        )
    ]
    for row in results:
        row["provisional"] = provisional
        if provisional:
            row.update(cost_result="참고용 · 운행 미결", service_result="보류")
    return results


def _play(prepared, day, seed, name, model, carry, meta, terminal, progress):
    engine, fleet, data = prepared.build(
        day, seed, name, model=model, carry=carry[:3] if carry else None
    )
    signature = engine.input_signature()
    if (
        dispatch_record({day.isoformat(): signature}, prepared.dispatch)
        != meta["dispatch"]
    ):
        raise ValueError(f"{day} {name}의 실제 배차 조건이 학습 기록과 다릅니다.")
    collector = SampleCollector(
        engine, signature=signature, originals=carry[3] if carry else None
    )
    overlap = OverlapDiagnostic(engine)
    key = uuid4().hex
    kind = {"B": "none", "C": "rule", "E0-A": "E0-A"}[name]
    execution = execution_version(
        prepared.area.id, prepared.purpose, meta["forecast"]["version"], kind
    )
    policy = {"kind": kind, "execution": execution}
    if name == "E0-A":
        policy.update(
            run_id=meta["model_id"],
            steps=meta["model_steps"],
            checksum=meta["policy_sha256"],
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

            def step(result):
                collector.on_step(result)
                overlap.on_step(result)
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
        report.update(
            scenario=name,
            shifts=fleet.shift_report(),
            overlap=overlap.summary(),
            dispatch_rounds=dict(fleet.dispatch_rounds),
        )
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
        if not engine.budget or initial - engine.budget.remaining != paid:
            raise ValueError("정산 포함 승인액이 월 원장과 다릅니다.")
        if carry and initial != engine.budget.limit - carry[0].city_spent:
            raise ValueError("전날 마감 잔액과 오늘 시작 잔액이 다릅니다.")
        sample = collector.finish(report, day=day.isoformat(), seed=seed, policy=name)
        meta["dispatch_rounds"] = report["dispatch_rounds"]
        publish(stage, meta, report)
    next_carry = None
    if not terminal:
        walks, rides = engine.walk_opening, tuple(engine.in_transit.values())
        next_carry = (state, walks, rides, collector.next_originals(rides, walks))
    return (
        sample,
        next_carry,
        signature,
        {
            "replay_id": key,
            "source_hash": meta["files"]["report.json"],
            "model_id": meta["model_id"] if name == "E0-A" else None,
            "overlap": report["overlap"],
            **_budget_evidence(report),
            "dispatch_rounds": report["dispatch_rounds"],
        },
    )


def _budget_evidence(report):
    mileage = report["mileage"]
    budget = mileage["budget"]
    potential = mileage["episode_potential_points"]
    approved = mileage["episode_approved_points"]
    if not 0 <= approved <= potential or approved > budget["opening_remaining"]:
        raise ValueError("정산 포함 잠재 지급액·승인액과 시작 잔액을 확인하세요.")
    return {
        "potential_points": potential,
        "opening_remaining": budget["opening_remaining"],
        "remaining_after_settlement": budget["opening_remaining"] - approved,
        "exhausted_at": budget["exhausted_at"],
    }


def _case(prepared, days, seed, condition, model, meta, progress):
    supply, delay, stock = _CASES[prepared.area.id][condition]
    names = POLICIES if condition == "baseline" else POLICIES[1:]
    rows = []
    carry = {}
    previous = None
    for index, day in enumerate(days):
        terminal = index + 1 == len(days) or days[index + 1] != day + timedelta(days=1)
        if not carry:
            previous = None
        items = {}
        samples = []
        common = None
        for name in names:

            def tick(n, day=day, name=name):
                progress(f"{condition} · {day} · {name} · {n}/144")

            tick(0)
            sample, following, signature, extra = _play(
                prepared,
                day,
                seed,
                name,
                model,
                carry.get(name),
                {**meta, "previous_hash": previous},
                terminal,
                tick,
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
            items[name] = extra
            samples.append(sample)
            carry[name] = following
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
        previous = common
        if terminal:
            carry.clear()
    return rows


def _root(area):
    return area.directory("experiments") / "independent"


def _save(area, report):
    folder = _root(area)
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder, prefix=".pending-") as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        (stage / "summary.json").write_text(encode(report), encoding="utf8")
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
    if (
        batch["batch_id"] != key
        or batch["region"] != region
        or batch["schema"]
        not in (1, 2, 3, 4, 5, 6, 7, 8, 9, "resource-v1", BATCH_SCHEMA, RESOURCE_SCHEMA)
    ):
        raise ValueError("비교표 지역·ID·판본이 다릅니다.")
    if (batch["schema"] in ("resource-v1", RESOURCE_SCHEMA)) != ("resources" in batch):
        raise ValueError("운영 자원 진단 판본과 설정이 일치하지 않습니다.")
    if batch["schema"] in (BATCH_SCHEMA, RESOURCE_SCHEMA):
        dispatch = recorded_dispatch(batch.get("dispatch"))
        if batch["minutes"] != dispatch.cadence.minutes:
            raise ValueError("비교표의 배차 주기가 저장된 설정과 다릅니다.")
    elif "dispatch" in batch and (
        batch["schema"] not in (9, "resource-v1") or "preset" not in batch["dispatch"]
    ):
        raise ValueError("구판 비교표에 새 배차 설정이 섞였습니다.")
    resources = (
        ResourceScenario.restore(region, batch["resources"])
        if "resources" in batch
        else None
    )
    if verify:
        if batch["costs"]:
            csv_path = folder / "costs.csv"
            if csv_path.resolve() != csv_path or csv_path.read_bytes() != costs_csv(
                batch["costs"]
            ).encode("utf-8-sig"):
                raise ValueError("비용 CSV와 비교표가 다릅니다.")
        for row in batch["rows"]:
            record = read_manifest(row["replay_id"], region)
            if record.get("dispatch") != batch.get("dispatch") or (
                batch["schema"] in (BATCH_SCHEMA, RESOURCE_SCHEMA)
                and (
                    not isinstance(row.get("dispatch_rounds"), dict)
                    or row["dispatch_rounds"] != record.get("dispatch_rounds")
                )
            ):
                raise ValueError("지도 기록과 비교표의 배차 설정이 다릅니다.")
            if record.get("resources") != batch.get("resources") or (
                resources is not None
                and (
                    row["condition"] != "baseline"
                    or resources.verify(row["day"], record["signature"])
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
                or record["files"]["report.json"] != row["source_hash"]
                or checksum(replay_dir / "report.json") != row["source_hash"]
                or checksum(replay_dir / "timeline.jsonl.gz")
                != record["files"]["timeline.jsonl.gz"]
            ):
                raise ValueError("지도 기록과 비교표의 조건이 다릅니다.")
            if batch["schema"] in (9, BATCH_SCHEMA):
                report = json.loads((replay_dir / "report.json").read_bytes())
                if row["approved_points"] != report["mileage"][
                    "episode_approved_points"
                ] or any(row.get(k) != v for k, v in _budget_evidence(report).items()):
                    raise ValueError("지도 기록과 비교표의 예산 근거가 다릅니다.")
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
                if settings := batch.get("dispatch"):
                    labels[path.name] += (
                        f" · {settings.get('routing_preset', settings.get('preset')) or '직접 설정'} · {settings['cadence']}"
                    )
                if "resources" in batch:
                    labels[path.name] += (
                        " · 자원 진단 · "
                        + ResourceScenario.restore(region, batch["resources"]).label
                    )
            except (KeyError, TypeError, ValueError, OSError):
                labels[path.name] = f"손상된 기록 · {path.name[:8]}"
    return dict(sorted(labels.items(), key=lambda item: item[1], reverse=True))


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
    progress=lambda message: None,
):
    """검증일을 임의로 교체하지 않는다. 마지막 시험 구간은 열지 않는다."""
    from ..policy_checkpoints import load_recorded_policy

    if resources is not None and (
        not isinstance(resources, ResourceScenario)
        or resources.region != region
        or stress
    ):
        raise ValueError(
            "운영 자원 진단은 같은 지역에서 기존 민감도 검사와 따로 실행하세요."
        )
    area = get_region(region)
    days = validation_days(region)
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
    split.require_days(days, DateRole.VALIDATION)
    training = tuple(date.fromisoformat(k) for k in spec["inputs"]["days"])
    split.require_training_days(training)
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
    if spec["predictor_version"] != inputs.average_version:
        raise ValueError("학습과 검증의 과거 평균 판본이 다릅니다.")
    seed = spec["seed"]
    experiment = Experiment(**spec["experiment"])
    batch_id = uuid4().hex
    expected = [(d.isoformat(), seed) for d in days]
    meta = {
        "schema": 2,
        "phase": "validation",
        "local_only": True,
        "region": region,
        "purpose": purpose,
        "independent_batch": batch_id,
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
        "input_version": area.input_version,
        "mapping_version": "regional-supply-v1",
        "assumptions": area.assumptions,
        "code_sha256": code_hash(),
        "preflight_sha256": reg["sha256"],
        **({"opening_mode": reg["opening_mode"]} if "opening_mode" in reg else {}),
    }
    if resources is not None:
        meta["resources"] = asdict(resources)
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
        audit.policy(spec["inputs"]["days"], [seed])
        with archive_batch():
            for day in days:
                progress(f"{day} 입력 확인")
                audit.begin(day)
                record_usage([day], "validation", region)
                forecast = inputs.load_average(drive, day)
                data = audit.load_day(inputs, drive, day, area.directory("cache"))
                audit.inspect(data, selected=forecast)
                originals.add(day, data, forecast)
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
                )
                if set(spec["holidays"]) != {d.isoformat() for d in prepared.holidays}:
                    raise ValueError("공휴일 판본이 달라졌습니다.")
                for day in days:
                    data, forecast = originals.get(day)
                    prepared.add(day, _stock(data, stock), forecast)
                frozen = {
                    "plans": {p.month: p.digest for p in prepared.plans},
                    "assignments": {
                        str(d): {
                            k: v
                            for k, v in plan.signature.items()
                            if k not in ("schedules", "delay_percent", "supply_percent")
                        }
                        for d, plan in prepared.fleets.items()
                    },
                }
                if not frozen["plans"]:
                    raise ValueError("제한 예산 평가에는 월 예산표가 필요합니다.")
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
