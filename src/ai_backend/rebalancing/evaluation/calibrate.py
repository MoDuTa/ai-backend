"""독립형 운영량 허용선 산출. 검증일과 시험일은 입력으로 받지 않는다."""

import argparse
import json
from calendar import monthrange
from dataclasses import asdict
from decimal import Decimal
from hashlib import sha256
from math import isfinite
from pathlib import Path

from ai_backend.simulation.archive_batch import archive_batch

from ..date_split import DateRole
from ..date_split_sharing import verify_registered_split
from ..day_cache import DayCache
from ..engine.budget import _encoded, _publish_once
from ..engine.operating import TashuDay, capacity_basis
from ..experiment_settings import Experiment
from ..fieldops.routing_settings import TASHU_DISPATCH
from ..fieldops.supply import verify_tashu_routes
from ..independent_run import IndependentDays, diagnostic_days
from ..regions import average_for_split, get_region, parse_tashu_capacities
from ..resource_scenario import TashuResources
from .holdout import record_usage
from .independent_preflight import _baseline, _check_inputs, _check_saved_row
from .p68 import Criteria
from .preflight import Preflight

SEED = 42


def selected(split):
    candidates = split.dates(DateRole.TRAIN)
    if split.calendar:
        from .periods import operating_conflicts

        excluded = operating_conflicts(split, candidates, DateRole.TRAIN)
        candidates = tuple(day for day in candidates if day not in excluded)
    days = diagnostic_days(candidates)
    split.require_training_days(days)
    if len(days) != 14 or len({day.weekday() < 5 for day in days}) != 2:
        raise ValueError("평일·주말을 포함한 학습일 14일이 필요합니다.")
    return days


def budget_evidence(day, budget, *, seoul_u2=False):
    """독립일의 가정과 원장 결과를 검산한다. 공유 판정표 v1의 형식은 보존한다."""
    limit = budget["limit"]
    spent = limit * (day.day - 1) // monthrange(day.year, day.month)[1]
    operating = budget.get("period") == "operating-day-v1"
    if seoul_u2 or operating:
        spent -= spent % 100
    opening = budget["opening_remaining"]
    if operating:
        if (
            budget["calendar_days"][0]["date"] != day.isoformat()
            or budget["midnight_spent"] != spent
            or not 0 <= opening <= limit - spent
        ):
            raise ValueError("대전 U2 자정·01시 기초 잔액이 다릅니다.")
    elif opening != limit - spent:
        raise ValueError(f"{day} 경과일 비례 기초 잔액과 다릅니다.")
    return {
        "opening_mode": "tashu-u2-01h"
        if operating
        else ("elapsed_days_100" if seoul_u2 else "elapsed_days"),
        **(
            {
                "midnight_remaining": limit - spent,
                "preparation_spent": limit - spent - opening,
            }
            if operating
            else {}
        ),
        "limit": limit,
        "opening_remaining": budget["opening_remaining"],
        "closing_remaining": budget["closing_remaining"],
        "below_100_at_close": budget["closing_remaining"] < 100,
        "offer_unavailable_at": budget["offer_unavailable_at"],
        "exhausted_at": budget["exhausted_at"],
    }


def basis(signature):
    return {
        "capacity_sha256": capacity_basis(signature),
        "conflict": signature["operating_day"]["conflict"],
        "roster": signature["routes"]["schedule"]["roster"],
        "dispatch": "T08/R1/fixed",
    }


def measure_day(
    drive,
    region,
    day,
    *,
    split_version="v001",
    capacities=None,
    roster="TRK-02",
    conflict="I00",
):
    area = get_region(region)
    split = verify_registered_split(drive, region, split_version)
    if day not in selected(split):
        raise ValueError("사전 선정한 기준일이 아닙니다.")
    if split.calendar:
        from .periods import check_operating_dates

        check_operating_dates(split, [day], DateRole.TRAIN)
    inputs = area.inputs()
    if split.calendar:
        if roster not in ("TRK-01", "TRK-02"):
            raise ValueError("선정 편성만 보정할 수 있습니다.")
        inputs = inputs.for_operating_day(split, capacities)
    elif capacities is not None or roster != "TRK-02" or conflict != "I00":
        raise ValueError("대전 운영일 보정 전용 조건입니다.")
    with (
        DayCache([day]) as store,
        Preflight(
            area,
            [day],
            "training",
            "main",
            "criteria-c-v1",
            lead_minutes=2,
            historical=True,
        ) as audit,
    ):
        audit.report["date_split"] = split.identity()
        audit.policy([day.isoformat()], [SEED])
        audit.begin(day)
        record_usage(split.usage_days(day), "training", region)
        prepared = IndependentDays(
            drive,
            area,
            [day],
            "main",
            store,
            Experiment(lead_minutes=2),
            date_split=split,
            dispatch=TASHU_DISPATCH if split.calendar else None,
            resources=TashuResources(region, tashu_roster=roster)
            if split.calendar
            else None,
        )
        forecast = average_for_split(inputs, split, drive, day)
        raw = audit.load_day(inputs, drive, day, area.directory("cache"))
        audit.inspect(raw, selected=forecast)
        prepared.add(day, raw, forecast)
        engine = (
            prepared.build(
                day, SEED, "C", operating=TashuDay(str(day), "C", conflict=conflict)
            )[0]
            if split.calendar
            else prepared.engine(day, SEED, "C")
        )
        signature = engine.input_signature(include_opening_evidence=True)
        _check_inputs(signature, region, day, SEED, True, historical=True)
        if split.calendar:
            verify_tashu_routes(signature["routes"], str(day), calibration=True)
        identity = {
            "version": "criteria-c-v1",
            "region": region,
            "date": str(day),
            "seed": SEED,
            "split": split.identity(),
            "input_sha256": sha256(_encoded(signature)).hexdigest(),
            **({"basis": basis(signature)} if split.calendar else {}),
            **(
                {"capacity_evidence": signature["capacity_evidence"]}
                if "capacity_evidence" in signature
                else {}
            ),
        }
        suffix = "seoul-u2-v1" if region == "seoul" else "v1"
        if split.calendar:
            suffix = split.version
        folder = area.directory("preflight") / f"criteria-c-{suffix}"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{day}.json"
        if path.exists():
            saved = json.loads(path.read_bytes())
            if (
                saved["identity"] != identity
                or saved["sha256"] != sha256(_encoded(saved["row"])).hexdigest()
            ):
                raise ValueError(f"다른 입력 또는 손상된 기준선: {path}")
            row = saved["row"]
        else:
            print(region, day, "144회 모의 실행 시작", flush=True)
            row = _baseline(engine, "C")
        _check_saved_row(row, signature)
        evidence = budget_evidence(day, row["budget"], seoul_u2=region == "seoul")
        _publish_once(
            path,
            _encoded(
                {
                    "identity": identity,
                    "row": row,
                    "sha256": sha256(_encoded(row)).hexdigest(),
                }
            ),
            label="기준선",
        )
        audit_dir = folder.parent / f"criteria-c-budget-{suffix}"
        audit_dir.mkdir(exist_ok=True)
        _publish_once(
            audit_dir / path.name,
            _encoded({"identity": identity, "budget": evidence}),
            label="규칙 C 예산 근거",
        )
        print(
            region,
            day,
            row["terms"]["approved_points"],
            row["terms"]["distance_km"],
            flush=True,
        )
        return identity, row


def summarize(split, samples):
    """두 상한은 따로 계산한다. 같은 날에 두 최댓값이 나올 필요는 없다."""
    days = selected(split)
    if len(samples) != len(days):
        raise ValueError("14일 전체를 검산한 뒤 등록하세요.")
    rows = []
    for day, (identity, result) in zip(days, samples, strict=True):
        if (
            identity["date"] != str(day)
            or identity["region"] != split.region
            or identity["split"] != split.identity()
            or identity["seed"] != SEED
            or identity["version"] != "criteria-c-v1"
        ):
            raise ValueError("다른 날짜·지역·판본·시드의 진단 결과입니다.")
        rows.append(
            {
                "day": str(day),
                "input_sha256": identity["input_sha256"],
                "approved_points": result["terms"]["approved_points"],
                **({"basis": identity["basis"]} if split.calendar else {}),
                **(
                    {"capacity_evidence": identity["capacity_evidence"]}
                    if "capacity_evidence" in identity
                    else {}
                ),
                "distance_km": result["terms"]["distance_km"],
                "budget_exhausted": result["budget"]["exhausted_at"] is not None,
                "rental_attempts": result["first_rental"]["attempts"],
            }
        )
    return {
        "version": "criteria-c-v1",
        "policy": "C",
        "seed": SEED,
        "split": split.identity(),
        "days": rows,
        "criteria": _limits(rows, split.calendar),
    }


def _limits(rows, calendar):
    if calendar:
        setting = rows[0].get("basis", {})
        months = {}
        if any("capacity_evidence" in row for row in rows):
            for row in rows:
                item = row.get("capacity_evidence")
                month = row["day"][:7]
                if (
                    not item
                    or item["month"] != month
                    or item["plan"] != setting["capacity_sha256"]
                    or months.setdefault(month, item) != item
                ):
                    raise ValueError("보정 월의 기준판 또는 K가 다릅니다.")
        if (
            setting.get("roster") not in ("TRK-01", "TRK-02")
            or setting.get("conflict") not in ("I00", "I02")
            or setting.get("dispatch") != "T08/R1/fixed"
            or len(setting.get("capacity_sha256", "")) != 64
            or any(
                r.get("basis") != setting
                or not r["input_sha256"]
                or type(r["approved_points"]) is not int
                or r["approved_points"] < 0
                or not isfinite(r["distance_km"])
                or r["distance_km"] < 0
                or type(r["rental_attempts"]) is not int
                or r["rental_attempts"] < 0
                for r in rows
            )
        ):
            raise ValueError("선정된 대전 K·충돌·편성·배차와 보정 실적을 확인하세요.")
    points = max(r["approved_points"] for r in rows)
    km = max(r["distance_km"] for r in rows)
    if points <= 0 or km <= 0 or sum(r["rental_attempts"] for r in rows) < 1000:
        raise ValueError("규칙 C 표본·실제 승인·차량 주행 기록이 부족합니다.")
    criteria = Criteria(
        min_count=1000,
        min_coverage=0.8,
        min_data_coverage=0.9,
        min_application_rate=0.8,
        max_extra_seconds=10,
        max_center_pp=1,
        max_points_per_day=(points * 11) // 10,
        max_km_per_day=float(Decimal(str(km)) * Decimal("1.10")),
    )
    return asdict(criteria)


def check_report(split, report):
    if (
        report["split"] != split.identity()
        or report["version"] != "criteria-c-v1"
        or report["policy"] != "C"
        or report["seed"] != SEED
        or [r["day"] for r in report["days"]] != [str(d) for d in selected(split)]
    ):
        raise ValueError("지역 날짜표·보정일 또는 시드가 변경되었습니다.")
    if split.calendar and report["criteria"] != _limits(report["days"], True):
        raise ValueError("대전 14일 실적과 보정 상한이 다릅니다.")


def publish(drive, region, report, *, split_version="v001"):
    split = verify_registered_split(drive, region, split_version)
    check_report(split, report)
    folder = drive / "config" / "rebalancing" / region
    if split.calendar:
        folder /= split.version
    # 계산 근거를 먼저 보존하고, 학습에서 읽는 기준표를 마지막에 게시한다.
    files = [
        (folder / "criteria-c-v1.json", _encoded(report)),
        (folder / "criteria.json", _encoded(report["criteria"])),
    ]
    for path, data in files:
        if not path.resolve().is_relative_to(drive.resolve()) or path.is_symlink():
            raise ValueError("공유 Drive 기준표 저장 경로를 확인하세요.")
        if path.exists() and path.read_bytes() != data:
            raise ValueError(f"기존 기준표와 다릅니다: {path.name}")
    folder.mkdir(parents=True, exist_ok=True)
    for path, data in files:
        _publish_once(path, data, label="판정표")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path, required=True)
    parser.add_argument("--region", choices=("seoul", "daejeon"), required=True)
    parser.add_argument("--split-version", default="v001")
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--capacities", type=Path, help="선정된 대전 지점별 K JSON")
    parser.add_argument("--roster", choices=("TRK-01", "TRK-02"), default="TRK-02")
    parser.add_argument("--conflict", choices=("I00", "I02"), default="I00")
    args = parser.parse_args()
    split = verify_registered_split(args.drive, args.region, args.split_version)
    capacities = (
        parse_tashu_capacities(args.capacities.read_text(encoding="utf-8-sig"))
        if args.capacities
        else None
    )
    with archive_batch():
        samples = [
            measure_day(
                args.drive,
                args.region,
                day,
                split_version=split.version,
                capacities=capacities,
                roster=args.roster,
                conflict=args.conflict,
            )
            for day in selected(split)
        ]
    report = summarize(split, samples)
    print(json.dumps(report["criteria"], ensure_ascii=False))
    if args.publish:
        publish(args.drive, args.region, report, split_version=split.version)
        print("판정표와 근거 등록 확인", args.region)


if __name__ == "__main__":
    main()
