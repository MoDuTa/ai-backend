"""선택한 지역의 같은 하루를 같은 초기 재고로 두 번 실행하고 비용과 적용률을 측정한다."""

import argparse
import json
import os
import sys
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from time import perf_counter

from .engine import ReturnLimit
from .engine.mileage import DEFAULT_MONTHLY_BUDGET, experiment_limits
from .evaluation.day import STEPS, ratio, run_day, score_hourly
from .evaluation.dispatch import (
    TRUCK_CAPACITY,
    VISIT_DELAY,
    MockDispatcher,
    mock_network,
)
from .evaluation.holdout import record_usage
from .regions import SEOUL, get_region


def _peak_bytes() -> int:
    """실행 프로세스 전체의 최대 상주 메모리. 순간 표본의 최대값과 구분한다."""
    if sys.platform == "win32":
        import psutil

        memory = psutil.Process().memory_info()
        return memory.peak_rss if hasattr(memory, "peak_rss") else memory.peak_wset

    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def benchmark(
    drive: Path,
    day: date,
    cache: Path,
    mock_centers: int | None = None,
    *,
    with_routing: bool = False,
    region: str = SEOUL,
) -> dict:
    area = get_region(region)
    adapter = area.inputs()
    if adapter.load_hourly is None:
        raise ValueError("이 지역의 정각 실측 평가를 지원하지 않습니다.")
    if mock_centers is None:
        mock_centers = area.centers
    if mock_centers < 1:
        raise ValueError("모의 센터가 한 곳 이상 필요합니다.")
    record_usage([day], "benchmark", area.id)
    begin = perf_counter()
    empty = not cache.exists() or not any(cache.iterdir())
    _log(f"{day} {area.label} 하루 입력 로드 중")
    first = adapter.load_day(drive, day, cache)
    first_seconds = perf_counter() - begin
    summary = first.summary()
    del first
    _log("같은 운행 캐시로 재로드 중")
    before = perf_counter()
    inputs = adapter.load_day(drive, day, cache)
    reload_seconds = perf_counter() - before
    if summary != inputs.summary():
        raise ValueError("다시 읽은 하루 입력의 집계가 다릅니다.")
    operating = summary["assumed_operating"]
    if not operating:
        raise ValueError("운영 대여소가 없습니다.")
    excluded = sum(inputs.excluded.values())
    summary = {
        **summary,
        "missing_inventory_rate": ratio(operating - summary["initialized"], operating),
        "excluded_trip_rate": ratio(
            excluded, len(inputs.trips) + len(inputs.carry_in) + excluded
        ),
    }
    before = perf_counter()
    average = adapter.load_average(drive, day)
    profile_seconds = perf_counter() - before
    synthetic = mock_network(inputs.initial, inputs.locations, mock_centers)
    scenarios = {}
    for name, data in (
        ("no_truck", inputs),
        ("mock_dispatch", replace(inputs, initial=synthetic)),
    ):
        mock = name == "mock_dispatch"
        _log(f"{name} 준비 중")
        before = perf_counter()
        engine = data.engine(
            predictor=average, dispatcher=MockDispatcher(synthetic) if mock else None
        )
        setup_seconds = perf_counter() - before
        result = run_day(
            engine,
            mock=mock,
            progress=lambda step, label=name: _log(f"{label} {step}/{STEPS}"),
        )
        scenarios[name] = {"setup_seconds": setup_seconds, **result}
        del engine
    if with_routing:
        from .evaluation.fleet import routed_day

        scenarios["ortools"] = routed_day(
            replace(inputs, initial=synthetic), average, _log
        )
    _log("정각 실측 공통 표본 평가 중")
    hourly = adapter.load_hourly(drive, day)
    score = score_hourly(inputs.initial, average, hourly)
    return {
        "region": region,
        "inputs": summary,
        "predictor": "historical_average",
        "predictor_version": adapter.average_version,
        "mock_assumptions": {
            "synthetic": True,
            "partition": "longitude",
            "trucks_per_center": 1,
            "capacity": TRUCK_CAPACITY,
            "initial_load": 0,
            "visit_delay_minutes": VISIT_DELAY // timedelta(minutes=1),
        },
        "cost": {
            "cache_initially_empty": empty,
            "first_load_seconds": first_seconds,
            "cached_load_seconds": reload_seconds,
            "profile_seconds": profile_seconds,
            "total_seconds": perf_counter() - begin,
            "process_peak_bytes": _peak_bytes(),
        },
        "scenarios": scenarios,
        "hourly_60m": score,
    }


def compare_return_limits(
    drive: Path, day: date, cache: Path, *, region: str = SEOUL
) -> dict:
    """모든 조건에 같은 자정 재고와 운행을 쓰고 시민 반납 상한만 바꾼다."""
    area = get_region(region)
    record_usage([day], "compare-return-limits", area.id)
    data = area.inputs().load_day(drive, day, cache)
    scenarios = {}
    for limit in ReturnLimit:
        _log(f"{area.label} {day} 시민 반납 상한 {limit.value} · 트럭·마일리지 없음")
        engine = replace(data, return_limit=limit).engine()
        result = run_day(engine, mock=False)
        if result["balance_error"]:
            raise RuntimeError("반납 상한 비교 중 자전거 수량이 일치하지 않습니다.")
        scenarios[limit.value] = result
        del engine
    return {
        "region": region,
        "inputs": data.summary(),
        "scenarios": scenarios,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--drive-root", type=Path, default=os.getenv("MODUTA_DRIVE_ROOT")
    )
    parser.add_argument("--date", type=date.fromisoformat, required=True)
    parser.add_argument("--region", default=SEOUL)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--mock-centers", type=int)
    parser.add_argument(
        "--budget", type=int, help="--compare-policies의 도시 월 예산(P), 기본 900000"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--compare-return-limits",
        action="store_true",
        help="트럭과 마일리지 없이 시민 반납 상한을 바꿔 같은 하루를 비교합니다.",
    )
    mode.add_argument(
        "--compare-policies",
        action="store_true",
        help="같은 합성 센터와 과거 평균으로 A·B·C를 비교합니다. B·C는 OR-Tools를 사용합니다.",
    )
    mode.add_argument(
        "--ortools",
        action="store_true",
        help="같은 합성 권역에서 차량 이동·상하차까지 추가 실행",
    )
    parser.add_argument(
        "--output", type=Path, help="새 JSON 파일 경로. 생략하면 표준 출력"
    )
    args = parser.parse_args()
    if args.budget is not None and (not args.compare_policies or args.budget < 0):
        parser.error("--budget은 --compare-policies와 함께 0 이상으로 지정하세요.")
    if not args.drive_root:
        parser.error("--drive-root 또는 MODUTA_DRIVE_ROOT가 필요합니다.")
    if args.output and args.output.exists():
        parser.error("보고서가 이미 있습니다. 새 파일 이름을 지정하세요.")
    try:
        area = get_region(args.region)
    except ValueError as exc:
        parser.error(str(exc))
    cache = args.cache_dir or area.directory("cache")
    centers = area.centers if args.mock_centers is None else args.mock_centers
    if args.compare_return_limits:
        report = compare_return_limits(
            args.drive_root, args.date, cache, region=area.id
        )
    elif args.compare_policies:
        from .evaluation.fleet import compare_policies

        adapter = area.inputs()
        record_usage([args.date], "compare-policies", area.id)
        report = compare_policies(
            adapter.load_day(args.drive_root, args.date, cache),
            adapter.load_average(args.drive_root, args.date),
            centers=centers,
            limits=experiment_limits(
                DEFAULT_MONTHLY_BUDGET if args.budget is None else args.budget
            ),
            log=_log,
        )
        report["region"] = area.id
        report["predictor_version"] = adapter.average_version
    else:
        report = benchmark(
            args.drive_root,
            args.date,
            cache,
            centers,
            region=area.id,
            with_routing=args.ortools,
        )
    content = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as output:
            print(content, file=output)
        _log(f"보고서 저장 완료 {args.output}")
    else:
        print(content)


if __name__ == "__main__":
    main()
