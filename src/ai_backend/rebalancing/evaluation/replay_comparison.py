"""같은 지역의 하루 기록 두 건에서 첫 시도·재탐색·운영 비용을 비교한다."""

from collections import Counter, defaultdict
from datetime import date

from ..fieldops.dispatch_checkpoint import comparable_routes
from ..regions import SEOUL, get_region
from .comparison import DIRECTIONS, _rates
from .day import ratio
from .recording import read_replay
from .replay_metrics import SEOUL_COST_PER_KM


def improvement(before, after):
    """낮을수록 좋은 지표의 상대 개선율. 기준이 0이면 정의되지 않는다."""
    if before is None or after is None:
        return None
    return ratio(before - after, before)


def _metrics(counts):
    return {
        **counts,
        **_rates(counts),
        "attempts": sum(counts[k] for k in DIRECTIONS),
        "failures": sum(counts[k + "_failed"] for k in DIRECTIONS),
    }


def aggregate(report, stations, region=SEOUL):
    """지역은 원시 건수를 먼저 합산한다. 0건인 지점과 소속 미확인도 남긴다."""
    city = f"{get_region(region).label} 전체"
    rows = report["station_attempts"]
    if len(rows) != len(stations) or rows.keys() != {s["id"] for s in stations}:
        raise ValueError("기준판과 지점별 시도 기록이 다릅니다.")
    grouped = {
        scope: defaultdict(Counter)
        for scope in ("city", "district", "center", "station")
    }
    for station in stations:
        key = station["id"]
        row = rows[key]
        for scope, name in (
            ("city", city),
            ("district", station["district"]),
            ("center", station["center"]),
            ("station", key),
        ):
            grouped[scope][name or "미확인"].update(row)
    totals = grouped["city"][city]
    for kind in DIRECTIONS:
        first = report["first_" + kind]
        if (totals[kind], totals[kind + "_failed"]) != (
            first["attempts"],
            first["failures"],
        ):
            raise ValueError("전체와 대여소별 첫 시도 합계가 다릅니다.")
    return {
        scope: {key: _metrics(counts) for key, counts in values.items()}
        for scope, values in grouped.items()
    }


def _costs(report, region):
    score = report["reward"]["seoul"]
    result = {
        "distance": score["distance_km"],
        "points": report["mileage"].get(
            "episode_approved_points", report["mileage"]["approved_points"]
        ),
        "detour": score["detour_minutes"],
        "moves": sum(report["citizens"][k]["completed"] for k in DIRECTIONS),
        "above_racks": report.get("return_capacity", {}).get("accepted_above_racks"),
    }
    if region == SEOUL:
        result["operating_krw"] = (
            result["points"] + score["distance_km"] * SEOUL_COST_PER_KM
        )
    return result


def check_replay_inputs(first, second, region=SEOUL, *, strict=False):
    """일별 집계와 지도 비교가 같은 실행 조건 판정을 사용한다."""
    if (
        first.get("schema") != second.get("schema")
        or first.get("purpose") != second.get("purpose")
        or (first.get("phase") == "demo") != (second.get("phase") == "demo")
    ):
        raise ValueError("같은 재생 판본과 실행 용도의 기록만 비교할 수 있습니다.")
    versions = {
        meta["execution"]["observation_schema_version"]
        for meta in (first, second)
        if "observation_schema_version" in meta.get("execution", {})
    }
    tashu = first.get("protocol") == "tashu-comparison-v1"
    if tashu or second.get("protocol") == "tashu-comparison-v1":
        from .independent_comparison import _common
        from .tashu_comparison import schedule

        if (
            region != "daejeon"
            or not first.get("independent_batch")
            or not first.get("calendar")
            or any(
                first.get(k) != second.get(k)
                for k in ("protocol", "calendar", "split", "options", "previous_hash")
            )
        ):
            raise ValueError("대전 정책 비교 판본·이월 상태가 다릅니다.")
        cases = schedule(**first["options"])
        for meta in (first, second):
            if (
                meta.get("cases") != cases
                or meta["scenario"] not in cases[meta["condition"]]["policies"]
                or _common(meta["signature"], meta["previous_hash"])
                != meta["block_input_hash"]
            ):
                raise ValueError("대전 조건표와 재생 입력이 다릅니다.")
    continued = tashu and bool(first.get("previous_hash"))
    if len(versions) > 1 and not tashu:
        raise ValueError("정책의 관측 판본이 다릅니다.")
    independent = bool(
        first.get("independent_batch") or second.get("independent_batch")
    )
    if independent and (
        not first.get("block_input_hash")
        or any(
            first.get(k) != second.get(k)
            for k in ("independent_batch", "condition", "block_input_hash")
        )
    ):
        raise ValueError("같은 독립형 비교 실행·조건·날짜의 기록만 선택하세요.")
    if not independent and first.get("execution", {}).get(
        "environment_version"
    ) != second.get("execution", {}).get("environment_version"):
        raise ValueError("정책의 환경·행동 판본이 다릅니다.")
    # 구판은 당시 저장한 계수를 그대로 비교한다. 새 보상식으로 보충하지 않는다.
    if first.get("experiment", {}) != second.get("experiment", {}):
        raise ValueError("차량 조건과 보상 가중치가 같은 두 기록을 선택하세요.")
    if any(first[k] != second[k] for k in ("day", "seed", "intercept", "budget")):
        raise ValueError("날짜·시민 시드·반응 강도·예산이 같은 기록을 선택하세요.")
    if get_region(region).mileage_only and any(
        first.get(k) != second.get(k)
        for k in ("input_version", "mapping_version", "assumptions", "forecast")
    ):
        raise ValueError("타슈 초기 조건 또는 수요 예측 입력이 다릅니다.")
    sig1, sig2 = first["signature"], second["signature"]
    if sig1.get("settlement_minutes") != sig2.get("settlement_minutes"):
        raise ValueError("종료 정산 시한이 다른 기록입니다.")
    if sig1.get("citizen_response") != sig2.get("citizen_response"):
        raise ValueError("시민 반응 모형이 다른 재생 기록입니다.")
    if not continued and sig1.get("opening_sha256") != sig2.get("opening_sha256"):
        raise ValueError("첫 관측의 기준 재고 또는 전날 거래가 다릅니다.")
    # 반납 상한이 기록되지 않은 이전 실행은 거치대 100%에서 반납을 막았다.
    if sig1.get("return_limit", "100%") != sig2.get("return_limit", "100%"):
        raise ValueError("시민 반납 상한이 다른 기록은 정책 효과를 비교할 수 없습니다.")
    fields = (
        "trips_sha256",
        "carry_in_sha256",
        "external_sha256",
        "returns_sha256",
        "offers_sha256",
        "center_mapping_sha256",
        "inventory",
        "limits",
        "ledger_sha256",
    )
    if (
        independent
        and first.get("previous_hash")
        and first.get("previous_hash") == second.get("previous_hash")
    ):
        # 주중에는 전날 승인과 미결 운행이 달라진다. 주 시작 원장과 당일 고정 입력의 해시는 앞에서 검사했다.
        fields = tuple(
            k for k in fields if k not in ("carry_in_sha256", "ledger_sha256")
        )
    if any(sig1[k] != sig2[k] for k in fields):
        raise ValueError("대여소·초기 재고·수요 또는 지급 조건이 다릅니다.")
    if (
        not continued
        and first["minutes"]
        and second["minutes"]
        and (
            sig1["network_sha256"] != sig2["network_sha256"]
            or comparable_routes(sig1["routes"]) != comparable_routes(sig2["routes"])
        )
    ):
        raise ValueError("초기 네트워크 또는 차량 조건이 다릅니다.")
    warnings = []
    if (
        first["code_sha256"] != second["code_sha256"]
        or first["ortools"] != second["ortools"]
    ):
        warnings.append("계산 코드 판본이 다름")
    if first["forecast"] != second["forecast"]:
        warnings.append("예측기가 다름")
    if strict:
        if warnings:
            raise ValueError(" · ".join(warnings))
        if first["minutes"] != second["minutes"]:
            raise ValueError("배차 주기가 다릅니다.")
    if independent:
        warnings.append(
            "독립형 검증입니다. 지도는 전체 시도, 정책 판정은 공통 요청으로 집계합니다."
        )
    elif any(m["scenario"] != m["preset"] for m in (first, second)):
        warnings.append("사용자 설정 포함")
    if {first["preset"], second["preset"]} == {"E", "F"} and any(
        first["policy"][k] != second["policy"][k]
        for k in ("training_days", "steps", "code_sha256")
    ):
        warnings.append("정책 학습 조건이 다름")
    return warnings


def compare_replays(left, right, region=SEOUL, *, road_cache=None):
    if left == right:
        raise ValueError("서로 다른 두 기록을 선택하세요.")
    a, b = (
        read_replay(key, region, operations=region == SEOUL, comparison=True)
        for key in (left, right)
    )
    first, second = a[0], b[0]
    warnings = check_replay_inputs(first, second, region)

    def stations(rows):
        if first.get("protocol") == "tashu-comparison-v1" and first.get(
            "previous_hash"
        ):
            return [{k: v for k, v in s.items() if k != "inventory"} for s in rows]
        return rows

    if stations(a[2]) != stations(b[2]):
        raise ValueError("대여소·초기 재고·수요 또는 지급 조건이 다릅니다.")
    if any(r["steps"] != 144 or r["balance_error"] for _, r, _, _ in (a, b)):
        raise ValueError("완주 또는 자전거 수량 보존을 확인할 수 없습니다.")
    maps = [a[3], b[3]]
    if road_cache is not None and region == SEOUL:
        from ai_backend.simulation.road_routes import replay_roads

        day = date.fromisoformat(first["day"])
        for view in maps:
            view.update(
                replay_roads(road_cache, day, None, view["stations"], view["trips"])
            )
    return {
        "meta": (first, second),
        "warnings": warnings,
        "groups": [aggregate(r, s, region) for _, r, s, _ in (a, b)],
        "costs": [_costs(r, region) for _, r, _, _ in (a, b)],
        "maps": maps,
    }
