"""학습에서 고른 프리셋과 날짜별 차량 엔진이 실제 적용한 배차 조건을 대조한다."""

from dataclasses import asdict

from .routing_settings import (
    DispatchCadence,
    DispatchSettings,
    RoutingSettings,
    matching_preset,
)


def _routing_record(raw):
    # 분할 설정 추가 전에는 차량 여력에 따라 노드를 나누었다.
    return {"split_mode": "adaptive", **raw} if isinstance(raw, dict) else raw


def comparable_routes(routes):
    """저장된 차량 입력을 바꾸지 않고 구형 분할 방식만 복원한다."""
    if not isinstance(routes, dict) or "routing" not in routes:
        return routes
    return {**routes, "routing": _routing_record(routes["routing"])}


def _effective(days: dict) -> tuple[RoutingSettings, DispatchCadence] | None:
    # 차량 위치·근무표는 날짜에 따라 달라도 탐색 조건과 배차 주기는 동일해야 한다.
    first = next(iter(days.values())).get("routes")
    if not isinstance(first, dict):
        if (
            not isinstance(first, str)
            or not first
            or any(row.get("routes") != first for row in days.values())
        ):
            raise ValueError("날짜별 차량 배차 조건을 확인하세요.")
        return None  # 차량 엔진을 사용하지 않는 모의 환경
    raw = first.get("routing")
    try:
        settings = RoutingSettings(**raw)
        cadence = DispatchCadence(first.get("cadence", "R1"))
    except (TypeError, ValueError) as exc:
        raise ValueError("저장된 차량 배차 조건을 확인하세요.") from exc
    expected = settings.input_signature()
    for day, row in days.items():
        routes = row.get("routes")
        if (
            not isinstance(routes, dict)
            or _routing_record(routes.get("routing")) != expected
            or routes.get("cadence", "R1") != cadence.value
        ):
            raise ValueError(f"{day}의 차량 배차 조건이 누락되었거나 다릅니다.")
    return settings, cadence


def _identify(settings: RoutingSettings, cadence: DispatchCadence) -> DispatchSettings:
    if key := matching_preset(settings):
        return DispatchSettings(key, cadence, split_mode=settings.split_mode)
    return DispatchSettings(cadence=cadence, routing_override=settings)


def dispatch_record(days: dict, selected: DispatchSettings | None) -> dict | None:
    effective = _effective(days)
    if effective is None:
        if selected is not None:
            raise ValueError("선택한 배차 설정이 차량 엔진에 적용되지 않았습니다.")
        return None
    import ortools

    settings, cadence = effective
    choice = selected or _identify(settings, cadence)
    if choice.cadence != cadence or choice.routing.with_operation(settings) != settings:
        raise ValueError("선택한 배차 알고리즘·주기와 학습 입력이 다릅니다.")
    return {
        "routing_preset": choice.routing_preset,
        "cadence": cadence.value,
        "routing": asdict(settings),
        "ortools_version": ortools.__version__,
    }


def saved_dispatch(spec: dict) -> DispatchSettings | None:
    """기록 조회에는 OR-Tools가 필요 없다. 형식 2만 차량 입력에서 선택값을 복원한다."""
    days = spec["inputs"]["days"]
    if "dispatch" not in spec:
        effective = _effective(days)
        return _identify(*effective) if effective else None
    return verify_dispatch(spec["dispatch"], days)


def verify_dispatch(record: dict | None, days: dict) -> DispatchSettings | None:
    """저장된 설정과 학습 또는 검증 환경의 실제 입력을 대조한다."""
    effective = _effective(days)
    if effective is None:
        if record is not None:
            raise ValueError("차량 엔진이 없는 학습 기록에 배차 설정이 있습니다.")
        return None
    return recorded_dispatch(record, effective)


def recorded_dispatch(
    record: dict, effective: tuple[RoutingSettings, DispatchCadence] | None = None
) -> DispatchSettings:
    """체크포인트·비교표에서 동일한 규칙으로 프리셋과 실제 탐색 조건을 확인한다."""
    if (
        not isinstance(record, dict)
        or "routing_preset" not in record
        or not isinstance(record.get("routing"), dict)
        or not isinstance(record.get("ortools_version"), str)
        or not record["ortools_version"].strip()
    ):
        raise ValueError("저장된 차량 배차 조건을 확인하세요.")
    if effective is None:
        try:
            settings = RoutingSettings(**record["routing"])
            cadence = DispatchCadence(record.get("cadence"))
        except (ValueError, TypeError) as exc:
            raise ValueError("저장된 차량 배차 조건을 확인하세요.") from exc
    else:
        settings, cadence = effective
    if (
        _routing_record(record.get("routing")) != asdict(settings)
        or record.get("cadence") != cadence.value
    ):
        raise ValueError("저장된 배차 조건과 날짜별 학습 입력이 다릅니다.")
    key = record["routing_preset"]
    if key is None:
        return DispatchSettings(cadence=cadence, routing_override=settings)
    choice = DispatchSettings(key, cadence, split_mode=settings.split_mode)
    if choice.routing.with_operation(settings) != settings:
        raise ValueError("저장된 배차 프리셋과 실제 탐색 조건이 다릅니다.")
    return choice


def evaluation_dispatch(spec: dict) -> tuple[DispatchSettings, dict]:
    """배차 비교 전에 학습 조건을 복원하고 현재 실행할 조건과 대조한다."""
    choice = saved_dispatch(spec)
    if choice is None:
        raise ValueError("학습 당시의 차량 배차 조건이 필요합니다.")
    record = dispatch_record(spec["inputs"]["days"], choice)
    assert record is not None
    if (
        "dispatch" in spec
        and {
            **spec["dispatch"],
            "routing": _routing_record(spec["dispatch"]["routing"]),
        }
        != record
    ):
        raise ValueError("학습과 검증의 배차 설정 또는 OR-Tools 버전이 다릅니다.")
    return choice, record
