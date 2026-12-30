"""학습에서 고른 프리셋과 날짜별 차량 엔진이 실제 적용한 배차 조건을 대조한다."""

from dataclasses import asdict

from .routing_settings import (
    ROUTING_PRESETS,
    DispatchCadence,
    DispatchSettings,
    RoutingSettings,
)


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
            or routes.get("routing") != expected
            or routes.get("cadence", "R1") != cadence.value
        ):
            raise ValueError(f"{day}의 차량 배차 조건이 누락되었거나 다릅니다.")
    return settings, cadence


def _identify(settings: RoutingSettings, cadence: DispatchCadence) -> DispatchSettings:
    for key, preset in ROUTING_PRESETS.items():
        if preset.with_operation(settings) == settings:
            return DispatchSettings(key, cadence)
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
    effective = _effective(spec["inputs"]["days"])
    if "dispatch" not in spec:
        return _identify(*effective) if effective else None
    record = spec["dispatch"]
    if effective is None and record is None:
        return None
    if (
        effective is None
        or not isinstance(record, dict)
        or "routing_preset" not in record
        or not isinstance(record.get("ortools_version"), str)
        or not record["ortools_version"].strip()
    ):
        raise ValueError("체크포인트의 차량 배차 조건을 확인하세요.")
    settings, cadence = effective
    if (
        record.get("routing") != asdict(settings)
        or record.get("cadence") != cadence.value
    ):
        raise ValueError("저장된 배차 조건과 날짜별 학습 입력이 다릅니다.")
    key = record["routing_preset"]
    if key is None:
        return DispatchSettings(cadence=cadence, routing_override=settings)
    choice = DispatchSettings(key, cadence)
    if choice.routing.with_operation(settings) != settings:
        raise ValueError("저장된 배차 프리셋과 실제 탐색 조건이 다릅니다.")
    return choice
