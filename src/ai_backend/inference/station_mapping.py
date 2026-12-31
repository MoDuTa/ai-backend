"""서비스 ID를 공개 대여소 번호로 바꾸고, 추론 결과를 원래 요청의 ID로 복원한다."""

from dataclasses import replace

from ai_backend.api.main import ServiceUnavailable, unsupported, unsupported_station
from ai_backend.api.prediction_input import PredictRequest, TargetsRequest

from .auth import TENANT_REGIONS
from .releases import Bundle
from .stations import StationTable
from .telemetry import record


def infer_mapped(
    request: PredictRequest, bundle: Bundle, table: StationTable, infer
) -> dict:
    if (
        table.tenant != request.tenant_id
        or TENANT_REGIONS[table.tenant] != bundle.region
    ):
        raise ServiceUnavailable
    if not request.stations:
        # 재고가 한 건도 들어오지 않은 회차는 전체 매핑 실패와 구분한다.
        return unsupported(request)
    aliases = bundle.release.center_map
    trained = set(bundle.mileage.manifest["spec"]["policy"]["center_ids"])
    centers = []
    service_centers = {}
    model_centers = {}

    def convert(rows, owner):
        mapped = []
        for row in rows:
            number = table.number(row.station_id, owner, request.base_time)
            if number is not None:
                mapped.append(row.model_copy(update={"station_id": number}))
        return mapped

    for center in request.centers:
        key = center.center_id
        model_id = aliases.get(key) if aliases is not None else key
        if model_id not in trained:
            continue
        updates = {"center_id": model_id}
        if center.operations_available:
            updates["stations"] = convert(center.stations, key)
        if isinstance(request, TargetsRequest):
            # 센터 이동 전에 받은 기준을 새 담당 센터의 계획으로 해석하지 않는다.
            plan = center.current_plan
            for item in plan.stations:
                row = table.rows.get(item.station_id)
                if (
                    row
                    and row.changed_at <= request.base_time
                    and row.center
                    and row.center != key
                ):
                    raise ServiceUnavailable
            bands = convert(plan.stations, key)
            if not bands:
                continue
            updates["current_plan"] = plan.model_copy(update={"stations": bands})
        centers.append(center.model_copy(update=updates))
        service_centers[model_id] = key
        model_centers[key] = model_id

    stations = []
    service_ids = {}
    missing = []
    for station in request.stations:
        number = table.number(station.station_id, station.center_id, request.base_time)
        if number is None or station.center_id not in model_centers:
            missing.append(unsupported_station(station))
            continue
        service_ids[number] = station.station_id
        stations.append(
            station.model_copy(
                update={
                    "station_id": number,
                    "center_id": model_centers[station.center_id],
                }
            )
        )
    record(unmappedCount=len(missing))
    if not stations:
        raise ServiceUnavailable
    mapped = request.model_copy(update={"stations": stations, "centers": centers})
    record(stage="inference")
    payload = infer(mapped, replace(bundle, stations=table))
    record(stage="restore_ids")
    # 모델의 이상 응답은 누락된 매핑으로 간주하지 않는다. 최종 검증은 원 요청으로 한다.
    results = [
        {
            **row,
            "stationId": service_ids[row["stationId"]],
            "centerId": service_centers[row["centerId"]],
        }
        for row in payload["stations"]
    ]
    results.extend(missing)
    plans = [
        {
            **plan,
            "centerId": service_centers[plan["centerId"]],
            "stations": [
                {**task, "stationId": service_ids[task["stationId"]]}
                for task in plan["stations"]
            ],
        }
        for plan in payload["centers"]
    ]
    return {**payload, "stations": results, "centers": plans}
