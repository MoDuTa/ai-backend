"""운영 프로세스와 현재 회차의 지역별 입력 준비 여부를 분리해서 점검한다."""

from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from typing import Literal

from fastapi import FastAPI, Response

from ai_backend.api.main import ServiceUnavailable
from ai_backend.api.prediction_input import WireModel

from .auth import TENANT_REGIONS

type RegionStatus = Literal[
    "ready", "not_configured", "model_unavailable", "stations_unavailable"
]


class Readiness(WireModel):
    status: Literal["ready", "partial", "unavailable"]
    base_time: datetime
    regions: dict[str, RegionStatus]


def current_round(now: datetime | None = None) -> datetime:
    # Prediction은 적용 시각 2분 전부터 다음 회차를 요청한다.
    kst = timezone(timedelta(hours=9))
    at = (now or datetime.now(kst)).astimezone(kst) + timedelta(minutes=2)
    return at.replace(minute=at.minute // 10 * 10, second=0, microsecond=0)


def register_checks(app: FastAPI, predictors: Mapping) -> None:
    @app.get("/health", operation_id="checkHealth")
    async def health() -> dict[str, Literal["ok"]]:
        """프로세스가 HTTP 요청을 처리할 수 있는지 확인한다."""
        return {"status": "ok"}

    def check(region: str, at: datetime) -> RegionStatus:
        if region not in predictors:
            return "not_configured"
        models = getattr(app.state, "models", None)
        if models is None:
            # 외부에서 완성된 추론기를 주입한 경우 수명 주기 안에서만 등록된다.
            return "ready"
        store = models[region]
        try:
            store.select(at, pin=False)
        except ServiceUnavailable:
            return "model_unavailable"
        try:
            store.stations.select(at)
        except ServiceUnavailable:
            return "stations_unavailable"
        return "ready"

    @app.get(
        "/ready", operation_id="checkReadiness", responses={503: {"model": Readiness}}
    )
    async def ready(response: Response) -> Readiness:
        """메모리에서만 모델과 대여소 기준판을 확인한다. 한 지역이라도 준비되면 요청을 받는다."""
        at = current_round()
        regions = {name: check(name, at) for name in TENANT_REGIONS.values()}
        count = sum(status == "ready" for status in regions.values())
        if count == len(regions):
            status = "ready"
        elif count:
            status = "partial"
        else:
            status = "unavailable"
            response.status_code = 503
        return Readiness(
            status=status,
            baseTime=at,
            regions=regions,
        )
