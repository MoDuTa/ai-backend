from datetime import datetime, timedelta, timezone

import pytest

from ai_backend.rebalancing.adapters.base import CityDay
from ai_backend.rebalancing.contracts import (
    InventoryRange,
    NetworkSnapshot,
    StationState,
)
from ai_backend.rebalancing.evaluation.day import run_day
from ai_backend.rebalancing.evaluation.fleet import routed_engine
from ai_backend.rebalancing.evaluation.seoul_trucks import SeoulTruckAudit
from ai_backend.rebalancing.fieldops.supply import FleetPlan

AT = datetime(2025, 3, 1, tzinfo=timezone(timedelta(hours=9)))


def city(stock=5, region="seoul"):
    locations = {str(i): (37.5, 127 + i * 0.01) for i in range(11)}
    return CityDay(
        basis_month="2025-02",
        initial=NetworkSnapshot(
            AT, tuple(StationState(k, None, 10, stock, True) for k in locations)
        ),
        locations=locations,
        trips=(),
        carry_in=(),
        external=frozenset(),
        issues={},
        excluded={},
        affected_trips=0,
        missing_history_months=(),
        region=region,
    )


def test_audit_measures_units_not_plans():
    data = city()
    engine, fleet = routed_engine(
        data,
        None,
        fleet_plan=FleetPlan.synthetic(data),
        operating_ranges=lambda _: {"0": InventoryRange(0, 0, 1)},
    )
    audit = SeoulTruckAudit(fleet)
    result = run_day(engine, mock=False, on_step=audit)
    assert len(audit.timeline) == 144
    assert audit.summary()["net_pickup"] == result["dispatch"]["picked_up"] == 5
    assert sum(r["five"] for r in audit.rows()) == 1
    assert audit.summary()["first_delivery"] == 0
    assert audit.timeline[-1]["usable"] == 50
    assert len(list(audit.rows())) == 137
    with pytest.raises(ValueError, match="서울"):
        SeoulTruckAudit(routed_engine(data, None)[1])
