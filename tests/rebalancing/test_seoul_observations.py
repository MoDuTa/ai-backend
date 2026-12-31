from dataclasses import replace

import pytest
from test_truck_policy import state

from ai_backend.rebalancing.evaluation.seoul_observations import SeoulObservations


def test_active_and_free_observations_are_distinct():
    audit = SeoulObservations(())
    audit.collect(state(4))
    audit.collect(replace(state(6), dispatch_due=False))
    rows = {(r["policy"], r["scope"], r["column"]): r for r in audit.rows()}
    inv = rows["T", "active", "inventory"]
    assert (inv["mean"], inv["variance"], inv["constant"]) == (5, 1, False)
    assert rows["T", "choice", "inventory"]["samples"] == 1
    assert rows["T", "choice", "eta_minutes"]["valid"] == 0
    assert rows["E0-A", "choice", "inventory"]["samples"] == 2
    assert rows["E0-A", "active", "nearest_station_distance"]["mean"] is None
    with pytest.raises(ValueError, match="서울"):
        audit.collect(replace(state(), region="daejeon"))


def test_radius_caps_skip_unknown_keep_empty():
    from types import SimpleNamespace

    from ai_backend.rebalancing.evaluation.seoul_observations import Neighborhood

    snapshot = state().snapshot
    stations = tuple(
        replace(
            snapshot.stations[0], station_no=str(i), inventory=None if i == 6 else 0
        )
        for i in range(8)
    )
    neighbors = Neighborhood()
    neighbors.options = {
        "0": tuple(
            SimpleNamespace(station_no=str(i), meters=d)
            for i, d in enumerate((0, 200, 250, 260, 300, 500, 10))
        )
    }
    neighbors.collect(replace(snapshot, stations=stations))
    rows = list(neighbors.rows())
    assert [r["mean_selected"] for r in rows] == [1, 1, 3, 4, 3, 5]
    assert [r["truncated_slots"] for r in rows] == [0, 0, 1, 0, 1, 0]
    assert all(r["missing_location_slots"] == 6 for r in rows)


def test_execution_keeps_units_and_includes_settlement():
    from collections import Counter
    from types import SimpleNamespace

    from ai_backend.rebalancing.contracts import Mileage
    from ai_backend.rebalancing.engine import EventKind
    from ai_backend.rebalancing.evaluation.seoul_rewards import (
        SeoulRewardAudit,
        distribution,
    )

    audit = SeoulRewardAudit()
    audit.payments(
        [SimpleNamespace(kind=EventKind.RENTAL, approved=100, route="diverted")]
    )
    audit.payments(
        [SimpleNamespace(kind=EventKind.RETURN, approved=200, route="original")]
    )
    offer = next(m for m in Mileage if m.rental_points)
    report = {
        "seoul_reward": {"actions": distribution(Counter({offer.value: 3, 0: 2}))},
        "mileage": {"episode_approved_points": 300},
        "dispatch": {
            "fieldops_checks": {"requested_delivery": 6},
            "assigned_delivery": 5,
            "delivered": 4,
            "picked_up": 0,
        },
        "citizens": {
            "rental": Counter(offers=8, accepted=2, completed=1),
            "return": Counter(),
        },
    }
    rows = audit.execution(report)
    assert rows["rental"]["proposal_slots"] == 3
    assert rows["rental"]["offers"] == 8
    assert rows["rental"]["diverted_points"] == 100
    assert rows["return"]["approved_points"] == 200
    assert rows["return"]["diverted_points"] == 0
    assert rows["truck"]["intervention_slots"]["0"] == 2
    assert rows["truck"]["delivery"] == {
        "requested_at_checks": 6,
        "newly_assigned": 5,
        "completed": 4,
    }
