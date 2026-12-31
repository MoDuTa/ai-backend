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
