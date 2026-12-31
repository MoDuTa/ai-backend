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
