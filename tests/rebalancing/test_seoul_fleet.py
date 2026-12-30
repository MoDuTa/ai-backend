"""가상 거점, 관리소 경계와 실제 차량 입력 판독기 검증."""

from datetime import date, datetime

import pandas as pd
import pytest

from ai_backend.rebalancing.adapters.base import CityDay
from ai_backend.rebalancing.contracts import NetworkSnapshot, StationState
from ai_backend.rebalancing.engine.budget import KST
from ai_backend.rebalancing.fieldops import seoul_fleet
from ai_backend.rebalancing.fieldops.supply import (
    SEOUL_CENTERS,
    FleetPlan,
    seoul_fleet_path,
)


def frames():
    rows = []
    for month, published in (("2024-06", "2024-07-12"), ("2024-12", "2025-01-16")):
        for i, (key, name) in enumerate(seoul_fleet.ANCHORS.values()):
            rows.append(
                {
                    "snapshot_month": month,
                    "portal_modified_date": published,
                    "station_no": key,
                    "station_name": name,
                    "district": "강남구" if i < 6 else "중구",
                    "latitude": 37.5,
                    "longitude": 127 + i * 0.01,
                    "rack_count": 10,
                }
            )
        # 이수와 같은 좌표여도 중구는 강북에서만 선택한다.
        rows.append(
            {
                **rows[-1],
                "station_no": "999",
                "longitude": 127.0 if month == "2024-06" else 127.1,
            }
        )
    return pd.DataFrame(rows)


def test_fleet_versions_only_change_after_publication_and_roundtrip(
    tmp_path, monkeypatch
):
    df = frames()
    path = tmp_path / "stations.csv"
    df.to_csv(path, index=False)
    monkeypatch.setattr(seoul_fleet, "input_path", lambda *_: path)
    root = tmp_path / "config/rebalancing"
    target = root / "seoul/historical-2025/fleet.json"
    preview = seoul_fleet.prepare(tmp_path)
    assert not target.exists()
    for _ in range(2):
        assert seoul_fleet.prepare(tmp_path, publish=True) == preview
    assert seoul_fleet_path(root, date(2025, 1, 1), "main") == target
    default = root / "seoul/fleet.json"
    assert seoul_fleet_path(root, date(2025, 1, 1), "development") == default
    assert seoul_fleet_path(root, date(2024, 1, 1), "main") == default
    first, later = preview[0]["versions"]
    assert first["depots"] == later["depots"]
    assert first["valid_from"] == "2025-01-01" and later["valid_until"] == "2025-12-31"
    for day, expected in ((16, "상암"), (17, "도봉")):
        instant = datetime(2025, 1, day, tzinfo=KST)
        _, points = seoul_fleet.select_basis(df, df, instant.date())
        data = CityDay(
            "2024-06",
            NetworkSnapshot(
                instant, tuple(StationState(k, None, 10, 5, True) for k in points.index)
            ),
            {k: (row.latitude, row.longitude) for k, row in points.iterrows()},
            (),
            (),
            frozenset(),
            {},
            {},
            0,
            (),
        )
        fleet = FleetPlan.from_manifest(data, target)
        assert fleet.simulated and sum(fleet.owned.values()) == 137
        assert dict(fleet.station_centers)["999"] == expected
        assert set(dict(fleet.station_centers).values()) == set(SEOUL_CENTERS)
        assert fleet.prepare(data).initial.by_station["999"].center_id == expected
    target.write_text("existing")
    with pytest.raises(ValueError, match="다른 판본"):
        seoul_fleet.prepare(tmp_path, publish=True)
    assert target.read_text() == "existing"


def test_tie_is_resolved_in_roster_order():
    df = frames()
    _, points = seoul_fleet.select_basis(df, df, date(2025, 1, 1))
    depots = seoul_fleet._anchors(points)
    points.loc["999", "longitude"] = 127.0625
    points.loc["420", "longitude"] = 127.05
    depots["상암"] = (37.5, 127.05)
    points.loc["387", "longitude"] = 127.075
    depots["훈련원"] = (37.5, 127.075)
    # 같은 거리로 고정해 부동소수점 오차가 아닌 동점 규칙을 확인한다.
    from unittest.mock import patch

    original = seoul_fleet.RoutingSettings.straight_distance

    def distance(self, a, b):
        return 1 if a[1] == 127.0625 else original(self, a, b)

    with patch.object(seoul_fleet.RoutingSettings, "straight_distance", distance):
        assert (
            seoul_fleet.assign(points, dict(reversed(list(depots.items()))))["999"]
            == "상암"
        )


@pytest.mark.parametrize(
    "field,value",
    [("district", "미상"), ("latitude", float("nan")), ("station_name", "다른 지점")],
)
def test_invalid_basis_is_not_published(field, value):
    df = frames()
    df.loc[0, field] = value
    with pytest.raises(ValueError):
        seoul_fleet.build_manifest(df, df)
