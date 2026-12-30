"""독립형 환경의 모의 차량 공급과 실제 QR·복귀 사건 회귀 검사."""

import json
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone

import pytest

from ai_backend.rebalancing.adapters.base import CityDay
from ai_backend.rebalancing.contracts import (
    InventoryRange,
    NetworkSnapshot,
    StationState,
)
from ai_backend.rebalancing.engine import Opening
from ai_backend.rebalancing.evaluation.fleet import routed_day, routed_engine
from ai_backend.rebalancing.experiment_settings import Experiment
from ai_backend.rebalancing.fieldops import Visit
from ai_backend.rebalancing.fieldops.supply import (
    SEOUL_CENTERS,
    FleetPlan,
    seoul_supply,
    staffed_slots,
)

AT = datetime(2025, 3, 1, 8, tzinfo=timezone(timedelta(hours=9)))
DAY = AT.date()


def city(region="seoul", stock=5, at=AT):
    locations = {str(i): (37.5, 127 + i * 0.01) for i in range(11)}
    return CityDay(
        basis_month="2025-02",
        initial=NetworkSnapshot(
            at, tuple(StationState(k, None, 10, stock, True) for k in locations)
        ),
        locations=locations,
        trips=(),
        carry_in=(),
        external=frozenset(),
        issues={"missing_center": tuple(locations)},
        excluded={},
        affected_trips=0,
        missing_history_months=(),
        region=region,
    )


def mapping(data, **kwargs):
    # 소속·차고지 좌표는 시험용으로만 구성한다.
    values = {
        "depots": dict(zip(SEOUL_CENTERS, data.locations.values(), strict=True)),
        "station_centers": dict(zip(data.locations, SEOUL_CENTERS, strict=True)),
        "source": "test-2025",
        "valid_from": DAY,
        "valid_until": DAY,
        "simulated": True,
    }
    return FleetPlan.seoul(data, **(values | kwargs))


@pytest.mark.parametrize(
    "month, share, am, pm",
    [
        (3, 60, 38, 38),
        (11, 80, 51, 51),
        (9, 100, 63, 64),
        (12, 60, 24, 25),
        (2, 80, 32, 33),
        (1, 100, 40, 41),
    ],
)
def test_supply_by_season_and_distinct_vehicles(month, share, am, pm):
    data = city(at=AT.replace(month=month))
    plan = mapping(
        data,
        valid_from=date(2025, 1, 1),
        valid_until=date(2025, 12, 31),
        supply_percent=share,
    )
    engine, fleet = routed_engine(data, None, fleet_plan=plan)
    assert len(fleet.trucks) == 137
    assert sum(c.free_slots for c in engine.snapshot.centers) == 137 * 15
    assert not engine.snapshot.by_station["0"].pending_delivery
    selected = {}
    for hour, count in [
        (6, 0),
        (7, am),
        (12, am),
        (13, am + pm),
        (15, am + pm),
        (16, pm),
        (21, pm),
        (22, 0),
    ]:
        now = data.initial.at.replace(hour=hour)
        fleet._staff(now)
        selected[hour] = set(fleet.trucks) - fleet._held.keys()
        assert len(selected[hour]) == count
        assert fleet.dispatch_open(now) == bool(count)
    assert not selected[7] & selected[16]
    assert selected[13] == selected[7] | selected[16]
    assert plan.signature == fleet.shift_report()["schedule"]


@pytest.mark.parametrize(
    "percent,warm,cold", [(100, 102, 65), (90, 92, 59), (80, 82, 52), (70, 71, 46)]
)
def test_staffing_is_applied_after_work_share(percent, warm, cold):
    for month in range(1, 13):
        assert staffed_slots(DAY.replace(month=month), staffing_percent=percent) == (
            warm if 3 <= month <= 11 else cold
        )
    assert staffed_slots(DAY, 100, staffing_percent=80) == 102
    assert staffed_slots(DAY, 60, staffing_percent=80) == 61


@pytest.mark.parametrize("invalid", [True, 80.0, "80", 0, 60, 110, None])
def test_reject_invalid_staffing(invalid):
    with pytest.raises(ValueError, match="편성 유지율"):
        staffed_slots(DAY, staffing_percent=invalid)


@pytest.mark.parametrize("month", [1, 3])
@pytest.mark.parametrize("share", [60, 80, 100])
def test_reduction_keeps_a_subset_of_each_roster(month, share):
    data = city(at=AT.replace(month=month))
    previous = {}
    for percent in (100, 90, 80, 70):
        plan = FleetPlan.synthetic(data, supply_percent=share, staffing_percent=percent)
        assert plan.signature.get("staffing_percent", 100) == percent
        assert ("staffing_percent" in plan.signature) == (percent != 100)
        _, fleet = routed_engine(data, None, fleet_plan=plan)
        total = staffed_slots(data.initial.at.date(), share, staffing_percent=percent)
        assert len(fleet.trucks) == sum(plan.owned.values()) == 137
        selected = {}
        for hour, count in [
            (6, 0),
            (7, total // 2),
            (13, total),
            (16, total - total // 2),
            (22, 0),
        ]:
            fleet._staff(data.initial.at.replace(hour=hour))
            selected[hour] = set(fleet.trucks) - fleet._held.keys()
            assert len(selected[hour]) == count
            if previous:
                assert selected[hour] <= previous[hour]
        assert selected[7].isdisjoint(selected[16])
        assert selected[13] == selected[7] | selected[16]
        assert plan.signature == fleet.shift_report()["schedule"]
        previous = selected


def test_daejeon_does_not_apply_seoul_staffing():
    with pytest.raises(ValueError, match="대전"):
        FleetPlan.synthetic(city("daejeon"), staffing_percent=80)


def test_reference_table_and_stable_ties():
    warm = seoul_supply(DAY)
    winter = seoul_supply(DAY.replace(month=1))
    assert [x.owned for x in warm.values()] == [
        11,
        11,
        10,
        14,
        14,
        9,
        16,
        13,
        12,
        15,
        12,
    ]
    assert [x.morning for x in warm.values()] == [4, 4, 4, 5, 5, 3, 6, 5, 5, 5, 5]
    assert [x.afternoon for x in warm.values()] == [4, 4, 4, 5, 5, 4, 6, 5, 4, 6, 4]
    assert [x.morning for x in winter.values()] == [2, 3, 3, 3, 3, 2, 4, 3, 3, 3, 3]
    assert [x.afternoon for x in winter.values()] == [3, 3, 2, 3, 3, 3, 4, 3, 3, 3, 3]


def test_matching_requires_correct_ids_time_and_locations():
    data = city()
    plan = mapping(data)
    assert plan.prepare(plan.prepare(data)) == plan.prepare(data)
    assert (
        plan.signature
        == mapping(
            replace(data, locations=dict(reversed(data.locations.items()))),
            depots=dict(plan.depots),
            station_centers=dict(plan.station_centers),
        ).signature
    )
    assert plan.signature != mapping(data, source="new").signature
    with pytest.raises(ValueError, match="기간"):
        mapping(data, valid_until=DAY - timedelta(days=1))
    with pytest.raises(ValueError, match="누락"):
        mapping(data, station_centers={"0": "천호"})
    with pytest.raises(ValueError, match="중복"):
        replace(plan, station_centers=plan.station_centers + (plan.station_centers[0],))
    with pytest.raises(ValueError, match="위치"):
        plan.prepare(replace(data, locations=data.locations | {"0": (37.6, 127)}))
    with pytest.raises(ValueError, match="지역"):
        plan.prepare(city("daejeon"))
    with pytest.raises(ValueError, match="위치"):
        FleetPlan.synthetic(replace(data, locations={}))
    with pytest.raises(ValueError, match="지연"):
        mapping(data, supply_percent=60, delay_percent=30)
    with pytest.raises(ValueError, match="기존"):
        prepared = plan.prepare(data)
        fleet = prepared.initial.centers
        plan.prepare(
            replace(
                prepared,
                initial=replace(
                    prepared.initial,
                    centers=(replace(fleet[0], bikes_on_trucks=1), *fleet[1:]),
                ),
            )
        )


def test_manifest_selects_one_effective_version_and_rejects_duplicate_keys(tmp_path):
    data = city()
    plan = mapping(data)
    file = tmp_path / "fleet.json"
    row = {
        "valid_from": DAY.isoformat(),
        "valid_until": DAY.isoformat(),
        "source": plan.source,
        "simulated": True,
        "depots": dict(plan.depots),
        "station_centers": dict(plan.station_centers),
    }

    def write(*rows):
        file.write_text(
            json.dumps({"region": "seoul", "versions": rows}), encoding="utf-8"
        )

    past = {
        **row,
        "source": "past",
        "valid_from": "2025-01-01",
        "valid_until": "2025-02-28",
    }
    write(row, past)
    assert FleetPlan.from_manifest(data, file) == plan
    reduced = FleetPlan.from_manifest(data, file, staffing_percent=80)
    assert reduced == replace(plan, staffing_percent=80)
    assert reduced.owned == plan.owned
    assert reduced.signature != plan.signature
    write(past)
    with pytest.raises(ValueError, match="유효한 서울"):
        FleetPlan.from_manifest(data, file)
    write(row, {**past, "valid_until": DAY.isoformat()})
    with pytest.raises(ValueError, match="중첩"):
        FleetPlan.from_manifest(data, file)
    write(row)
    file.write_text(
        file.read_text(encoding="utf-8").replace('"0":', '"0": "fake", "0":'),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="중복"):
        FleetPlan.from_manifest(data, file)


@pytest.mark.parametrize("stock", [3, 5, 7])
def test_tashu_owns_independent_mock_supply(stock):
    data = city("daejeon", stock=stock, at=AT.replace(hour=0))
    plan = FleetPlan.daejeon(data, trucks=2)
    engine, fleet = routed_engine(data, None, fleet_plan=plan)
    assert len(engine.snapshot.centers) == 1 and len(fleet.trucks) == 2
    assert fleet.dispatch_open(data.initial.at)
    assert sum(s.inventory for s in engine.snapshot.stations) == 11 * stock
    assert plan.signature["supply_percent"] is None
    with pytest.raises(ValueError, match="초기값"):
        FleetPlan.daejeon(city("daejeon", stock=10))


def test_cutoff_uses_existing_measurements_and_new_assignment():
    data = city()
    at = AT - timedelta(minutes=2)
    previous = replace(data.initial.stations[0], inventory=1)
    data = replace(
        data, opening=Opening(stations=(previous,), observed_at=at, received_at=at)
    )
    engine, _ = routed_engine(
        data, None, fleet_plan=mapping(data), experiment=Experiment(lead_minutes=2)
    )
    observed = engine.observe().snapshot.by_station
    assert observed["0"].inventory == 1 and observed["0"].center_id == "이수"
    assert observed["1"].inventory is None
    assert engine.snapshot.by_station["0"].inventory == 5


@pytest.mark.parametrize("delay,seconds", [(0, 300), (30, 390)])
def test_delay_changes_travel_only_keeps_eta_and_conserves_qr_units(delay, seconds):
    data = city(stock=5)
    depots = dict(mapping(data).depots)
    # 이수센터 출발지에서 목적지까지 계획 300초. 도착 후 1분마다 1대씩 QR 처리한다.
    depots["이수"] = (37.5, 126.9855)
    plan = mapping(data, depots=depots, delay_percent=delay)
    engine, fleet = routed_engine(
        data,
        None,
        fleet_plan=plan,
        operating_ranges=lambda _: {"0": InventoryRange(0, 0, 1)},
    )
    truck = fleet.groups["이수"][0]
    truck.route = (Visit("old", "이수", "0", pickup=5),)
    eta = fleet.pending_work(AT)["0"].next_eta
    assert eta == AT + timedelta(seconds=300)
    before = engine.snapshot.by_station["0"].inventory
    engine.plan()
    assert engine.snapshot.by_station["0"].inventory == before
    first = engine.step()
    done = 4 if delay == 0 else 3
    assert len(first.completed_tasks) == done
    assert truck.normal == done and truck.route[0].started
    assert truck.route[0].pickup == 5 - done
    assert first.snapshot.by_station["0"].inventory == 5 - done
    assert fleet.events[0].at == AT + timedelta(seconds=seconds + 60)
    second = engine.step()
    assert truck.normal == 5 and not truck.route
    assert len(second.completed_tasks) == 5 - done
    assert second.snapshot.by_station["0"].inventory == 0
    assert fleet.metrics["handling_seconds"] == 300
    assert fleet.metrics["distance_m"] == 2 * fleet.settings.distance(
        depots["이수"], data.locations["0"]
    )


def test_24h_simulation_conserves_bikes_and_records_supply_hash():
    data = city(at=AT.replace(hour=0))
    plan = FleetPlan.synthetic(data)
    result = routed_day(
        data,
        None,
        lambda _: None,
        fleet_plan=plan,
        operating_ranges=lambda _: {"0": InventoryRange(0, 0, 1)},
    )
    assert result["balance_error"] == 0
    assert result["shifts"]["schedule"] == plan.signature
    assert result["shifts"]["active_steps"] == 90
    assert result["shifts"]["inactive_steps"] == 54
    assert result["dispatch"]["picked_up"] == 5
    assert result["synthetic_depot"] == "synthetic-longitude-mean-v1"
