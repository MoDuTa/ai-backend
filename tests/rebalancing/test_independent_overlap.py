"""A10 · 지점만 일치하는 다른 방문, 마감·자정 경계와 조건 간 분모를 구분한다."""

from dataclasses import replace
from datetime import datetime, timedelta

import pytest

from ai_backend.rebalancing.contracts import (
    CenterState,
    Mileage,
    NetworkSnapshot,
    StationAction,
    StationState,
)
from ai_backend.rebalancing.engine import SimulationEngine, Trip
from ai_backend.rebalancing.engine.budget import KST
from ai_backend.rebalancing.engine.cutoff import Opening
from ai_backend.rebalancing.evaluation.day import run_day
from ai_backend.rebalancing.evaluation.independent_overlap import (
    OverlapDiagnostic,
    compare_sensitivity,
)
from ai_backend.rebalancing.fieldops import Visit
from ai_backend.rebalancing.fieldops.routing import RoutingSettings, Truck
from ai_backend.rebalancing.fieldops.vehicles import VehicleFleet

AT = datetime(2025, 1, 1, tzinfo=KST)
MIN = timedelta(minutes=1)
BASE = (37.5, 127.0)
A = StationState("a", "center", 10, 8, True)
B = StationState("b", "center", 10, 1, True)
ACTIONS = {
    "a": StationAction(Mileage.RENTAL_200),
    "b": StationAction(Mileage.RETURN_200),
}


class Both:
    def decide(self, state):
        return ACTIONS


def fleet_engine(*, delivery, duration, lead=0, units=1):
    key = "b" if delivery else "a"
    visit = Visit(
        "job/1",
        "center",
        key,
        started=True,
        delivery=units if delivery else 0,
        pickup=0 if delivery else units,
    )
    truck = Truck("van", "center", BASE, normal=visit.delivery, route=(visit,))
    center = CenterState("center", 1, truck.normal, 0, truck.space, 0, 0)
    snapshot = NetworkSnapshot(AT, (A, B), (center,))
    fleet = VehicleFleet(
        [truck],
        {"center": BASE},
        {"a": BASE, "b": BASE},
        RoutingSettings(service_seconds=duration),
    )
    cutoff = AT - 2 * MIN
    prior = Opening(
        observed_at=cutoff, received_at=cutoff, stations=(A, B), centers=(center,)
    )
    return SimulationEngine(
        snapshot, [], vehicles=fleet, lead_minutes=lead, opening=prior if lead else None
    ), fleet


@pytest.mark.parametrize("delivery", [True, False])
def test_pending_pickup_or_delivery_and_partial_qr(delivery):
    import csv
    from io import StringIO

    from ai_backend.ui.independent_workspace import HEADINGS, daily_csv, daily_rows

    def check_display(overlap, slots, visits):
        item = dict.fromkeys(HEADINGS.keys() - overlap.keys(), 0)
        item.update(overlap=overlap, terminal=False)
        batch = {"rows": [item]}
        [display] = daily_rows(batch)
        assert display["matched_qr_slots"] == slots
        assert display["completed_visits"] == visits
        [export] = csv.DictReader(StringIO(daily_csv(batch)))
        assert export["10분 내 QR 처리 회차"] == str(slots)
        assert export["10분 내 작업 완료(건)"] == str(visits)

    engine, _ = fleet_engine(delivery=delivery, duration=305, units=2)
    diag = OverlapDiagnostic(engine)
    diag.on_step(engine.step(ACTIONS))
    row = diag.summary()
    assert row["known_slots"] == 2
    assert row["overlap_rate"] == 0.5
    assert row["return_delivery" if delivery else "rental_pickup"]["overlap_slots"] == 1
    assert row["matched_qr_slots"] == 1
    assert row["completed_units"] == 1
    assert row["completed_visits"] == 0
    assert row["pending_visits"] == 1
    check_display(row, 1, 0)
    diag.on_step(engine.step(ACTIONS))
    assert diag.summary()["completed_visits"] == 1
    check_display(diag.summary(), 2, 1)


def test_wrong_visit_or_direction_is_not_completion():
    engine, _ = fleet_engine(delivery=True, duration=60)
    diag = OverlapDiagnostic(engine)
    result = engine.step(ACTIONS)
    event = result.events[0]
    diag.on_step(replace(result, events=(replace(event, event_id="other/qr/1"),)))
    assert diag.summary()["overlap_slots"] == 1
    assert diag.summary()["completed_visits"] == 0
    with pytest.raises(ValueError, match="중복"):
        diag.on_step(result)


@pytest.mark.parametrize(
    "duration,completed", [(479, 0), (480, 1), (540, 1), (1079, 1), (1080, 0)]
)
def test_lead_window_matches_even_if_finished_before_policy_application(
    duration, completed
):
    engine, _ = fleet_engine(delivery=True, duration=duration, lead=2)
    diag = OverlapDiagnostic(engine)
    diag.on_step(engine.step(ACTIONS))
    # 23:58에는 전날 확정 업무를 확인할 수 없다.
    assert diag.summary()["unknown_slots"] == 2
    diag.on_step(engine.step(ACTIONS))
    row = diag.summary()
    assert row["known_slots"] == 2
    assert row["overlap_slots"] == int(duration >= 480)
    assert row["completed_visits"] == completed


def test_approved_points_attached_to_original_direction_not_approval_time():
    initial = NetworkSnapshot(
        AT,
        (
            replace(A, center_id=None, pending_pickup=2),
            replace(B, center_id=None, pending_pickup=2, pending_delivery=0),
        ),
    )
    trip = Trip("ride", AT, AT + 11 * MIN, "a", "b")
    engine = SimulationEngine(initial, [trip])
    assert engine.input_trips == (trip,)
    diag = OverlapDiagnostic(engine)
    diag.on_step(engine.step(ACTIONS))
    assert diag.summary()["approved_points"] == 0
    diag.on_step(engine.step({"b": ACTIONS["b"]}))
    row = diag.summary()
    assert row["missing_visit_id_slots"] == 1
    assert row["overlap_approved_points"] == 200
    assert row["approved_points"] == 300
    assert row["return_delivery"]["approved_points"] == 100


def test_daily_table_and_csv_distinguish_unknown_work_from_zero_overlap():
    import csv
    from io import StringIO

    from ai_backend.ui.independent_workspace import HEADINGS, daily_csv, daily_rows

    initial = NetworkSnapshot(
        AT, (replace(A, center_id=None), replace(B, center_id=None))
    )
    engine = SimulationEngine(
        initial, [Trip("ride", AT, AT + 11 * MIN, "a", "b")], policy=Both()
    )
    diag = OverlapDiagnostic(engine)
    run_day(engine, mock=False, terminal=False, on_step=diag.on_step)
    overlap = diag.summary()
    item = dict.fromkeys(HEADINGS.keys() - overlap.keys(), 0)
    item.update(overlap=overlap, terminal=False)
    batch = {"rows": [item]}
    [display] = daily_rows(batch)
    assert display["overlap_slots"] == 0 and overlap["overlap_rate"] is None
    assert display["unknown_slots"] == 288
    assert display["unknown_approved_points"] == display["approved_points"] == 300
    [export] = csv.DictReader(StringIO(daily_csv(batch)))
    assert export["겹침 회차"] == "0"
    assert export["작업 상태 미확인 회차"] == "288"
    assert export["작업 상태 미확인 승인액(P)"] == "300"


def test_nonterminal_and_independent_settlement_not_doubled_or_misclassified():
    initial = NetworkSnapshot(
        AT, (replace(A, center_id=None), replace(B, center_id=None))
    )
    trip = Trip("ride", AT + 1439 * MIN, AT + 1450 * MIN, "a", "b")
    engine = SimulationEngine(initial, [trip], policy=Both())
    diag = OverlapDiagnostic(engine)
    run_day(engine, mock=False, terminal=False, on_step=diag.on_step)
    row = diag.summary()
    assert not row["settled"] and engine.settlement is None
    assert row["pending_transactions"] == 1 and row["approved_points"] == 0
    assert row["unknown_slots"] == 288 and row["overlap_rate"] is None
    # 연속 실행에서는 다음 날 반납 때 전날 대여 조건을 따로 센다.
    next_day = SimulationEngine(
        engine.snapshot,
        [],
        policy=Both(),
        carry_in=engine.in_transit.values(),
        mileage_opening=engine.mileage_state,
    )
    next_diag = OverlapDiagnostic(next_day)
    next_diag.on_step(next_day.step())
    next_diag.on_step(next_day.step())
    next_row = next_diag.summary()
    assert next_row["prior_approved_points"] == 200
    assert next_row["unknown_approved_points"] == 100
    assert next_row["approved_points"] == 300
    # 대안인 독립일 정산에는 다음날의 신규 반납 지급 제안이 없다.
    engine.settle_day()
    row = diag.summary()
    assert row == diag.summary()
    assert row["settlement_approved_points"] == row["unknown_approved_points"] == 200
    assert row["approved_points"] == 200 and row["pending_transactions"] == 0


def rows(region):
    cases = (
        [(80, 0, None), (60, 0, None), (100, 0, None), (80, 30, None)]
        if region == "seoul"
        else [(100, 0, 5), (100, 0, 3), (100, 0, 7)]
    )
    for i, (supply, delay, stock) in enumerate(cases):
        for policy in ("B", "C", "E0-A") if not i else ("C", "E0-A"):
            for day, seed in (("2025-01-13", 0), ("2025-01-13", 1), ("2025-01-14", 0)):
                yield {
                    "day": day,
                    "seed": seed,
                    "policy": policy,
                    "supply_percent": supply,
                    "delay_percent": delay,
                    "stock": stock,
                    "full": {
                        "rental": {
                            "known": 10,
                            "failures": (4 if i == 1 else 0) if policy == "E0-A" else 2,
                        },
                        "return": {"known": 0, "failures": 0},
                        "resolved_rentals": 10,
                        "carried_retry_abandonments": 0,
                        "carried_retry_successes": 0,
                        "abandoned": 1,
                    },
                    "approved_points": 200 + seed * 100,
                    "distance_m": 1000,
                }


@pytest.mark.parametrize(
    "region,case", [("seoul", "supply_60"), ("daejeon", "stock_3")]
)
def test_sensitivity_separates_conditions_and_averages_seeds_before_dates(region, case):
    report = compare_sensitivity(region, rows(region))
    assert report["complete"] and not report["missing"]
    alt = report["conditions"][case]
    assert alt["reversals"] == ["rental_failure_rate"]
    assert alt["change_vs_baseline"]["rental_failure_rate"] == pytest.approx(0.4)
    assert alt["metrics"]["C"]["approved_points_per_day"] == 225
    assert alt["metrics"]["C"]["return_failure_rate"] is None
    assert alt["metrics"]["C"]["distance_km_per_day"] == 1


def test_sensitivity_ignores_changes_to_common_request_intersection():
    data = list(rows("seoul"))
    for row in data:
        # 기본 조건에는 B가 포함돼 두 정책이 받았던 반납 요청 하나가 빠진다.
        baseline = row["supply_percent"] == 80 and row["delay_percent"] == 0
        row.update(
            return_attempts=1 if baseline else 2, return_failures=0 if baseline else 1
        )
        row["full"]["return"] = {"known": 2, "failures": int(row["policy"] == "E0-A")}
        row["full"].update(requests=20, resolved_rentals=8, abandoned=2)
    cases = compare_sensitivity("seoul", data)["conditions"]
    metrics = cases["baseline"]["metrics"]["E0-A"]
    assert metrics["return_failure_rate"] == 0.5
    assert metrics["abandonment_rate"] == 0.25
    assert cases["supply_60"]["change_vs_baseline"]["return_failure_rate"] == 0


def test_partial_mismatched_and_mixed_factors():
    data = list(rows("seoul"))
    assert not compare_sensitivity("seoul", data[:9])["complete"]
    with pytest.raises(ValueError, match="날짜"):
        compare_sensitivity("seoul", data[:-1])
    with pytest.raises(ValueError, match="중복"):
        compare_sensitivity("seoul", [*data, data[0]])
    with pytest.raises(ValueError, match="조건"):
        compare_sensitivity("seoul", [dict(data[-1], supply_percent=60)])
    with pytest.raises(ValueError, match="전체 표본"):
        compare_sensitivity("seoul", [dict(data[-1], full={})])
    data[-1]["full"]["return"]["failures"] = 1
    with pytest.raises(ValueError, match="분모"):
        compare_sensitivity("seoul", data)
