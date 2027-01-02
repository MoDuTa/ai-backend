"""원본 분모·재시도·미결·정산과 사전 기준을 합성 표본으로 검산한다."""

import json
from copy import deepcopy
from dataclasses import asdict, replace
from datetime import date, datetime, timedelta

import pytest

from ai_backend.rebalancing.contracts import (
    CenterState,
    Mileage,
    NetworkSnapshot,
    StationAction,
    StationState,
)
from ai_backend.rebalancing.date_split import DateRole, load_registered_split
from ai_backend.rebalancing.engine import (
    CitizenResponse,
    EventKind,
    ReturnOption,
    SimulationEngine,
    Trip,
)
from ai_backend.rebalancing.engine.budget import KST
from ai_backend.rebalancing.evaluation.day import run_day
from ai_backend.rebalancing.evaluation.independent_metrics import (
    BATCH_SCHEMA,
    POLICIES,
    SAFETY_CHECKS,
    SampleCollector,
    aggregate_days,
    common_day,
)
from ai_backend.rebalancing.evaluation.p68 import Criteria
from ai_backend.rebalancing.policies import NoMileage

AT = datetime(2025, 1, 3, tzinfo=KST)
DAY = AT.date().isoformat()
SAFE = dict.fromkeys(SAFETY_CHECKS, True)
CRITERIA = Criteria(1, 0.5, 0.8, 0.8, 10, 1, 10000, 12)


def _engine(*, region="seoul", stock=0, trips=True):
    initial = NetworkSnapshot(
        AT,
        (
            StationState("a", "1", 10, stock, True),
            StationState("b", "2", 10, 5, True),
        ),
        (CenterState("1"), CenterState("2")),
    )
    requested = [
        Trip(
            "private-morning",
            AT + timedelta(hours=8),
            AT + timedelta(hours=8, minutes=15),
            "a",
            "b",
        ),
        Trip(
            "private-afternoon",
            AT + timedelta(hours=15),
            AT + timedelta(hours=15, minutes=15),
            "b",
            "a",
        ),
    ]
    return SimulationEngine(
        initial,
        requested if trips else (),
        response=CitizenResponse(region=region, seed=1),
        policy=NoMileage(),
    )


def _day(policy, *, terminal=True, **kw):
    engine = _engine(**kw)
    collector = SampleCollector(engine)
    report = run_day(engine, mock=False, on_step=collector.on_step, terminal=terminal)
    return collector.finish(report, day=DAY, seed=1, policy=policy)


def test_separate_denominators_and_original_areas():
    samples = [_day("B"), _day("E0-A", stock=3), _day("C")]
    rows = common_day(samples)
    assert [r["policy"] for r in rows] == list(POLICIES)
    assert [r["rental_attempts"] for r in rows] == [2, 2, 2]
    assert [r["rental_failures"] for r in rows] == [1, 1, 0]
    assert [r["return_attempts"] for r in rows] == [1, 1, 1]
    assert [r["requests"] for r in rows] == [2, 2, 2]
    assert [r["abandonments"] for r in rows] == [1, 1, 0]
    assert rows[-1]["full"]["return"]["known"] == 2
    assert rows[1]["by_center"]["1"]["rental_failures"] == 1
    assert rows[1]["peak"]["rental_failures"] == 1
    result = aggregate_days(rows, expected=[(DAY, 1)], criteria=CRITERIA, safety=SAFE)
    assert result["judgment"]["verdict"] == "보류"
    assert result["change"]["rental_rate_pp"] == -50
    assert result["center_changes"]["1"]["rental_rate_pp"] == -100
    assert "private-" not in json.dumps([result, rows], allow_nan=False)


def test_missing_inventory_is_not_zero_or_failure():
    rows = common_day([_day("B"), _day("C", stock=None), _day("E0-A")])
    assert all(row["rental_attempts"] == 1 for row in rows)
    assert not any(row["rental_failures"] for row in rows)
    assert rows[1]["full"]["rental"]["unknown"] == 1
    assert rows[1]["excluded_requests"] > 0


@pytest.mark.parametrize("retry,compete", [(True, True), (True, False), (False, True)])
def test_midnight_walk_is_observed_once_and_retry_not_a_new_request(retry, compete):
    from ai_backend.rebalancing.evaluation.independent_overlap import (
        _full_counts,
        _metrics,
    )

    minute = timedelta(minutes=1)
    initial = NetworkSnapshot(
        AT - 10 * minute,
        tuple(
            StationState(k, "1", 5, stock, True)
            for k, stock in (("a", int(not retry)), ("b", 0), ("c", 1))
        ),
        (CenterState("1"),),
    )
    config = {
        "response": CitizenResponse(intercept=100, awareness=1, seed=1),
        "return_options": {"a": [ReturnOption.from_meters("c", 100)]},
    }
    before = SimulationEngine(
        initial, [Trip("ride", AT - minute, AT + 4 * minute, "a", "b")], **config
    )
    before.step({} if retry else {"c": StationAction(Mileage.RENTAL_100)})
    assert len(before.walk_opening.rentals) == 1
    engine = SimulationEngine(
        before.snapshot,
        [Trip("compete", AT, AT + minute, "c", "b")] if compete else [],
        walk_opening=before.walk_opening,
        mileage_opening=before.mileage_state,
        **config,
    )
    collector = SampleCollector(engine)
    report = run_day(engine, mock=False, on_step=collector.on_step, terminal=False)
    item = collector.finish(report, day=DAY, seed=1, policy="B")
    full = item.meta["full"]
    assert full["carried_retry_abandonments"] == int(retry and compete)
    assert full["carried_retry_successes"] == int(retry and not compete)
    assert full["rental"]["known"] == int(compete) + int(not retry)
    assert full["rental"]["original"] == full["rental"]["known"]
    assert full["rental"]["not_attempted"] == 0
    assert full["abandoned"] == int(not retry)
    counts = _full_counts(item.meta)
    assert counts["rental_attempts"] == full["rental"]["known"]
    assert counts["requests"] == 1 + int(compete)
    assert counts["abandonments"] == int(compete)
    assert _metrics({(DAY, 1): counts})["abandonment_rate"] == (0.5 if compete else 0)
    assert full["extra_seconds"] == 15
    assert full["extra_meters"] == 20
    assert full["seconds_per_request"] == 15 / full["requests"]
    key = "retry_minutes" if retry else "detour_minutes"
    assert report["reward"]["seoul"][key] * 60 == pytest.approx(15)
    assert not item.meta["terminal"]


@pytest.mark.parametrize(
    ("stock", "requests", "abandonments"),
    [
        (0, 2, [1, 1, 1]),  # 모두 당일 포기
        (1, 2, [1, 1, 0]),  # E0-A만 대여 성공, 반납은 다음 날
        (None, 1, [0, 0, 0]),  # 한 정책에서 대여 결과 미상
    ],
)
def test_common_abandonment_depends_on_rental_not_next_day_return(
    stock, requests, abandonments
):
    trips = [
        Trip("day", AT + timedelta(hours=12), AT + timedelta(hours=13), "b", "b"),
        Trip(
            "late",
            AT + timedelta(hours=23, minutes=59),
            AT + timedelta(days=1, minutes=15),
            "a",
            "b",
        ),
    ]
    samples = []
    for policy in POLICIES:
        initial = _engine(stock=stock if policy == "E0-A" else 0, trips=False).snapshot
        engine = SimulationEngine(
            initial,
            trips,
            response=CitizenResponse(region="seoul", seed=1),
            policy=NoMileage(),
        )
        collector = SampleCollector(engine)
        report = run_day(engine, mock=False, on_step=collector.on_step, terminal=False)
        samples.append(collector.finish(report, day=DAY, seed=1, policy=policy))

    rows = common_day(samples)
    assert [r["abandonments"] for r in rows] == abandonments
    for row in rows:
        assert row["requests"] == requests
        assert row["excluded_requests"] == 2 - requests
        assert row["by_center"]["1"]["requests"] == requests - 1
        assert row["return_attempts"] == 1
        assert row["return_failures"] == 0


@pytest.mark.parametrize("success", [True, False])
def test_overnight_retry_has_one_original_across_both_days(success):
    minute = timedelta(minutes=1)
    start = AT - timedelta(days=1)
    initial = NetworkSnapshot(
        start,
        tuple(
            StationState(k, "1", 10, n, True)
            for k, n in (("a", 0), ("b", 0), ("c", 1), ("d", 4))
        ),
        (CenterState("1"),),
    )
    config = {
        "response": CitizenResponse(intercept=100, awareness=1, seed=1),
        "return_options": {"a": [ReturnOption.from_meters("c", 100)]},
    }
    trips = [
        Trip(
            str(i),
            start + (10 * i + 1) * minute,
            start + (10 * i + 5) * minute,
            "d",
            "b",
        )
        for i in range(4)
    ]
    trips.append(Trip("late", AT - minute, AT + 4 * minute, "a", "b"))
    first, second = [], []
    for policy in POLICIES:
        before = SimulationEngine(initial, trips, **config)
        c = SampleCollector(before)
        report = run_day(before, mock=False, on_step=c.on_step, terminal=False)
        first.append(
            c.finish(report, day=start.date().isoformat(), seed=1, policy=policy)
        )
        assert len(before.walk_opening.rentals) == 1
        # 다음 날 도착 전 재고가 없어진 경우도 추가 대여 요청 없이 검증한다.
        opening = before.snapshot
        if not success:
            opening = replace(
                opening,
                stations=tuple(
                    replace(s, inventory=0) if s.station_no == "c" else s
                    for s in opening.stations
                ),
            )
        engine = SimulationEngine(
            opening,
            [],
            walk_opening=before.walk_opening,
            mileage_opening=before.mileage_state,
            **config,
        )
        c = SampleCollector(engine)
        report = run_day(engine, mock=False, on_step=c.on_step, terminal=False)
        second.append(c.finish(report, day=DAY, seed=1, policy=policy))
    rows = common_day(first) + common_day(second)
    totals = aggregate_days(rows, expected=[(start.date().isoformat(), 1), (DAY, 1)])[
        "metrics"
    ]
    for item in totals.values():
        assert item["full"]["rental"]["original"] == 5
        assert item["full"]["rental"]["not_attempted"] == 0
        assert item["requests"] == 4 and item["excluded_requests"] == 1
        assert item["requests"] / item["full"]["rental"]["original"] == 0.8
        assert item["return_attempts"] == 4 + int(success)


def test_week_end_keeps_pending_first_rental_in_originals():
    class Offer:
        def decide(self, observation):
            return {"b": StationAction(Mileage.RENTAL_100)}

    end = AT + timedelta(days=1)
    engine = SimulationEngine(
        _engine(stock=1, trips=False).snapshot,
        [
            Trip(
                "late", end - timedelta(minutes=1), end + timedelta(minutes=5), "a", "b"
            )
        ],
        response=CitizenResponse(intercept=100, awareness=1, seed=1),
        return_options={"a": [ReturnOption.from_meters("b", 100)]},
        policy=Offer(),
    )
    collector = SampleCollector(engine)
    report = run_day(engine, mock=False, on_step=collector.on_step, terminal=True)
    item = collector.finish(report, day=DAY, seed=1, policy="B")
    rental = item.meta["full"]["rental"]
    assert rental["original"] == rental["pending"] == 1
    assert rental["known"] == rental["not_attempted"] == 0


@pytest.mark.parametrize(
    "case", ["rental", "mixed", "return", "return_retry", "shifted"]
)
def test_two_days_count_each_direction_once(case):
    start = AT - timedelta(days=1)
    minute = timedelta(minutes=1)
    rental = case in ("rental", "mixed", "shifted")
    retry = case == "return_retry"
    initial = NetworkSnapshot(
        start,
        tuple(
            StationState(k, "1", 5, n, True)
            for k, n in (("a", 1), ("b", 5 if retry else 0), ("c", 1), ("d", 1))
        ),
        (CenterState("1"),),
    )
    late = Trip(
        "late",
        AT - (minute if rental else 5 * minute),
        AT + minute if rental and case != "shifted" else AT - timedelta(seconds=10),
        "a",
        "b",
    )

    class Offer:
        def decide(self, observation):
            return {
                "c": StationAction(Mileage.RENTAL_100 if rental else Mileage.RETURN_100)
            }

    def regular(at):
        return [
            Trip(
                f"{at.date()}-{i}",
                at + (10 * i + 1) * minute,
                at + (10 * i + 5) * minute,
                "d",
                "d",
            )
            for i in range(4)
        ]

    first, second = [], []
    for policy in POLICIES:
        config = {
            "response": CitizenResponse(
                region="daejeon", intercept=100, awareness=1, seed=1
            ),
            "return_options": {
                "a" if rental else "b": [ReturnOption.from_meters("c", 100)]
            },
            "policy": NoMileage()
            if retry or (case == "mixed" and policy == "B")
            else Offer(),
        }
        before = SimulationEngine(initial, [*regular(start), late], **config)
        collector = SampleCollector(before)
        report = run_day(before, mock=False, on_step=collector.on_step, terminal=False)
        first.append(
            collector.finish(
                report, day=start.date().isoformat(), seed=1, policy=policy
            )
        )
        walks, rides = before.walk_opening, tuple(before.in_transit.values())
        after = SimulationEngine(
            before.snapshot,
            regular(AT),
            carry_in=rides,
            walk_opening=walks,
            mileage_opening=before.mileage_state,
            **config,
        )
        collector = SampleCollector(
            after, originals=collector.next_originals(rides, walks)
        )
        report = run_day(after, mock=False, on_step=collector.on_step, terminal=True)
        second.append(collector.finish(report, day=DAY, seed=1, policy=policy))
        if retry:
            assert report["retry"]["attempts"] == 1
        else:
            kind = "rental" if rental else "return"
            assert first[-1].meta["full"][kind]["pending"] == int(
                case != "mixed" or policy != "B"
            )

    rows = common_day(first) + common_day(second)
    totals = aggregate_days(rows, expected=[(start.date().isoformat(), 1), (DAY, 1)])[
        "metrics"
    ]
    for result in totals.values():
        assert result["movement_requests"] == 9
        for name in ("rental", "return"):
            assert (
                result["full"][name]["original"] == result["full"][name]["known"] == 9
            )
            assert result["full"][name]["not_attempted"] == 0
        assert result["return_attempts"] == 9
        assert result["return_failures"] == int(retry)
        assert (
            result["requests"] == result["rental_attempts"] == 9 - int(case == "mixed")
        )
        assert result["excluded_requests"] == int(case == "mixed")
        assert result["requests"] / result["full"]["rental"]["original"] >= 0.8


@pytest.mark.parametrize("retry", [True, False])
def test_midnight_return_keeps_original_center_and_only_remaining_travel(retry):
    minute = timedelta(minutes=1)
    initial = NetworkSnapshot(
        AT - 10 * minute,
        tuple(
            StationState(k, k, 3, stock, True)
            for k, stock in zip("ABCD", (1, 0, 1, 2), strict=True)
        ),
        tuple(CenterState(k) for k in "ABCD"),
    )
    config = {
        "response": CitizenResponse(intercept=100, awareness=1, seed=1),
        "return_options": {
            "B": [ReturnOption.from_meters("D", 100)],
            "D": [ReturnOption.from_meters("C", 100)],
        },
    }
    # B → D 도착은 23:59:49. D가 차면 C까지 24초 재이동, 아니면 75초 보행.
    ride = Trip("ride", AT - 9 * minute, AT - timedelta(seconds=35), "A", "B")
    trips = [ride]
    if retry:
        trips.append(
            Trip("fill", AT - 8 * minute, ride.end + timedelta(seconds=5), "C", "D")
        )
    before = SimulationEngine(initial, trips, **config)
    before.step({"D": StationAction(Mileage.RETURN_100)})
    engine = SimulationEngine(
        before.snapshot,
        [],
        carry_in=before.in_transit.values(),
        walk_opening=before.walk_opening,
        mileage_opening=before.mileage_state,
        **config,
    )
    collector = SampleCollector(engine)
    report = run_day(engine, mock=False, on_step=collector.on_step, terminal=False)
    item = collector.finish(report, day=DAY, seed=1, policy="B")
    full = item.meta["full"]
    city = report["reward"]["seoul"]
    assert full["extra_seconds"] == pytest.approx(
        60 * (city["retry_minutes"] + city["detour_minutes"])
    )
    assert full["requests"] == int(retry)
    if retry:
        source = item.sample.source
        assert (
            source.centers[source.group[EventKind.RETURN][source.index["ride"]]] == "B"
        )
        assert full["extra_seconds"] >= 13
    else:
        assert full["extra_seconds"] == 64
        assert full["extra_meters"] == pytest.approx(64 / 0.75)


@pytest.mark.parametrize("walker", ["B", "E0-A"])
def test_cross_midnight_walk_keeps_common_return_and_original_peak(walker):
    minute = timedelta(minutes=1)
    initial = NetworkSnapshot(
        AT - timedelta(days=1),
        tuple(StationState(k, k, 5, 1, True) for k in "abc"),
        tuple(CenterState(k) for k in "abc"),
    )
    config = {
        "response": CitizenResponse(intercept=100, awareness=1, seed=1),
        "return_options": {"a": [ReturnOption.from_meters("c", 100)]},
    }
    samples = []
    for policy in POLICIES:
        trip = Trip("ride", AT - minute, AT + timedelta(hours=6, minutes=59), "a", "b")
        before = SimulationEngine(initial, [trip], **config)
        previous = SampleCollector(before)
        for _ in range(143):
            before.step({})
        before.step(
            {"c": StationAction(Mileage.RENTAL_100)} if policy == walker else {}
        )
        rides, walks = tuple(before.in_transit.values()), before.walk_opening
        engine = SimulationEngine(
            replace(initial, at=AT),
            [],
            carry_in=rides,
            walk_opening=walks,
            mileage_opening=before.mileage_state,
            **config,
        )
        collector = SampleCollector(
            engine, originals=previous.next_originals(rides, walks)
        )
        report = run_day(engine, mock=False, on_step=collector.on_step, terminal=False)
        samples.append(collector.finish(report, day=DAY, seed=1, policy=policy))
    for row in common_day(samples):
        assert row["rental_attempts"] == row["requests"] == 0
        assert row["return_attempts"] == row["by_center"]["b"]["return_attempts"] == 1
        assert row["peak"]["return_attempts"] == 0
        assert row["excluded_requests"] == int(row["policy"] == walker)
    samples[-1].sample.source.group[EventKind.RETURN][0] = 0
    with pytest.raises(ValueError, match="권역"):
        common_day(samples)


def test_sensitivity_pair_and_unfinalized_ledger():
    pair = ("C", "E0-A")
    samples = [_day(policy, terminal=False, trips=False) for policy in pair]
    with pytest.raises(ValueError, match="누락"):
        common_day(samples)
    rows = common_day(samples, policies=pair)
    assert not rows[0]["terminal"] and rows[0]["unsettled_trips"] is None
    assert rows[0]["settled"] is None
    result = aggregate_days(rows, expected=[(DAY, 1)], policies=pair)
    assert result["metrics"]["C"]["rental_rate"] is None
    assert result["change"]["return_rate_pp"] is None
    assert result["judgment"]["verdict"] == "보류"


def test_zero_points_does_not_close_unreturned_ride():
    from ai_backend.rebalancing.evaluation.independent_metrics import settlement_status

    start = _engine(stock=1, trips=False).snapshot
    trip = Trip(
        "late",
        AT + timedelta(hours=23, minutes=59),
        AT + timedelta(days=1, minutes=25),
        "a",
        "b",
    )
    engine = SimulationEngine(
        start,
        [trip],
        settlement_minutes=20,
        response=CitizenResponse(seed=1),
        policy=NoMileage(),
    )
    collector = SampleCollector(engine)
    report = run_day(engine, mock=False, on_step=collector.on_step, terminal=True)
    row = collector.finish(report, day=DAY, seed=1, policy="B").meta
    assert (row["unsettled_trips"], row["unsettled_points"], row["settled"]) == (
        1,
        0,
        False,
    )
    assert settlement_status(row) == "운행 미결"
    assert row["full"]["movement_requests"] == 1


@pytest.mark.parametrize("return_day", [0, 3, 7, 8])
def test_week_opening_carry_counts_once_for_movement(return_day):
    minute = timedelta(minutes=1)
    ride = Trip(
        "opening", AT - minute, AT + timedelta(days=return_day) + minute, "a", "b"
    )
    initial = _engine(stock=1, trips=False).snapshot
    options = {"carry_in": [ride]}
    originals = None
    rows, expected = [], []
    for i in range(7):
        day = initial.at.date().isoformat()
        expected.append((day, 1))
        engine = SimulationEngine(
            initial, [], **options, response=CitizenResponse(seed=1), policy=NoMileage()
        )
        collector = SampleCollector(engine, originals=originals)
        report = run_day(engine, mock=False, on_step=collector.on_step, terminal=i == 6)
        item = collector.finish(report, day=day, seed=1, policy="B")
        full = item.meta["full"]
        # 일별 시도는 반납일에만, 기간 이동시간 분모는 시작일에만 집계한다.
        assert full["requests"] == full["return"]["original"] == int(i == return_day)
        assert full["rental"]["original"] == 0
        assert full["movement_requests"] == int(i == 0)
        assert full["opening_only_movements"] == int(i == 0 and return_day > 0)
        rows.extend(
            common_day(
                [replace(item, meta={**item.meta, "policy": p}) for p in POLICIES]
            )
        )
        if i < 6:
            initial = engine.snapshot
            rides, walks = tuple(engine.in_transit.values()), engine.walk_opening
            options = {
                "carry_in": rides,
                "walk_opening": walks,
                "mileage_opening": engine.mileage_state,
            }
            originals = collector.next_originals(rides, walks)

    totals = aggregate_days(rows, expected=expected)["metrics"]
    for metrics in totals.values():
        assert metrics["movement_requests"] == 1
        assert metrics["seconds_per_request"] == 0
        assert metrics["return_attempts"] == int(return_day < 7)
    rows[0]["full"]["movement_requests"] += 1
    with pytest.raises(ValueError, match="원 운행 수"):
        aggregate_days(rows, expected=expected)


def test_refuse_bad_joins_and_missing_day():
    a, b, c = (_day(p) for p in POLICIES)
    with pytest.raises(ValueError, match="중복"):
        common_day([a, b, b])
    with pytest.raises(ValueError, match="지역"):
        common_day([a, b, _day("E0-A", region="daejeon")])
    with pytest.raises(ValueError, match="원 운행"):
        common_day([a, b, _day("E0-A", trips=False)])
    rows = common_day([a, b, c])
    with pytest.raises(ValueError, match="누락"):
        aggregate_days(rows, expected=[(DAY, 1), (DAY, 2)])
    with pytest.raises(ValueError, match="중복"):
        aggregate_days(rows + rows, expected=[(DAY, 1)])
    rows[-1]["rental_attempts"] += 1
    with pytest.raises(ValueError, match="공통 분모"):
        aggregate_days(rows, expected=[(DAY, 1)])


def _expected_dates(region):
    days = load_registered_split(region).dates(DateRole.VALIDATION)
    return [
        (d.isoformat(), 1)
        for d in days
        if d.month in (1, 9 if region == "seoul" else 8)
    ]


def _period(region):
    expected = _expected_dates(region)
    originals = common_day([_day(p, region=region) for p in POLICIES])
    rows = []
    for i, (day, _) in enumerate(expected):
        for original in originals:
            row = deepcopy(original)
            row.update(
                day=day,
                terminal=i % 7 == 6,
                approved_points=0 if row["policy"] == "B" else 1000,
                distance_m=10000,
                work_seconds=1000,
            )
            rows.append(row)
    return rows, expected


def _judge(rows, expected, safety=SAFE):
    return aggregate_days(rows, expected=expected, safety=safety, criteria=CRITERIA)[
        "judgment"
    ]


@pytest.mark.parametrize("trips,points", [(0, 0), (1, 0), (1, 100)])
def test_terminal_settlement_controls_costs_and_judgment(trips, points):
    from ai_backend.rebalancing.evaluation.independent_comparison import _costs
    from ai_backend.rebalancing.evaluation.independent_metrics import settlement_status

    rows, expected = _period("seoul")
    for i, row in enumerate(rows):
        row.update(
            input_hash="a" * 64, source_hash="b" * 64, replay_id=f"r-{i}", model_id=None
        )
        if row["policy"] == "E0-A":
            row["approved_points"] = 900
        if not row["terminal"]:
            row.update(
                settled=None,
                unsettled_trips=None,
                unsettled_points=None,
                pending_trips=1,
            )
            assert settlement_status(row) == "이월"
    rows[-1].update(unsettled_trips=trips, unsettled_points=points, settled=not trips)
    verdict = _judge(rows, expected)["verdict"]
    assert verdict == ("보류" if trips else "통과")
    costs = _costs(rows, expected, "seoul", "baseline", verdict)
    if points:
        assert costs == []
    else:
        assert len(costs) == 12
        assert all(row["provisional"] is bool(trips) for row in costs)
        if trips:
            assert all(row["cost_result"] == "참고용 · 운행 미결" for row in costs)


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_efficiency_and_evidence_gates(region):
    rows, expected = _period(region)
    assert len(rows) == 42
    assert _judge(rows, expected)["verdict"] == "미통과"
    for row in rows:
        if row["policy"] == "E0-A":
            row["approved_points"] = 900
    result = _judge(rows, expected)
    assert result["verdict"] == "통과" and result["B"] and not result["A"]
    for safety in [None, {}, SAFE | {"peak": False}, SAFE | {"registration": 1}]:
        assert _judge(rows, expected, safety)["verdict"] == "보류"
    rows[-1]["settled"] = False
    assert _judge(rows, expected)["verdict"] == "보류"


def test_unbiased_total_and_service_threshold():
    rows, expected = _period("seoul")
    for i, row in enumerate(rows):
        # 첫날 분모가 나머지 날보다 커서 단순 일평균과 다르다.
        count = 1000 if i < 3 else 100
        failures = count // 5
        if row["policy"] == "E0-A":
            failures = failures * 95 // 100
            row["distance_m"] = 11000
        row.update(
            rental_attempts=count,
            rental_failures=failures,
            requests=count,
            abandonments=1,
        )
        row["full"]["rental"]["original"] = count
        row["by_center"]["1"].update(
            rental_attempts=count,
            rental_failures=failures,
            requests=count,
            abandonments=1,
        )
    assert _judge(rows, expected)["A"]
    rows[-1]["distance_m"] += 1
    assert _judge(rows, expected)["verdict"] == "미통과"
    rows[-1]["rental_failures"] += 5
    result = aggregate_days(rows, expected=expected)
    assert result["metrics"]["E0-A"]["rental_rate"] == pytest.approx(
        (190 + 19 * 13 + 5) / 2300
    )


def test_zero_cannot_earn_relative_improvement():
    rows, expected = _period("daejeon")
    for row in rows:
        row.update(rental_failures=0, approved_points=0, distance_m=0)
    result = _judge(rows, expected)
    assert result["verdict"] == "보류"
    assert not result["A"] and not result["B"]


def test_mixed_hash_or_condition_denied_and_weekly_settlement_required():
    rows, expected = _period("seoul")
    rows[0]["input_hash"] = "other"
    with pytest.raises(ValueError, match="해시"):
        aggregate_days(rows, expected=expected)
    del rows[0]["input_hash"]
    rows[-1]["condition"] = "extra"
    with pytest.raises(ValueError, match="민감도"):
        aggregate_days(rows, expected=expected)
    del rows[-1]["condition"]
    rows[-1]["terminal"] = False
    assert _judge(rows, expected)["verdict"] == "보류"


@pytest.mark.parametrize("field", ["return_failures", "abandonments"])
def test_preview_checks_both_protections_even_before_safety_review(field):
    rows, expected = _period("seoul")
    for row in rows:
        row.update(
            rental_attempts=100,
            requests=100,
            return_attempts=100,
            rental_failures=10,
            abandonments=0,
        )
        if row["policy"] == "E0-A":
            row.update(rental_failures=8, approved_points=900)
    assert _judge(rows, expected, safety=None)["candidate_service"]
    assert _judge(rows, expected, safety=None)["candidate_efficiency"]
    for row in rows:
        if row["policy"] == "E0-A":
            row[field] += 1
    preview = _judge(rows, expected, safety=None)
    assert not preview["candidate_service"] and not preview["candidate_efficiency"]
    assert _judge(rows, expected)["verdict"] == "미통과"


def _review_input(region, base=None):
    from dataclasses import asdict

    from ai_backend.rebalancing.evaluation.independent_overlap import (
        _CASES,
        compare_sensitivity,
    )

    if base is None:
        base, _ = _period(region)
    rows = []
    for case, (supply, delay, stock) in _CASES[region].items():
        for row in base:
            if case != "baseline" and row["policy"] == "B":
                continue
            rows.append(
                dict(
                    deepcopy(row),
                    condition=case,
                    supply_percent=supply,
                    delay_percent=delay,
                    stock=stock,
                )
            )
    info = {
        "region": region,
        "purpose": "main",
        "criteria": asdict(CRITERIA),
        "seed": 1,
        "split": {},
    }
    reg = {**info, "sha256": "a" * 64}
    batch = {
        **info,
        "schema": BATCH_SCHEMA,
        "batch_id": "c" * 32,
        "phase": "validation",
        "preflight_sha256": reg["sha256"],
        "model_id": "test",
        "rows": rows,
        "sensitivity": compare_sensitivity(region, rows),
    }
    return batch, reg


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
@pytest.mark.parametrize("both_detour", [False, True], ids=["model-only", "both"])
def test_midnight_detour_keeps_one_trip_denominator_and_movement_limit(
    region, both_detour
):
    from ai_backend.rebalancing.evaluation import independent_review as review
    from ai_backend.rebalancing.evaluation.independent_metrics import (
        MATRIX_POLICIES,
        common_matrix,
    )

    class Offer(NoMileage):
        def decide(self, observation):
            return super().decide(observation) | {
                "c": StationAction(Mileage.RETURN_100)
            }

    # 두 검증 주간에 각 6회, 우회한 정책의 반납은 다음 날로 밀린다.
    # C도 우회하는 경우 주마다 2건을 더해 평균 차이가 정확히 10초가 되게 한다.
    expected = _expected_dates(region)
    rows = []
    carry = {}
    matrix_rows, movement_carry = [], {}
    for i, (day, seed) in enumerate(expected):
        at = datetime.fromisoformat(day).replace(tzinfo=KST)
        end = at + timedelta(days=1)
        terminal = i % 7 == 6
        trips = [
            Trip(
                f"{day}-{n}",
                at + timedelta(hours=n),
                at + timedelta(hours=n, minutes=5),
                "a",
                "a",
            )
            for n in range(9 if both_detour and i % 7 == 0 else 7)
        ]
        if not terminal:
            trips.append(
                Trip(
                    day,
                    end - timedelta(minutes=5),
                    end - timedelta(seconds=10),
                    "a",
                    "b",
                )
            )
        samples = []
        for policy in POLICIES:
            initial = NetworkSnapshot(
                at,
                tuple(StationState(k, "1", 20, 10, True) for k in "abc"),
                (CenterState("1"),),
            )
            options, originals = carry.get(policy, ({}, None))
            detour = policy == "E0-A" or (both_detour and policy == "C")
            meters = 196 if both_detour and policy == "E0-A" else 100
            engine = SimulationEngine(
                initial,
                trips,
                **options,
                policy=Offer() if detour else NoMileage(),
                return_options={"b": [ReturnOption.from_meters("c", meters)]},
                response=CitizenResponse(
                    region=region, intercept=100, awareness=1, seed=seed
                ),
            )
            collector = SampleCollector(engine, originals=originals)
            report = run_day(
                engine, mock=False, on_step=collector.on_step, terminal=terminal
            )
            samples.append(collector.finish(report, day=day, seed=seed, policy=policy))
            if not terminal:
                rides, walks = tuple(engine.in_transit.values()), engine.walk_opening
                carry[policy] = (
                    {
                        "carry_in": rides,
                        "walk_opening": walks,
                        "mileage_opening": engine.mileage_state,
                    },
                    collector.next_originals(rides, walks),
                )
        if terminal:
            carry.clear()
        rows.extend(common_day(samples))
        variants = samples + [
            replace(samples[-1], meta={**samples[-1].meta, "policy": name})
            for name in MATRIX_POLICIES[3:]
        ]
        matrix_rows.extend(common_matrix({"기본": variants}, movement_carry))
        if terminal:
            assert not movement_carry

    # 다른 채택 조건을 만족하도록 비용만 고정한다. 이동시간과 분모는 실제 모의 결과다.
    for row in rows:
        row.update(
            operations_measured=True,
            distance_m=10000,
            approved_points={"B": 0, "C": 1000, "E0-A": 900}[row["policy"]],
        )
    model_rows = [r["full"] for r in rows if r["policy"] == "E0-A"]
    movements = 114 if both_detour else 110
    model_seconds = 2328 if both_detour else 1188
    combined = [r for r in matrix_rows if r["policy"] == "T+E0-A"]
    assert sum(r["requests"] for r in combined) == movements
    assert sum(r["common_extra_seconds"] for r in combined) == model_seconds
    base_seconds = 1188 if both_detour else 0
    assert sum(r["requests"] for r in model_rows) == movements + 12
    assert sum(r["extra_seconds"] for r in model_rows) == model_seconds
    assert (
        sum(r["full"]["extra_seconds"] for r in rows if r["policy"] == "C")
        == base_seconds
    )
    batch, reg = _review_input(region, rows)
    boundary = (model_seconds - base_seconds) / movements
    for limit, verdict in (
        (boundary - 0.000001, "보류"),
        (boundary, "통과"),
        (boundary + 0.000001, "통과"),
    ):
        result = aggregate_days(
            rows,
            expected=expected,
            safety=SAFE,
            criteria=replace(CRITERIA, max_extra_seconds=limit),
        )
        assert result["metrics"]["E0-A"]["seconds_per_request"] == pytest.approx(
            model_seconds / movements
        )
        assert all(
            m["movement_requests"] == movements for m in result["metrics"].values()
        )
        assert result["judgment"]["verdict"] == verdict
        batch["criteria"]["max_extra_seconds"] = limit
        reg["criteria"]["max_extra_seconds"] = limit
        evidence = review.review_template(batch)
        evidence["reviewer"] = "synthetic"
        for item in evidence["checks"].values():
            item.update(passed=True, evidence="fixture")
        assert review._review(batch, evidence, reg)["judgment"]["verdict"] == verdict


@pytest.mark.parametrize(
    "region,condition,policy,day_index",
    [
        ("seoul", "delay_30", "E0-A", 13),
        ("daejeon", "stock_7", "E0-A", 13),
        ("seoul", "supply_60", "C", 6),
        ("daejeon", "stock_3", "C", 5),
        ("seoul", "baseline", "B", 6),
    ],
)
def test_every_policy_needs_both_weekly_boundaries(
    region, condition, policy, day_index
):
    from ai_backend.rebalancing.evaluation import independent_review as review
    from ai_backend.rebalancing.evaluation.independent_comparison import _costs
    from ai_backend.rebalancing.evaluation.independent_metrics import BOUNDARY_MISMATCH
    from ai_backend.rebalancing.evaluation.independent_overlap import (
        compare_sensitivity,
    )

    batch, reg = _review_input(region)
    for row in batch["rows"]:
        if row["policy"] == "E0-A":
            row["approved_points"] = 900
    batch["sensitivity"] = compare_sensitivity(region, batch["rows"])

    def approved():
        evidence = review.review_template(batch)
        evidence["reviewer"] = "synthetic"
        for item in evidence["checks"].values():
            item.update(passed=True, evidence="fixture")
        return review._review(batch, evidence, reg)["judgment"]

    assert approved()["verdict"] == "통과"
    case = [r for r in batch["rows"] if r["condition"] == condition]
    days = [r for r in case if r["policy"] == policy]
    expected = [(r["day"], r["seed"]) for r in days]
    target = days[day_index]
    target["terminal"] = not target["terminal"]
    if not target["terminal"]:
        target.update(settled=None, unsettled_points=None, unsettled_trips=None)
    result = approved()
    assert result["verdict"] == "보류" and not result["A"] and not result["B"]
    assert result["reason"] == BOUNDARY_MISMATCH
    assert result["invalid_boundaries"] == [condition]
    assert _costs(case, expected, region, condition, "보류") == []
    report = aggregate_days(
        case,
        expected=expected,
        policies=POLICIES if condition == "baseline" else POLICIES[1:],
        criteria=CRITERIA,
    )
    assert report["judgment"]["reason"] == BOUNDARY_MISMATCH


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_review_cannot_override_adverse_service_reversal(region):
    from ai_backend.rebalancing.evaluation import independent_review as review
    from ai_backend.rebalancing.evaluation.independent_overlap import (
        compare_sensitivity,
    )

    batch, reg = _review_input(region)
    for row in batch["rows"]:
        if row["policy"] == "E0-A":
            row["approved_points"] = 900
            row["full"]["rental"]["failures"] = (
                0 if row["condition"] == "baseline" else 2
            )

    def approved():
        batch["sensitivity"] = compare_sensitivity(region, batch["rows"])
        evidence = review.review_template(batch)
        evidence["reviewer"] = "synthetic"
        for item in evidence["checks"].values():
            item.update(passed=True, evidence="fixture")
        return review._review(batch, evidence, reg)["judgment"]

    result = approved()
    assert result["verdict"] == "보류" and not result["B"]
    assert {r["metric"] for r in result["service_reversals"]} == {"rental_failure_rate"}
    for row in batch["rows"]:
        if row["policy"] == "E0-A" and row["condition"] != "baseline":
            row["full"]["rental"]["failures"] = 0
            row["approved_points"] = 1100
    assert approved()["verdict"] == "통과"  # 비용 반전은 별도 경제성 진단이다.
    batch["rows"][-1].update(unsettled_trips=1, unsettled_points=0, settled=False)
    pending = approved()
    assert pending["verdict"] == "보류"
    assert pending["unsettled"][0]["condition"] != "baseline"
    for schema in (1, 2, 3, 4, 5, 6, 7, 8):
        with pytest.raises(ValueError, match="조회 전용"):
            review.review_template(dict(batch, schema=schema))


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_review_bound_to_analysis_and_registered_thresholds(
    region, monkeypatch, tmp_path, capsys
):
    from ai_backend.rebalancing.evaluation import independent_review as review

    batch, reg = _review_input(region)
    evidence = review.review_template(batch)
    with pytest.raises(ValueError, match="검토자"):
        review._review(batch, evidence, reg)
    evidence["reviewer"] = "synthetic"
    for entry in evidence["checks"].values():
        entry.update(passed=True, evidence="fixture")
    assert review._review(batch, evidence, reg)["judgment"]["verdict"] == "미통과"
    with pytest.raises(ValueError, match="체크섬"):
        review._review(dict(batch, model_id="other"), evidence, reg)
    with pytest.raises(ValueError, match="사전 등록"):
        review._review(batch, evidence, dict(reg, seed=2))
    evidence["checks"]["direction"]["passed"] = False
    assert review._review(batch, evidence, reg)["judgment"]["verdict"] == "보류"
    monkeypatch.setattr(review, "read_batch", lambda *_: batch)
    monkeypatch.setattr(review, "preregistration", lambda *_: tmp_path)
    monkeypatch.setattr(review, "load_independent_preflight", lambda *a, **kw: reg)
    args = [region, batch["batch_id"]]
    review.main(args)
    assert json.loads(capsys.readouterr().out) == review.review_template(batch)
    path = tmp_path / "review.json"
    path.write_text(json.dumps(evidence), encoding="utf8")
    review.main(args + ["--review", str(path)])
    assert json.loads(capsys.readouterr().out)["judgment"]["verdict"] == "보류"
    batch["purpose"] = "development"
    with pytest.raises(SystemExit):
        review.main(args)


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_full_matrix_uses_both_validation_weeks(region):
    """한 날짜의 합성 표본을 복제해 14일 집계와 마지막 날 누락 차단을 검사한다."""
    from ai_backend.rebalancing.evaluation.independent_comparison import _matrix_results
    from ai_backend.rebalancing.evaluation.independent_metrics import (
        MATRIX_POLICIES,
        common_matrix,
    )
    from ai_backend.rebalancing.evaluation.policy_analysis import PAIRS
    from ai_backend.rebalancing.resource_scenario import ResourceScenario

    scenario = ResourceScenario(region)
    samples = [_day(p, region=region, stock=3) for p in MATRIX_POLICIES]
    template = list(common_matrix({scenario.label: samples}))
    rows = []
    for i, (day, seed) in enumerate(_expected_dates(region)):
        for original in template:
            row = deepcopy(original)
            policy = row["policy"]
            row["full"]["application_rate"] = 1
            row.update(
                day=day,
                seed=seed,
                terminal=i % 7 == 6,
                operations_measured=True,
                available_peak=1,
                active_peak=1,
                empty_minutes=0,
                excess_minutes=0,
                input_hash="a" * 64,
                source_hash="b" * 64,
                replay_id=f"{day}-{policy}",
                model_id="truck"
                if policy.startswith("T")
                else "e"
                if policy == "E0-A"
                else None,
            )
            rows.append(row)
    batch = {
        "region": region,
        "criteria": asdict(CRITERIA),
        "seed": 1,
        "matrix": {scenario.label: asdict(scenario)},
        "sweep": "selected",
        "model_id": "e",
        "truck_model": {"run_id": "truck"},
        "rows": rows,
    }
    result = _matrix_results(batch)
    # 구판 비교표의 지역·편성·수락 배율 3개 키는 조회만 유지한다.
    legacy = deepcopy(batch)
    legacy["schema"] = "policy-matrix-v3"
    legacy["matrix"][scenario.label].pop("behavior")
    assert _matrix_results(legacy) == result
    with pytest.raises(ValueError, match="실험 설정"):
        _matrix_results({**legacy, "schema": "policy-matrix-v4"})
    assert len(rows) == 84
    assert any(
        (pair["base"], pair["policy"]) == ("C", "T0")
        for pair in result["analysis"]["pairs"]
    )
    if region == "seoul":
        assert result["analysis"]["min_tested_staffing"]["T0"] == 100
    assert len(result["analysis"]["pairs"]) == len(PAIRS)
    assert all(p["screen"] == "허용 범위" for p in result["analysis"]["pairs"])
    assert len(result["costs"]) == len(PAIRS) * (4 if region == "seoul" else 1)
    if region == "seoul":
        batch["sweep"] = "staffing"
        original_rows = rows.copy()
        for percent in (90, 80, 70):
            reduced = ResourceScenario(region, percent)
            batch["matrix"][reduced.label] = asdict(reduced)
            for row in original_rows:
                rows.append(
                    dict(
                        row,
                        condition=reduced.label,
                        replay_id=f"{percent}-{row['replay_id']}",
                        distance_m=13000 if row["policy"] == "T0" else 0,
                    )
                )
        staffing = _matrix_results(batch)["analysis"]["min_tested_staffing"]
        assert staffing["T0"] == 100
        assert staffing["T"] == 70
    rows.pop()
    with pytest.raises(ValueError, match="누락"):
        _matrix_results(batch)


def _matrix_sample_days(*, second_center=False):
    """100건 중 마지막 10건은 첫 번째 정책에서만 관측할 수 없다."""
    from ai_backend.rebalancing.evaluation.independent_metrics import (
        MATRIX_POLICIES,
        common_matrix,
    )
    from ai_backend.rebalancing.evaluation.request_samples import RENT, RETURN, UNKNOWN

    initial = NetworkSnapshot(
        AT,
        (
            StationState("a", "1", 200, 110, True),
            StationState("b", "2", 200, 110, True),
        ),
        (CenterState("1"), CenterState("2")),
    )
    trips = []
    for n in range(100):
        station = "b" if second_center and n >= 90 else "a"
        trips.append(
            Trip(
                f"{n:03}",
                AT + timedelta(hours=8),
                AT + timedelta(hours=8, minutes=15),
                station,
                station,
            )
        )
    engine = SimulationEngine(
        initial,
        trips,
        response=CitizenResponse(region="seoul", seed=1),
        policy=NoMileage(),
    )
    collector = SampleCollector(engine)
    report = run_day(engine, mock=False, on_step=collector.on_step, terminal=True)
    sample = collector.finish(report, day=DAY, seed=1, policy="B")
    samples = []
    for name in MATRIX_POLICIES:
        day = deepcopy(sample)
        day.meta.update(policy=name, operations_measured=True)
        day.meta["full"]["application_rate"] = 1
        if name == "B":
            for kind, label in ((RENT, "rental"), (RETURN, "return")):
                day.sample.first[kind][90:] = UNKNOWN
                day.meta["full"][label].update(known=90, unknown=10, coverage=0.9)
        if name == "T+E0-A":
            day.sample.seconds[90:] = 120
            day.meta["full"]["extra_seconds"] = 1200
        samples.append(day)
    expected = _expected_dates("seoul")
    return {
        row["policy"]: [
            deepcopy(dict(row, day=d, terminal=i % 7 == 6))
            for i, (d, _) in enumerate(expected)
        ]
        for row in common_matrix({"기본": samples})
    }


def test_matrix_requires_evidence_only_for_centers_with_demand():
    from ai_backend.rebalancing.evaluation.independent_metrics import _metrics
    from ai_backend.rebalancing.evaluation.policy_analysis import _compare

    def check(days):
        left, right = days["C"], days["T"]
        return _compare(
            _metrics(left),
            _metrics(right),
            left,
            right,
            replace(CRITERIA, min_count=1000, min_coverage=0.8),
            _expected_dates("seoul"),
        )

    assert check(_matrix_sample_days())["screen"] == "허용 범위"
    days = _matrix_sample_days(second_center=True)
    metrics = _metrics(days["T"])
    assert metrics["requests"] == 1260
    assert metrics["by_center"]["2"]["rental_original"] == 140
    assert metrics["by_center"]["2"]["requests"] == 0
    result = check(days)
    assert result["screen"] == "보류"
    assert result["reason"] == "권역 2 · 대여 공통 표본 없음"


def test_matrix_movement_only_scores_common_requests():
    from ai_backend.rebalancing.evaluation.independent_metrics import _metrics
    from ai_backend.rebalancing.evaluation.policy_analysis import _compare

    days = _matrix_sample_days()
    left, right = days["T0"], days["T+E0-A"]
    criteria = replace(CRITERIA, min_count=1000, min_coverage=0.8)

    def check():
        return _compare(
            _metrics(left),
            _metrics(right),
            left,
            right,
            criteria,
            _expected_dates("seoul"),
        )

    assert _metrics(right)["requests"] == 1260
    assert _metrics(right)["seconds_per_request"] == 12
    assert check()["extra_seconds"] == 0
    assert check()["screen"] == "허용 범위", check()["reason"]
    for row in right:
        row["common_extra_seconds"] = 90 * 11
    assert check()["reason"] == "추가 이동 시간"


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_policy_analysis_gates(region):
    from ai_backend.rebalancing.evaluation.independent_metrics import (
        MATRIX_POLICIES,
        _metrics,
        common_matrix,
    )
    from ai_backend.rebalancing.evaluation.policy_analysis import _compare

    expected = _expected_dates(region)
    template = list(
        common_matrix(
            {"기본": [_day(p, region=region, stock=3) for p in MATRIX_POLICIES]}
        )
    )[1]
    template.update(condition="기본", operations_measured=True)
    template["full"]["application_rate"] = 1
    left = [
        deepcopy(dict(template, day=day, terminal=i % 7 == 6))
        for i, (day, _) in enumerate(expected)
    ]
    right = deepcopy(left)

    def check(criteria=CRITERIA):
        return _compare(
            _metrics(left), _metrics(right), left, right, criteria, expected
        )

    assert check()["screen"] == "허용 범위"
    boundary = replace(CRITERIA, max_km_per_day=128.04)
    right[0]["distance_m"] = 128040
    assert check(boundary)["screen"] == "허용 범위"
    right[0]["distance_m"] += 1
    assert check(boundary)["reason"] == "일 운영량 상한"
    right[0]["rental_failures"] = 1
    right[0]["peak"]["rental_failures"] = 1
    right[0]["by_center"]["1"]["rental_failures"] = 1
    right[0]["approved_points"] = 200
    right[0]["distance_m"] = 1200
    result = check()
    assert result["screen"] == "기준 초과" and result["worst_center"] == "1"
    assert result["worse_days"] == 1 and result["valid_days"] == 14
    assert result["km_saved"] == -1.2 and result["approved_delta"] == 200
    right[-1]["unsettled_points"] = 100
    assert check()["screen"] == "보류"
    right[0]["requests"] += 1
    with pytest.raises(ValueError, match="공통 분모"):
        check()


def test_aggregate_uses_replacement_calendar_instead_of_month_filter(monkeypatch):
    from ai_backend.rebalancing import date_split

    base = load_registered_split("daejeon", "v002")
    first = date(2026, 2, 2)
    change = date_split.WeekReplacement(date(2026, 1, 12), first, "입력 누락")
    rows, expected = _period("daejeon")
    split = date_split.DateSplit(
        base.region,
        "v003",
        base.first,
        base.last,
        tuple(
            date_split.SplitDay(row.day, DateRole.VALIDATION)
            if first <= row.day < first + timedelta(days=7)
            else date_split.SplitDay(row.day, DateRole.EXCLUDED, "대체 주간 경계")
            if row.day in (first - timedelta(days=1), first + timedelta(days=7))
            else row
            for row in base.days
        ),
        base.calendar,
        (change,),
    )
    monkeypatch.setattr(date_split, "load_registered_split", lambda *_: split)
    mapping = dict(
        zip(
            [day for day, _ in expected], map(str, split.comparison_days()), strict=True
        )
    )
    for row in rows:
        row.update(day=mapping[row["day"]], split=split.identity())
    actual = [(mapping[d], seed) for d, seed in expected]
    assert _judge(rows, actual)["verdict"] == "미통과"
    rows[-1]["split"] = base.identity()
    with pytest.raises(ValueError, match="날짜표"):
        _judge(rows, actual)
