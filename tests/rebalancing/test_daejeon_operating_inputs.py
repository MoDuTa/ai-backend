"""타슈 01시 입력을 임시 게시본과 초 단위 성공 사건으로 검사한다."""

import json
from dataclasses import replace
from datetime import date, datetime, time, timedelta

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ai_backend.features.data_versions import checksum
from ai_backend.preprocessing.daejeon_profile_b import make_manifest
from ai_backend.preprocessing.daejeon_rental_profile import profile
from ai_backend.preprocessing.daejeon_srtm import STATION_META
from ai_backend.rebalancing.adapters.daejeon import KST, rental_allowed
from ai_backend.rebalancing.adapters.daejeon_average import OperatingAverage
from ai_backend.rebalancing.adapters.opening import operating_opening
from ai_backend.rebalancing.adapters.recent import RecentHour
from ai_backend.rebalancing.contracts import (
    Demand,
    NetworkSnapshot,
    StationState,
    Usage,
)
from ai_backend.rebalancing.date_split import load_registered_split
from ai_backend.rebalancing.engine import (
    EventKind,
    Opening,
    PriorTrade,
    SimulationEngine,
    Trip,
)
from ai_backend.rebalancing.regions import average_for_split, get_region
from ai_backend.simulation.daejeon import IDENTITY

KEY = "ST0002"
SITE = StationState(KEY, None, 10, 5, True)
MIN = timedelta(minutes=1)
DAY = date(2026, 4, 30)
MID = datetime(2026, 5, 1, tzinfo=KST)


def publish(
    root, day=DAY, *, missing=None, estimate=False, changed=False, delayed=None
):
    area = root / "regions/daejeon"
    identity = area / IDENTITY
    identity.parent.mkdir(parents=True)
    month = pd.Period(day, "M")
    months = [month - 2, month - 1, month]
    pd.DataFrame(
        {
            "snapshot_month": list(map(str, months)),
            "station_no": KEY,
            "model_station_id": ["a", "a", "b" if changed else "a"],
        }
    ).to_parquet(identity)
    identity.with_name("manifest.json").write_text(
        json.dumps({"outputs": {identity.name: {"sha256": checksum(identity)}}})
    )
    meta = area / STATION_META
    meta.parent.mkdir(parents=True)
    checks = {str(m): str(m) + "-hash" for m in months}
    meta.write_text(json.dumps({"region": "daejeon", "trip_checksums": checks}))
    folder = area / "processed/bike/features/rental_profile_b_v2"
    folder.mkdir(parents=True)
    manifest = make_manifest(identity, include_120m=True)
    for m, value in [(month, 1), (month + 1, 2)]:
        end = m.start_time.date()
        start = max(end - timedelta(days=56), months[0].start_time.date())
        slots = [i for i in range(144) if i != missing]
        counts = [0 if estimate and i == 6 else value for i in slots]
        history = pa.table(
            {
                "station_no": [KEY] * len(slots),
                "bucket_start_kst": [
                    datetime.combine(start, time()) + 10 * i * MIN for i in slots
                ],
                "rental_count": counts,
                "return_count": counts,
                "estimated": [n == 0 for n in counts],
            }
        )
        table = profile(history, start, end, include_120m=True)
        path = folder / f"{m}.parquet"
        pq.write_table(table, path)
        manifest["outputs"][str(m)] = {
            "region": "daejeon",
            "basis": manifest["basis"],
            "start": start.isoformat(),
            "end_exclusive": end.isoformat(),
            "sha256": checksum(path),
            "v4_sources": {k: v for k, v in checks.items() if k < str(m)},
            "sources": {
                f"{k}.parquet": v
                for k, v in checks.items()
                if start.strftime("%Y-%m") <= k < str(m)
            },
            "rows": len(table),
            "stations": 1,
        }
    if delayed:
        manifest["outputs"][str(month + 1)]["available_at"] = delayed.isoformat()
    (folder / "manifest.json").write_text(json.dumps(manifest))
    return folder


def snapshot(at):
    return NetworkSnapshot(at, (SITE,), lead_minutes=2)


@pytest.mark.parametrize("usage", ["training", "validation"])
def test_truck_forecast_uses_both_operating_dates(tmp_path, monkeypatch, usage):
    from ai_backend.rebalancing.evaluation import holdout
    from ai_backend.rebalancing.evaluation.supervised import truck_forecast

    calls = []
    monkeypatch.setattr(
        holdout,
        "record_usage",
        lambda days, role, area: calls.append((tuple(days), role, area)),
    )
    inputs = get_region("daejeon").inputs()
    args = (inputs, tmp_path, "daejeon", DAY, usage)
    split = load_registered_split("daejeon", "v002")
    with pytest.raises(ValueError, match="과거 평균 B v2"):
        truck_forecast(object(), *args, split=split)
    assert not calls
    assert isinstance(truck_forecast(None, *args, split=split), OperatingAverage)
    assert calls == [((DAY, MID.date()), usage, "daejeon")]


def test_calendar_selects_only_new_daejeon(tmp_path):
    from ai_backend.rebalancing.adapters.daejeon_average import load_daejeon_average
    from ai_backend.rebalancing.adapters.seoul_average import load_seoul_average

    for region, default in [
        ("seoul", load_seoul_average),
        ("daejeon", load_daejeon_average),
    ]:
        inputs = get_region(region).inputs()
        assert inputs.load_average is default
        old = load_registered_split(region)
        dummy = replace(inputs, load_average=lambda root, day: "legacy")
        assert average_for_split(dummy, old, tmp_path, DAY) == "legacy"
    split = load_registered_split("daejeon", "v002")
    assert isinstance(average_for_split(inputs, split, tmp_path, DAY), OperatingAverage)


@pytest.mark.parametrize(
    ("day", "count"),
    [
        (date(2026, 1, 31), 114),
        (date(2026, 2, 28), 120),
        (date(2024, 2, 29), 120),
        (date(2025, 11, 30), 138),
        (date(2025, 12, 31), 114),
        (DAY, 144),
    ],
)
def test_operating_month_cutoff_and_target_season(tmp_path, day, count, monkeypatch):
    from ai_backend.rebalancing.adapters import daejeon_average as adapter

    publish(tmp_path, day)
    read = []
    original = adapter._read_profile

    def track(root, anchor, month, **kwargs):
        read.append(month)
        return original(root, anchor, month, **kwargs)

    monkeypatch.setattr(adapter, "_read_profile", track)
    predictor = OperatingAverage(tmp_path, day)
    first = datetime.combine(day, time(1), KST)
    midnight = first + timedelta(hours=23)
    assert sum(rental_allowed(first + i * 10 * MIN) for i in range(144)) == count
    assert predictor.covered_slots({KEY}) == (139, 12)
    before = predictor.predict(snapshot(midnight - 10 * MIN), full_plan=True)[KEY]
    after = predictor.predict(snapshot(midnight), full_plan=True)[KEY]
    allowed = rental_allowed(midnight)
    assert before.first_30m == Demand(1 + 2 * allowed, 3)
    assert after.first_30m == Demand(3 * allowed, 3)
    assert after.last_60m == Demand(6 * allowed, 6)
    assert read == [day.replace(day=1)]
    for offset in (10, 50):
        result = predictor.predict(snapshot(midnight + offset * MIN), full_plan=True)[
            KEY
        ]
        assert result.first_30m == Demand(6 * allowed, 6)
        assert result.last_60m == Demand(12 * allowed, 12)
    assert read == [day.replace(day=1), midnight.date()]
    assert predictor.predict(snapshot(midnight), full_plan=True)[KEY] == after
    with pytest.raises(ValueError, match="운영일"):
        predictor.predict(snapshot(first + timedelta(days=1)), full_plan=True)
    with pytest.raises(ValueError, match="마감"):
        predictor.predict(replace(snapshot(first), lead_minutes=0), full_plan=True)


def test_midnight_preparation_and_published_cutoff(tmp_path):
    publish(tmp_path, delayed=MID + 8 * MIN)
    predictor = OperatingAverage(tmp_path, MID.date())
    assert predictor.predict(snapshot(MID), full_plan=True)[KEY].last_60m == Demand(
        6, 6
    )
    at = snapshot(MID + 10 * MIN)
    assert predictor.predict(at, full_plan=True) == {}
    assert predictor.decisions[at.at.isoformat()]["reason"] == "not_available"
    assert predictor.predict(snapshot(MID + 20 * MIN), full_plan=True)[
        KEY
    ].last_60m == Demand(12, 12)
    assert predictor.predict(at, full_plan=True) == {}


def test_v4_estimated_average_and_incomplete_horizon(tmp_path):
    publish(tmp_path, missing=16, estimate=True)
    predictor = OperatingAverage(tmp_path, DAY)
    first = snapshot(MID - timedelta(hours=23))
    f = predictor.predict(first, full_plan=True)[KEY]
    assert f.first_30m == Demand(2, 2) and f.next_30m == Demand(3, 3)
    assert f.last_60m is None
    last = snapshot(MID + 50 * MIN)
    f = predictor.predict(last, full_plan=True)[KEY]
    assert f.last_60m is None and f.first_30m == Demand(4, 4)
    assert predictor.decisions[last.at.isoformat()]["missing_120m"] == [KEY]
    assert not predictor.predict(
        snapshot(MID + timedelta(minutes=-24 * 60 + 120)), full_plan=True
    )


def test_changed_station_number_and_corrupt_publication(tmp_path):
    folder = publish(tmp_path, changed=True)
    predictor = OperatingAverage(tmp_path, DAY)
    assert predictor.predict(snapshot(MID), full_plan=True)
    assert predictor.predict(snapshot(MID + 10 * MIN), full_plan=True) == {}
    path = folder / "2026-05.parquet"
    path.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="56일"):
        OperatingAverage(tmp_path, DAY).predict(
            snapshot(MID + 10 * MIN), full_plan=True
        )


def test_recent_v4_does_not_promote_zero_or_missing():
    hour = RecentHour(pd.Timestamp("2026-05-01 01:00"))
    hour.add(
        pd.DataFrame(
            {
                "station_no": KEY,
                "bucket_start_kst": pd.date_range(
                    "2026-05-01", periods=6, freq="10min"
                ),
                "status_v4": [
                    "estimated_zero",
                    "observed",
                    "unknown",
                    "observed",
                    "observed",
                    "observed",
                ],
                "rental_count_v4": [0, 0, None, 1, None, 0],
                "return_count_v4": [0, 0, None, 0, 1, 0],
            }
        ),
        str,
    )
    assert hour.history(KEY) == (
        Usage(),
        Usage(0, 0),
        Usage(),
        Usage(1, 0),
        Usage(None, 1),
        Usage(0, 0),
    )
    assert hour.summary([KEY])["slots"] == {
        "observed_zero": 2,
        "observed": 1,
        "estimated_zero": 1,
        "incomplete": 2,
    }


def test_first_0058_includes_only_received_successes_and_tail_once():
    at = MID + 60 * MIN
    cutoff = at - 2 * MIN

    def trade(offset, lag=0):
        when = MID + offset * MIN
        return PriorTrade(KEY, EventKind.RENTAL, when, when + lag * MIN)

    evidence = Opening(
        trades=(
            trade(-3),
            trade(-2),
            trade(48),
            trade(57, 1),
            trade(58),
            trade(59),
            trade(60),
        ),
        covered=frozenset({KEY}),
        stations=(replace(SITE, inventory=0),),
        observed_at=cutoff,
        received_at=cutoff,
    )
    opening = operating_opening(at, evidence)
    engine = SimulationEngine(
        NetworkSnapshot(at, (SITE,)),
        [Trip("new", at, at + 8 * MIN, KEY, KEY)],
        lead_minutes=2,
        opening=opening,
    )
    frozen = engine.observe().snapshot
    assert frozen.observation_cutoff == cutoff
    assert (
        frozen.by_station[KEY].inventory == 0
        and engine.snapshot.by_station[KEY].inventory == 5
    )
    assert frozen.by_station[KEY].recent_counts == (1, 0, 1, 0, 2, 0)
    engine.step()
    row = engine.observe().snapshot.by_station[KEY]
    assert row.usage_history[-2:] == (Usage(2, 0), Usage(3, 0))
    assert row.inventory == 4
    engine.step()
    assert engine.observe().snapshot.by_station[KEY].recent_10m == Usage(0, 1)
    assert frozen.by_station[KEY].recent_counts == (1, 0, 1, 0, 2, 0)


@pytest.mark.parametrize("offset", [None, 57, 60])
def test_first_missing_stock_and_incomplete_slots_hold(offset):
    at = MID + 60 * MIN
    stamp = MID + offset * MIN if offset else None
    evidence = Opening(
        observed_at=stamp,
        received_at=stamp,
        stations=(SITE,),
        observed_slots=frozenset({(KEY, 5)}),
        trades=(PriorTrade(KEY, EventKind.RETURN, MID + 46 * MIN, MID + 47 * MIN),),
    )
    engine = SimulationEngine(
        NetworkSnapshot(at, (SITE,)),
        (),
        lead_minutes=2,
        opening=operating_opening(at, evidence),
    )
    row = engine.observe().snapshot.by_station[KEY]
    assert (
        row.inventory is None
        and row.recent_10m == Usage(0, 0)
        and row.recent_30m == Usage()
    )
    engine.step()
    assert engine.observe().snapshot.by_station[KEY].inventory == 5


def test_same_month_all_decisions_and_new_year(tmp_path):
    day = date(2026, 1, 1)
    publish(tmp_path, day)
    predictor = OperatingAverage(tmp_path, day)
    assert predictor.covered_slots({KEY}) == (144, 12)
    start = datetime.combine(day, time(1), KST)
    for i in range(144):
        at = start + i * 10 * MIN
        forecast = predictor.predict(snapshot(at), full_plan=True)[KEY]
        expected = sum(rental_allowed(at + j * 10 * MIN) for j in range(12))
        assert (
            sum(
                d.rentals
                for d in (forecast.first_30m, forecast.next_30m, forecast.last_60m)
            )
            == expected
        )
        assert forecast.last_60m.returns == 6
    assert len(predictor.decisions) == 144
    assert not rental_allowed(start + 239 * MIN)
    assert rental_allowed(start + 240 * MIN)
    assert set(predictor.evidence) == {"2026-01"}


def test_unpublished_month_is_not_backfilled(tmp_path):
    predictor = OperatingAverage(tmp_path, DAY)
    at = snapshot(MID + 10 * MIN)
    assert predictor.predict(at, full_plan=True) == {}
    assert predictor.decisions[at.at.isoformat()]["reason"] == "missing_profile"
    publish(tmp_path)
    assert predictor.predict(at, full_plan=True) == {}
    assert OperatingAverage(tmp_path, DAY).predict(at, full_plan=True)


def test_preflight_checks_first_observation_separately_from_initial(
    tmp_path, monkeypatch
):
    from ai_backend.rebalancing.adapters.base import CityDay
    from ai_backend.rebalancing.evaluation.periods import (
        InsufficientInput,
        PeriodConflict,
    )
    from ai_backend.rebalancing.evaluation.preflight import Preflight

    monkeypatch.chdir(tmp_path)
    publish(tmp_path)
    area = get_region("daejeon")
    split = load_registered_split(area.id, "v002")
    first = MID - timedelta(hours=23)
    initial = NetworkSnapshot(first, (SITE,))
    trip = Trip("next", MID, MID + MIN, KEY, KEY)
    data = CityDay(
        "2026-03", initial, {}, (trip,), (), frozenset(), {}, {}, 0, (), region=area.id
    )
    audit = Preflight(
        area, [DAY], "training", "main", "test", lead_minutes=2, historical=True
    )
    audit.report["date_split"] = split.identity()
    audit.begin(DAY)
    with pytest.raises(PeriodConflict, match="01시"):
        audit.inspect(replace(data, initial=replace(initial, at=first - 60 * MIN)))
    with pytest.raises(InsufficientInput, match="초기 재고"):
        audit.inspect(
            replace(
                data,
                initial=replace(initial, stations=(replace(SITE, inventory=None),)),
            )
        )
    inputs = replace(area.inputs(), load_day=lambda *_: data)
    raw = audit.load_day(inputs, tmp_path, DAY, tmp_path)
    assert raw.opening.observed_slots == frozenset()
    result = audit.inspect(
        raw, selected=average_for_split(inputs, split, tmp_path, DAY)
    )
    assert result["status"] == "warning" and result["observation"]["defer_first"]
    assert result["observation"]["first_window_start"] == (first - 62 * MIN).isoformat()
    assert result["observation"]["first_cutoff"] == (first - 2 * MIN).isoformat()
    assert result["synthetic"]["trips"]["count"] == 1
    forecast = result["forecasts"]["selected"]
    assert forecast["full_120m"]["count"] == 12 and forecast["pending_month_slots"] == 5
    assert set(forecast["profiles"]) == {"2026-04"}


def test_facility_counts_use_original_endpoints_and_never_impute():
    from ai_backend.rebalancing.adapters.daejeon_facilities import (
        Facility,
        facility_coverage,
    )

    at = MID + 58 * MIN
    location = (36.35, 127.38)
    row = Facility("a", location, at.date(), MID, MID + MIN, "10대용*1, 5대용*2 / 20")
    readings = {
        KEY: row,
        "B": replace(row, model_station_id="b", name_cn="5대용*2 / 5"),
        "C": replace(row, model_station_id="c", received_at=at),
        "D": replace(row, model_station_id="d", name_cn="5대용*2 / 10 / 10"),
        "E": row,
    }
    ids = {KEY: "a", "B": "b", "C": "c", "D": "d", "E": "e", "F": "f"}
    report = facility_coverage(
        at,
        dict.fromkeys(ids, location),
        ids,
        {KEY: "서구", "B": "중구"},
        readings,
        [(KEY, "B"), (KEY, "unmapped"), ("E", KEY)],
    )
    assert not report["complete"] and report["sizes"] == {KEY: 20}
    assert report["rejected"] == {
        "B": "total_mismatch",
        "C": "timing",
        "D": "multiple_totals",
        "E": "identity",
        "F": "missing",
    }
    totals = report["coverage"]["all"]
    assert totals["station"]["rate"] == 1 / 6
    assert totals["rental"]["rate"] == 2 / 3 and totals["return"]["rate"] == 1 / 3
    assert report["coverage"]["unknown"]["return"]["total"] == 1
    assert report["coverage"]["동구"]["station"]["rate"] is None


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("zero_rule", "future_28d"),
        ("gap_policy", "known_at_month_end"),
        ("history_days", 57),
        ("identity_sha256", "bad"),
    ],
)
def test_operating_rejects_incompatible_history(tmp_path, key, value):
    path = publish(tmp_path) / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest[key] = value
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="56일"):
        OperatingAverage(tmp_path, DAY).predict(snapshot(MID), full_plan=True)


def test_month_is_frozen_and_missing_direction_is_not_observed_zero(tmp_path):
    folder = publish(tmp_path)
    path = folder / "2026-04.parquet"
    manifest = folder / "manifest.json"
    rows = pq.read_table(path).to_pylist()
    rows[0]["avg_return_10min"] = None
    pq.write_table(pa.Table.from_pylist(rows), path)
    data = json.loads(manifest.read_text())
    data["outputs"]["2026-04"]["sha256"] = checksum(path)
    manifest.write_text(json.dumps(data))
    predictor = OperatingAverage(tmp_path, DAY)
    assert not predictor.predict(snapshot(MID), full_plan=True)
    digest = predictor.profiles_sha256
    path.write_bytes(b"modified after read")
    assert not predictor.predict(snapshot(MID), full_plan=True)
    assert predictor.profiles_sha256 == digest
    assert predictor.predict(snapshot(MID - 60 * MIN), full_plan=False)[
        KEY
    ].first_30m == Demand(3, 3)


def test_full_plan_without_last_six_slots_never_uses_short_range(tmp_path):
    from ai_backend.rebalancing.contracts import RangeStatus
    from ai_backend.rebalancing.engine.inventory import InventoryPlanner

    publish(tmp_path, missing=11)
    predictor = OperatingAverage(tmp_path, DAY)
    state = snapshot(MID)
    forecasts = predictor.predict(state, full_plan=True)
    planner = InventoryPlanner(2, 2, None, shorten_ranges=False)
    result = planner.observe(state, forecasts, full_plan=True, region="daejeon")
    assert not result.ranges and result.range_status[KEY] == RangeStatus.MISSING_120M
    assert result.projections[KEY].after_30m == 5


def test_first_window_missing_slot_does_not_create_valid_neighbor():
    from ai_backend.rebalancing.contracts import CenterState, PolicyInput
    from ai_backend.rebalancing.contracts.independent import MileageView
    from ai_backend.rebalancing.engine.citizens import OfferNetwork, ReturnOption
    from ai_backend.rebalancing.engine.cutoff import CutoffWindow
    from ai_backend.rebalancing.engine.network import ReturnLimit
    from ai_backend.rebalancing.observations import SlotLayout, encode_mileage

    first = MID + 60 * MIN
    a = replace(SITE, center_id="c", inventory=0)
    b = replace(a, station_no="ST0003", inventory=12)
    center = CenterState("c")
    initial = NetworkSnapshot(first, (a, b), (center,))
    covered = frozenset(
        (k, i) for k in initial.by_station for i in range(7) if (k, i) != (KEY, 4)
    )
    evidence = Opening(
        observed_at=first - 2 * MIN,
        received_at=first - 2 * MIN,
        stations=(a, b),
        centers=(center,),
        observed_slots=covered,
    )
    visible = CutoffWindow(initial, operating_opening(first, evidence)).snapshot
    network = OfferNetwork(
        {"ST0003": (ReturnOption.from_meters(KEY, 100),)}, ReturnLimit.UNLIMITED
    )
    view = MileageView.from_input(PolicyInput(visible, {}, offer_network=network))
    rows = encode_mileage(
        view, SlotLayout((KEY, "ST0003"), ("c",)), holidays=set()
    ).joined()
    assert rows.shape == (2, 24)
    assert rows[0, 10:13].tolist() == [1, 0, 0] and not rows[0, 4:10].any()
    assert not rows[0, 18:].any()
    assert rows[1, 2] == pytest.approx(1.2)
    assert rows[1, 22:].tolist() == [-1, -1]
