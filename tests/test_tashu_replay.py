"""실제 정제기와 동일한 ZIP·명세 형식으로 타슈 재생 경계를 확인한다."""

import json
import os
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from zipfile import ZipFile

import pandas as pd
import pytest

from ai_backend.features.data_versions import checksum
from ai_backend.preprocessing import tashu_10min
from ai_backend.rebalancing.adapters.daejeon import (
    audit_day,
    load_daejeon_day,
    load_experiment_day,
)
from ai_backend.rebalancing.contracts import NetworkSnapshot, StationState
from ai_backend.rebalancing.engine import ReturnLimit
from ai_backend.simulation import daejeon
from ai_backend.simulation.replay import replay

DAY = date(2026, 5, 1)


def _save(folder, **fields):
    (folder / "manifest.json").write_text(
        json.dumps({"region": "daejeon", **fields}), "utf-8"
    )


@pytest.fixture
def drive(tmp_path, request):
    area = tmp_path / "regions/daejeon"
    raw = area / "raw/bike/rental_history"
    raw.mkdir(parents=True)
    bike = area / "processed/bike"
    with ZipFile(raw / "타슈_20260601.zip", "w") as archive:
        for month, rows in (
            (
                "04",
                [
                    "2026-04-30 23:59:00,ST0002,2026-05-01 00:00:00,ST0003",
                    "2026-04-30 23:59:30,ST0003,2026-05-01 00:10:00,ST0002",
                ],
            ),
            (
                "05",
                [
                    "2026-05-01 00:00:00,ST0003,2026-05-01 00:05:00,ST0002",
                    "2026-05-01 10:00:00,ST0001,2026-05-01 10:30:00,ST0003",
                    "2026-05-01 11:59:00,ST0004,2026-05-01 12:04:00,ST0002",
                    "2026-05-01 23:59:00,ST0002,2026-05-02 00:00:00,ST0003",
                ],
            ),
        ):
            rows.extend(getattr(request, "param", {}).get(month, ()))
            body = ",".join(tashu_10min.COLUMNS) + "\n" + "\n".join(rows)
            archive.writestr(f"26년{month}월.csv", body.encode("cp949"))
    tashu_10min.run(raw, bike / "rental_10min")

    path = bike / daejeon.STATIONS.relative_to("processed/bike")
    path.parent.mkdir(parents=True)
    points = pd.DataFrame(
        {
            "snapshot_month": ["2026-04"] * 3,
            "station_no": ["ST0002", "ST0003", "ST0004"],
            "station_name": ["시청", "역", "이전 위치"],
            "district": ["서구", "동구", "중구"],
            "latitude": [36.35, 36.36, 36.37],
            "longitude": [127.3, 127.4, 127.5],
            "month_end_exclusive_kst": pd.Timestamp("2026-05-01"),
            "has_location": True,
            "excluded_from_trips": False,
        }
    )
    points.to_parquet(path)
    digest = checksum(path)
    _save(path.parent.parent, outputs={"monthly/monthly.parquet": {"sha256": digest}})
    identity = area / daejeon.IDENTITY
    identity.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "snapshot_month": ["2026-04"] * 3 + ["2026-05"] * 3,
            "station_no": points.station_no.tolist() * 2,
            "model_station_id": ["a", "b", "c", "a", "b", "new"],
        }
    ).to_parquet(identity)
    _save(
        identity.parent,
        source_sha256=digest,
        outputs={identity.name: {"sha256": checksum(identity)}},
    )
    return tmp_path


def test_real_format_and_midnight(drive, monkeypatch):
    cache = drive / "cache"
    result = replay(drive, DAY, cache, region="daejeon")
    assert result["snapshot_month"] == "2026-04"
    assert [row[0] for row in result["stations"]] == ["ST0002", "ST0003"]
    assert result["trips"] == [
        [-60, 0, 0, 1],
        [-30, 600, 1, 0],
        [0, 300, 1, 0],
        [86340, 86400, 0, 1],
    ]
    assert result["excluded"] == 1
    assert len(list((cache / "regions/daejeon").glob("*.parquet"))) == 2

    def unexpected(*args):
        pytest.fail("같은 원본의 월별 캐시를 사용해야 합니다.")

    monkeypatch.setattr(tashu_10min, "load_trips", unexpected)
    audit = audit_day(drive, DAY, cache)
    assert audit["carry_in"] == 2 and audit["carry_out"] == 1
    assert audit["rentals"] == 2 and audit["returns"] == 3
    assert audit["observed_midnight_inventory"] is None
    assert audit["excluded_unmapped"] == 1
    with pytest.raises(ValueError, match="수집 공백"):
        replay(drive, date(2026, 5, 2), cache, region="daejeon")


@pytest.mark.parametrize(
    "drive",
    [
        {
            "04": ["2026-04-30 23:40,UNKNOWN,2026-05-01 00:40,ST0003"],
            "05": [
                "2026-05-01 12:00,ST0002,2026-05-01 12:01,UNKNOWN",
                "2026-05-01 13:00,ST0002,2026-05-01 12:59,ST0003",
                "2026-05-01 14:00,ST0002,,ST0003",
                "2026-05-01 15:00,UNKNOWN,2026-05-01 15:01,ST0002",
            ],
        }
    ],
    indirect=True,
)
def test_audit_keeps_one_sided_events_out_of_replay(drive):
    cache = drive / "cache"
    result = replay(drive, DAY, cache, region="daejeon")
    assert result["mapped_trips"] == 4
    audit = audit_day(drive, DAY, cache)
    assert (audit["rentals"], audit["returns"], audit["carry_in"]) == (2, 3, 2)
    counts = daejeon.monthly_counts(drive, DAY)
    day = counts.loc[counts.bucket_start_kst.dt.date.eq(DAY)]
    assert audit["checked_station_buckets"] == len(day)
    assert (day.rental_count.sum(), day.return_count.sum()) == (6, 6)


def test_snapshot_checked_against_trip_month(drive):
    area = drive / "regions/daejeon"
    locations = area / daejeon.STATIONS
    ids = area / daejeon.IDENTITY
    # ST0004는 3·4월에 같은 위치지만, 실제 운행 월인 5월에는 다른 지점이다.
    for path in (locations, ids):
        data = pd.read_parquet(path)
        prior = data[data.snapshot_month == "2026-04"].copy()
        prior["snapshot_month"] = "2026-03"
        if path == locations:
            prior["month_end_exclusive_kst"] = pd.Timestamp("2026-04-01")
        pd.concat([prior, data], ignore_index=True).to_parquet(path)
    digest = checksum(locations)
    _save(
        locations.parent.parent, outputs={"monthly/monthly.parquet": {"sha256": digest}}
    )
    _save(
        ids.parent, source_sha256=digest, outputs={ids.name: {"sha256": checksum(ids)}}
    )
    result = replay(
        drive, DAY, drive / "cache", snapshot_day=date(2026, 4, 2), region="daejeon"
    )
    assert result["snapshot_month"] == "2026-03"
    assert [row[0] for row in result["stations"]] == ["ST0002", "ST0003"]
    assert result["mapped_trips"] == 4
    with pytest.raises(ValueError, match="운행 월 이후"):
        replay(
            drive, DAY, drive / "cache", snapshot_day=date(2026, 6, 1), region="daejeon"
        )


@pytest.mark.parametrize(
    "drive",
    [
        {
            "05": [
                "2026-05-30 23:00:00,ST0002,2026-05-30 23:05:00,ST0003",
                "2026-05-31 08:00:00,ST0002,2026-05-31 08:05:00,ST0003",
                "2026-05-31 17:00:00,ST0003,2026-05-31 17:05:00,ST0002",
                "2026-05-31 23:58:00,ST0003,2026-06-01 00:00:00,ST0002",
                "2026-05-31 23:59:00,ST0002,2026-06-01 00:03:00,ST0003",
            ]
        }
    ],
    indirect=True,
)
def test_month_end_uses_each_endpoint_month_for_replay_audit_and_engine(drive):
    day, cache = date(2026, 5, 31), drive / "cache"
    ids = drive / "regions/daejeon" / daejeon.IDENTITY
    source = json.loads((ids.parent / "manifest.json").read_text("utf-8"))[
        "source_sha256"
    ]
    data = pd.read_parquet(ids)
    june = data.loc[data.snapshot_month.eq("2026-05")].copy()
    june["snapshot_month"] = "2026-06"

    # 6월 자료 누락 → 동일 지점 확인 → ST0003만 6월부터 다른 지점으로 재사용.
    for new_id, outgoing in ((None, 0), ("b", 2), ("changed", 1)):
        if new_id is not None:
            june.loc[june.station_no.eq("ST0003"), "model_station_id"] = new_id
            pd.concat([data, june], ignore_index=True).to_parquet(ids)
            _save(
                ids.parent,
                source_sha256=source,
                outputs={ids.name: {"sha256": checksum(ids)}},
            )
        result = replay(drive, day, cache, region="daejeon")
        audit = audit_day(drive, day, cache)
        city = load_experiment_day(drive, day, cache)
        assert (
            result["mapped_trips"]
            == audit["rentals"]
            == len(city.trips)
            == 2 + outgoing
        )
        assert (
            result["excluded"]
            == audit["excluded_unmapped"]
            == city.excluded["unmapped"]
            == 2 - outgoing
        )
        assert audit["checked_station_buckets"] == 6
        assert audit["carry_out"] == outgoing and audit["returns"] == 2
    # ST0003에서 5월에 출발한 건은 유지하고, 6월에 그 번호로 반납한 건만 제외한다.
    assert result["trips"][-1] == [86280, 86400, 1, 0]
    assert [(t.origin, t.destination) for t in city.trips if t.end.date() > day] == [
        ("ST0003", "ST0002")
    ]


def test_month_cache_repairs_missing_and_changed_trips(drive, monkeypatch):
    cache = drive / "cache"
    local = cache / "regions/daejeon"
    original = replay(drive, DAY, cache, region="daejeon")
    (path,) = local.glob("tashu-*-2026-05-*.parquet")
    data = pd.read_parquet(path)
    rebuilt = []
    load = tashu_10min.load_trips

    def track(db, archive, member, month):
        rebuilt.append(month)
        return load(db, archive, member, month)

    monkeypatch.setattr(tashu_10min, "load_trips", track)
    # 정상 형식의 Parquet에서 실제 대여 1건을 빼도 지도와 정책 입력은 복구되어야 한다.
    data.iloc[1:].to_parquet(path, index=False)
    city = load_experiment_day(drive, DAY, local)
    assert len(city.trips) == 2 and len(city.carry_in) == 2
    assert rebuilt == ["2026-05"]
    assert replay(drive, DAY, cache, region="daejeon")["trips"] == original["trips"]
    assert rebuilt == ["2026-05"]

    # 행 수는 그대로 두고 도착지를 변경한 경우에도 다시 생성한다.
    changed = data.copy()
    changed.loc[0, "destination"] = "ST0003"
    changed.to_parquet(path, index=False)
    assert replay(drive, DAY, cache, region="daejeon")["trips"] == original["trips"]
    pd.testing.assert_frame_equal(pd.read_parquet(path), data)
    assert rebuilt == ["2026-05", "2026-05"]


def test_cache_requires_matching_metadata(drive):
    cache = drive / "cache"
    expected = daejeon.daily_events(drive, DAY, cache)
    (path,) = cache.glob("tashu-*-2026-04-*.parquet")
    meta = path.with_suffix(".json")
    record = json.loads(meta.read_text("utf-8"))
    assert record["sha256"] == checksum(path)
    for invalid in (
        "{",
        json.dumps({**record, "version": 0}),
        json.dumps({**record, "month": "2026-05"}),
    ):
        meta.write_text(invalid, encoding="utf-8")
        pd.testing.assert_frame_equal(daejeon.daily_events(drive, DAY, cache), expected)
        assert json.loads(meta.read_text("utf-8")) == record
    meta.unlink()
    pd.testing.assert_frame_equal(daejeon.daily_events(drive, DAY, cache), expected)
    assert json.loads(meta.read_text("utf-8")) == record


def test_cache_rejects_changed_zip_with_same_size_and_timestamp(drive):
    cache = drive / "cache"
    daejeon.daily_events(drive, DAY, cache)
    (archive,) = (drive / "regions/daejeon/raw/bike/rental_history").glob("*.zip")
    stat = archive.stat()
    data = archive.read_bytes()
    changed = data.replace(b"ST0002", b"ST0003", 1)
    assert changed != data
    archive.write_bytes(changed)
    os.utime(archive, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    with pytest.raises(ValueError, match="원본 체크섬"):
        daejeon.daily_events(drive, DAY, cache)


def _add_correction(raw):
    # 자정 전 대여 구간은 바꾸되 다음 날 10분별 반납 건수는 유지한다.
    with (
        ZipFile(raw / "타슈_20260601.zip") as old,
        ZipFile(raw / "타슈_20260602.zip", "w") as new,
    ):
        for member in old.namelist():
            new.writestr(
                member,
                old.read(member).replace(
                    b"23:59:00,ST0002,2026-05-01 00:00:00",
                    b"23:48:00,ST0002,2026-05-01 00:03:00",
                ),
            )


def _republish_trips(drive):
    area = drive / "regions/daejeon"
    raw = area / "raw/bike/rental_history"
    _add_correction(raw)
    tashu_10min.run(raw, area / "processed/bike/rental_10min", overwrite=True)


def test_readers_switch_to_correction_only_after_publication(drive):
    area = drive / "regions/daejeon"
    raw = area / "raw/bike/rental_history"
    before = daejeon.daily_trips(drive, DAY, drive / "before")
    _add_correction(raw)
    cache = drive / "cache"

    # 캐시가 없어도 새 원본에 영향받지 않고 기존 게시본을 읽는다.
    pd.testing.assert_frame_equal(daejeon.daily_trips(drive, DAY, cache), before)
    assert audit_day(drive, DAY, cache)["carry_in"] == 2
    city = load_experiment_day(drive, DAY, cache)
    trip = next(t for t in city.carry_in if t.origin == "ST0002")
    assert (trip.start.minute, trip.end.minute) == (59, 0)

    tashu_10min.run(raw, area / "processed/bike/rental_10min", overwrite=True)
    assert not daejeon.daily_trips(drive, DAY, cache).equals(before)
    assert audit_day(drive, DAY, cache)["carry_in"] == 2
    city = load_experiment_day(drive, DAY, cache)
    trip = next(t for t in city.carry_in if t.origin == "ST0002")
    assert (trip.start.minute, trip.end.minute) == (48, 3)


@pytest.mark.parametrize(
    "reader,first_read",
    [
        (audit_day, "daily_events"),
        (load_experiment_day, "monthly_counts"),
    ],
)
def test_republish_between_reads_rejects_mixed_day(
    drive, monkeypatch, reader, first_read
):
    cache = drive / "cache"
    before = daejeon.monthly_counts(drive, DAY)
    read = getattr(daejeon, first_read)

    def switch(*args, **kwargs):
        result = read(*args, **kwargs)
        _republish_trips(drive)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(daejeon, first_read, switch)
        with pytest.raises(ValueError, match="판본"):
            reader(drive, DAY, cache)

    # 새 게시본만으로 다시 읽으면 감사와 실험이 모두 성공한다.
    pd.testing.assert_frame_equal(before, daejeon.monthly_counts(drive, DAY))
    assert audit_day(drive, DAY, cache)["carry_in"] == 2
    city = load_experiment_day(drive, DAY, cache)
    assert city.initial.by_station["ST0002"].recent_10m.rentals is None
    trip = next(t for t in city.carry_in if t.origin == "ST0002")
    assert (trip.start.minute, trip.end.minute) == (48, 3)


def test_mismatched_sources_rejected(drive):
    area = drive / "regions/daejeon"
    with pytest.raises(ValueError, match="전월 기준판"):
        daejeon.stations(drive, date(2026, 4, 30))
    (area / daejeon.IDENTITY).write_bytes(b"invalid")
    with pytest.raises(ValueError, match="체크섬"):
        daejeon.stations(drive, DAY)


def test_published_sources_must_match_even_with_cache_and_newer_zip(drive):
    area = drive / "regions/daejeon"
    raw = area / "raw/bike/rental_history"
    cache = drive / "cache"
    daejeon.daily_trips(drive, DAY, cache)
    _add_correction(raw)
    manifest = area / "processed/bike/rental_10min/manifest.json"
    publication = json.loads(manifest.read_text("utf-8"))
    with pytest.raises(ValueError, match="체크섬이 없습니다"):
        daejeon.daily_trips(
            drive, DAY, cache, publication={**publication, "archive_sha256": {}}
        )

    # 같은 ZIP 안에 실제로 존재하지만 요청 월과 다른 CSV도 거부한다.
    publication["sources"]["2026-05"]["member"] = "26년04월.csv"
    with pytest.raises(ValueError, match="판본"):
        daejeon.daily_trips(drive, DAY, cache, publication=publication)

    (raw / "타슈_20260601.zip").rename(raw / "unavailable.zip")
    with pytest.raises(ValueError, match="ZIP이 없습니다"):
        daejeon.daily_trips(drive, DAY, cache)


def test_10min_check_detects_changed_bucket(drive):
    folder = drive / "regions/daejeon/processed/bike/rental_10min"
    path = folder / "2026-05.parquet"
    data = pd.read_parquet(path)
    data.loc[0, "rental_count"] += 1
    data.to_parquet(path)
    manifest = folder / "manifest.json"
    report = json.loads(manifest.read_text("utf-8"))
    report["outputs"]["2026-05"]["sha256"] = checksum(path)
    manifest.write_text(json.dumps(report), "utf-8")
    with pytest.raises(ValueError, match="대여소별 10분"):
        audit_day(drive, DAY, drive / "cache")


def test_engine_requires_explicit_inventory_and_conserves_synthetic_fleet(drive):
    kst = timezone(timedelta(hours=9))
    initial = NetworkSnapshot(
        datetime(2026, 5, 1, tzinfo=kst),
        tuple(StationState(key, None, 10, 5, True) for key in ("ST0002", "ST0003")),
    )

    def load(state):
        return load_daejeon_day(
            drive, DAY, drive / "cache", initial=state, return_limit=ReturnLimit.RACKS
        )

    with pytest.raises(ValueError, match="자정"):
        load(replace(initial, at=initial.at + timedelta(minutes=10)))
    with pytest.raises(ValueError, match="재고"):
        load(
            replace(
                initial,
                stations=tuple(replace(s, inventory=None) for s in initial.stations),
            )
        )
    with pytest.raises(ValueError, match="기준판"):
        load(replace(initial, stations=initial.stations[:1]))
    data = load(initial)
    assert data.excluded == {"unmapped": 1}
    engine = data.engine()
    assert engine.input_signature()["citizen_response"]["region"] == "daejeon"
    assert engine.balance.riding == 2
    for _ in range(144):
        assert engine.step().balance.total == 12
    assert engine.balance.riding == 1 and engine.balance.stations == 11

    manifest = drive / "regions/daejeon/processed/bike/rental_10min/manifest.json"
    info = json.loads(manifest.read_text("utf-8"))
    info["citywide_no_rentals_12h_kst_half_open"] = [
        ["2026-05-01 00:10:00", "2026-05-01 14:00:00"]
    ]
    manifest.write_text(json.dumps(info), "utf-8")
    assert replay(drive, DAY, drive / "cache", region="daejeon")["warning"]
    with pytest.raises(ValueError, match="일부 시간대"):
        load(initial)


def test_tashu_experiment_midnight_uses_only_previous_slots(drive):
    data = load_experiment_day(drive, DAY, drive / "cache")
    station = data.initial.by_station["ST0002"]
    assert (station.inventory, station.capacity) == (5, 10)
    assert station.recent_10m.rentals == 1 and station.recent_10m.returns == 0
    assert station.recent_30m.rentals is None
    assert data.return_limit == ReturnLimit.RACKS
    assert len(data.carry_in) == 2
    assert data.engine().balance.total == 12


def test_tashu_average_uses_only_verified_prior_month_and_keeps_station_id(drive):
    from ai_backend.features.registry import (
        DAEJEON_PROFILE,
        DAEJEON_PROFILE_BASIS,
        DAEJEON_PROFILE_WINDOWS,
        GROUP_OUTPUT_COLUMNS,
    )
    from ai_backend.rebalancing.regions import get_region

    area = drive / "regions/daejeon"
    basis = (area / daejeon.STATIONS).parent.parent / "manifest.json"
    trips = {"2026-04": "prev", "2026-05": "current"}
    _save(basis.parent, **json.loads(basis.read_text("utf-8")), trip_checksums=trips)
    path = area / "processed/bike/features/rental_profile_b_v2/2026-05.parquet"
    path.parent.mkdir(parents=True)
    values = {c: 1 for group in DAEJEON_PROFILE for c in GROUP_OUTPUT_COLUMNS[group]}
    values.update(sample_count=3, avg_rental_10min=2.0, avg_return_10min=0.0)
    pd.DataFrame(
        [
            dict(station_no="ST0002", weekday=5, slot_10min=i, **values)
            for i in range(12)
        ]
    ).to_parquet(path)
    info = {
        "region": "daejeon",
        "basis": DAEJEON_PROFILE_BASIS,
        "start": "2026-04-01",
        "end_exclusive": "2026-05-01",
        "sources": {"2026-04.parquet": "prev"},
        "v4_sources": {"2026-04": "prev"},
        "sha256": checksum(path),
    }

    def save():
        _save(
            path.parent,
            history_days=56,
            basis=DAEJEON_PROFILE_BASIS,
            complete_windows_minutes_half_open=DAEJEON_PROFILE_WINDOWS,
            identity_sha256=checksum(area / daejeon.IDENTITY),
            zero_rule="daejeon_v4_month_end_v1",
            ratio_basis="estimated_slots_over_valid_slots",
            gap_policy="known_at_month_start",
            outputs={"2026-05": info},
        )

    save()
    inputs = get_region("daejeon").inputs()
    initial = inputs.load_day(drive, DAY, drive / "cache").initial
    forecast = inputs.load_average(drive, DAY).predict(initial, full_plan=True)
    assert set(forecast) == {"ST0002"}
    assert forecast["ST0002"].first_30m.rentals == 6
    assert forecast["ST0002"].next_30m.returns == 0
    assert forecast["ST0002"].last_60m.rentals == 12
    info["end_exclusive"] = "2026-05-02"
    save()
    with pytest.raises(ValueError, match="선행 56일"):
        inputs.load_average(drive, DAY)


@pytest.mark.parametrize(
    "drive",
    [
        {
            "05": [
                "2026-05-01 00:55:00,ST0002,2026-05-01 01:00:00,ST0003",
                "2026-05-02 00:10:00,ST0002,2026-05-02 00:20:00,ST0003",
                "2026-05-02 01:00:00,ST0002,2026-05-02 01:10:00,ST0003",
            ]
        }
    ],
    indirect=True,
)
def test_operating_day_half_open_boundaries(drive):
    from ai_backend.rebalancing.date_split import load_registered_split
    from ai_backend.rebalancing.regions import get_region

    inputs = get_region("daejeon").inputs()
    split = load_registered_split("daejeon", "v002")
    with pytest.raises(ValueError, match="K"):
        inputs.for_operating_day(split, None)
    load = inputs.for_operating_day(split, {"ST0002": 10, "ST0003": 11}, dj=3).load_day
    data = load(drive, DAY, drive / "cache")
    from ai_backend.rebalancing.adapters.daejeon import operating_capacities

    by_month = {"2026-05": {"a": 10, "b": 11}, "2026-08": {"a": 10, "new": 14}}
    monthly = inputs.for_operating_day(split, by_month, dj=3)
    by_month["2026-05"]["a"] = 77
    current = monthly.load_day(drive, DAY, drive / "cache")
    assert current.initial == data.initial
    assert current.capacity_evidence["month"] == "2026-05"
    snapshot, points = daejeon.stations(drive, DAY)
    assert snapshot.model_ids == {"ST0002": "a", "ST0003": "b"}
    reused = {"ST0002": "a", "ST0003": "new"}
    with pytest.raises(ValueError, match="내부 ID"):
        operating_capacities(DAY, points, reused, by_month)
    with pytest.raises(ValueError, match="내부 ID"):
        operating_capacities(DAY, points, snapshot.model_ids, {"2026-05": {"a": 10}})
    with pytest.raises(ValueError, match="내부 ID"):
        operating_capacities(DAY, points, snapshot.model_ids, {"2026-08": {"a": 10}})
    august = DAY.replace(month=8)
    sizes, evidence = operating_capacities(august, points, reused, by_month)
    assert sizes == {"ST0002": 10, "ST0003": 14}
    assert current.capacity_evidence["plan"] != evidence["plan"]
    _, changed = operating_capacities(
        august, points, reused, {"ST0002": 10, "ST0003": 11}
    )
    assert changed["plan"] != data.capacity_evidence["plan"]
    assert data.initial.at.hour == 1 and data.return_limit == ReturnLimit.UNLIMITED
    assert [s.inventory for s in data.initial.stations] == [3, 3]
    assert [t.start.strftime("%d %H:%M") for t in data.trips] == [
        "01 23:59",
        "02 00:10",
    ]
    assert [t.end for t in data.carry_in] == [data.initial.at]
