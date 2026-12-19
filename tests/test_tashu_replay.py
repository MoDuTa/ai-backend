"""실제 정제기와 동일한 ZIP·명세 형식으로 타슈 재생 경계를 확인한다."""

import json
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from zipfile import ZipFile

import pandas as pd
import pytest

from ai_backend.features.data_versions import checksum
from ai_backend.preprocessing import tashu_10min
from ai_backend.rebalancing.adapters.daejeon import audit_day, load_daejeon_day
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
def drive(tmp_path):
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


def test_mismatched_sources_rejected(drive):
    area = drive / "regions/daejeon"
    with pytest.raises(ValueError, match="전월 기준판"):
        daejeon.stations(drive, date(2026, 4, 30))
    (area / daejeon.IDENTITY).write_bytes(b"invalid")
    with pytest.raises(ValueError, match="체크섬"):
        daejeon.stations(drive, DAY)
    raw = area / "raw/bike/rental_history"
    with ZipFile(raw / "타슈_20260701.zip", "w") as z:
        z.writestr("26년05월.csv", "")
    with pytest.raises(ValueError, match="판본"):
        daejeon.daily_trips(drive, DAY, drive / "cache")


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
