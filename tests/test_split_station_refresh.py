"""Prediction 변경일 사본과 모델 배포를 별도로 갱신하는 분리 API 회귀 검사."""

import io
import json
from datetime import timedelta
from hashlib import sha256
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from test_split_api import AT, headers, payload

pytest.importorskip("gymnasium")
pytest.importorskip("torch")
from ai_backend.api import independent_bundle as bundles
from ai_backend.inference.split import create_split_app
from ai_backend.inference.split_demo import demo_files

FOUR = AT.replace(hour=4)
TODAY = str(FOUR.date())
KEY = f"stations/001/{TODAY}.csv"
CSV = (
    "stationId,stationName,latitude,longitude,capacity,operating,changedAt,centerId,stationNo\n"
    f"new,city,37.5,126.9,16,true,{TODAY}T02:20:00+09:00,center-001,101\n"
    f"held,other,37.5,126.9,16,true,{TODAY}T02:20:00+09:00,,\n"
).encode()


@pytest.fixture
def local(tmp_path, monkeypatch):
    monkeypatch.delenv("MODUTA_MODEL_BUCKET", raising=False)
    monkeypatch.setenv("MODUTA_BUNDLE_ROOT", str(tmp_path))
    for tenant, region in (("001", "seoul"), ("002", "daejeon")):
        monkeypatch.setenv(
            "MODUTA_AI_TOKEN_SHA256_" + tenant,
            sha256(headers(tenant)["X-Internal-Token"].encode()).hexdigest(),
        )
        for key, data in demo_files(tenant, region, FOUR).items():
            path = tmp_path / key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    return tmp_path


def test_same_bundle_refreshes_on_base_time_and_keeps_previous_slot(local):
    now = FOUR - timedelta(minutes=3)
    resolver = bundles.create_resolver(clock=lambda: now, split=True)
    resolver.synthetic = True
    (local / KEY).write_bytes(CSV)
    before = resolver("001")
    assert set(before.stations) == {"svc-001"}
    now += timedelta(minutes=1)
    with TestClient(
        create_split_app(resolver, clock=lambda: now), headers=headers()
    ) as client:
        ready = client.get("/readyz/001")
        assert ready.status_code == 200
        current = resolver("001")
        assert current.version == before.version == ready.json()["bundleVersion"]
        assert current.forecast is before.forecast and current.mileage is before.mileage
        assert current.offer_network is not before.offer_network
        assert current.station_day == FOUR.date()
        assert set(current.stations) == {"new"}
        assert set(resolver("002").stations) == {"svc-002"}
        # 03:58에는 03:50 지연 요청과 04:00 선행 요청이 모두 유효하다.
        for seq, at, service, capacity in (
            (1, FOUR - timedelta(minutes=10), "svc-001", 20),
            (2, FOUR, "new", 16),
        ):
            request = payload(at=at, seq=seq)
            request["bundleVersion"] = current.version
            request["stations"][0].update(
                stationId=service, centerId="center-001", capacity=capacity
            )
            result = client.post("/api/v2/tenants/001/forecast", json=request)
            assert result.status_code == 200, result.text
            assert result.json()["stations"][0]["forecast"]["available"]
            assert (
                client.post("/api/v2/tenants/001/forecast", json=request).json()
                == result.json()
            )
    now += timedelta(minutes=10)
    assert resolver("001") is current


def test_invalid_update_fails_closed_and_region_recovers(local):
    now = FOUR
    resolver = bundles.create_resolver(clock=lambda: now, split=True)
    resolver.synthetic = True
    path = local / KEY
    path.write_bytes(CSV.replace(b",101\n", b",\n"))
    assert resolver("001") is None
    assert resolver("002") is not None
    path.write_bytes(CSV)
    assert "new" in resolver("001").stations
    now += timedelta(days=1)
    path.write_bytes(CSV.replace(b",16,", b",19,"))
    assert resolver("001") is None
    path.unlink()
    assert resolver("001") is None


@pytest.mark.parametrize("late", [False, True])
def test_s3_publication_deadline_and_etag(monkeypatch, late):
    now = FOUR - timedelta(minutes=2)
    files = demo_files("001", "seoul", FOUR)
    files[KEY] = CSV
    client = Mock()
    uploaded = FOUR.replace(hour=3, minute=50, second=int(late))
    listing = client.get_paginator.return_value.paginate
    listing.return_value = [
        {"Contents": []},
        {"Contents": [{"Key": KEY, "ETag": "etag", "LastModified": uploaded}]},
    ]

    def get(*, Key, Bucket, **kwargs):
        assert Bucket == "test"
        if Key == KEY:
            assert kwargs == {"IfMatch": "etag"}
        return {"Body": io.BytesIO(files[Key]), "ContentLength": len(files[Key])}

    client.get_object.side_effect = get
    monkeypatch.delenv("MODUTA_BUNDLE_ROOT", raising=False)
    monkeypatch.setenv("MODUTA_MODEL_BUCKET", "test")
    monkeypatch.setattr(bundles, "_s3_client", lambda: client)
    resolver = bundles.create_resolver(clock=lambda: now, split=True)
    resolver.synthetic = True
    first = resolver("001")
    assert set(first.stations) == ({"svc-001"} if late else {"new"})
    now += timedelta(minutes=10)
    assert resolver("001") is first
    listing.assert_called_once_with(Bucket="test", Prefix="stations/001/")
    now += timedelta(days=1)
    assert set(resolver("001").stations) == {"new"}
    assert listing.call_count == 2


def test_model_rotation_grace_also_uses_daily_table(local):
    now = FOUR
    (local / KEY).write_bytes(CSV)
    resolver = bundles.create_resolver(clock=lambda: now, split=True)
    resolver.synthetic = True
    old = resolver("001")
    pointer = local / "models/seoul/active.json"
    pointer.write_text(
        json.dumps(dict(json.loads(pointer.read_bytes()), version="next"))
    )
    now += timedelta(minutes=10)
    assert resolver("001").version == "next"
    assert set(resolver("001").stations) == {"new"}
    assert resolver.select("001", old.version) is old
    now += timedelta(minutes=10)
    assert resolver.select("001", old.version).version == "next"


def test_s3_failure_holds_only_new_day_and_retries(local):
    now = FOUR - timedelta(minutes=3)
    updates = Mock(return_value=None)
    resolver = bundles.BundleResolver(
        bundles.local_reader(local),
        clock=lambda: now,
        split=True,
        station_updates=updates,
    )
    resolver.synthetic = True
    before = resolver("001")
    now += timedelta(minutes=1)
    updates.side_effect = OSError("list failed")
    with TestClient(
        create_split_app(resolver, clock=lambda: now), headers=headers()
    ) as client:
        assert client.get("/readyz/001").status_code == 503
        assert (
            resolver.select(
                "001", before.version, base_time=FOUR - timedelta(minutes=10)
            )
            is before
        )
        updates.side_effect = None
        assert client.get("/readyz/001").status_code == 200
        assert resolver("001") is before


def test_s3_approved_csv_cannot_bypass_deadline():
    from ai_backend.inference.stations import s3_updates

    client = Mock()
    client.get_paginator.return_value.paginate.return_value = [
        {"Contents": [{"Key": KEY, "ETag": "late", "LastModified": FOUR}]}
    ]
    latest = s3_updates(client, "test")
    with pytest.raises(ValueError, match="게시 마감"):
        latest("001", FOUR.date(), FOUR.date())
    assert latest("001", FOUR.date() + timedelta(days=1), FOUR.date()) is None
