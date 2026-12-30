"""승인된 지역별 배포 조합을 실제 AWS 없이 전환·복구한다."""

import io
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from threading import Event
from unittest.mock import Mock

import pytest

from ai_backend.api.main import ServiceUnavailable
from ai_backend.inference import releases
from ai_backend.inference.artifacts import Component
from ai_backend.inference.releases import RegionalModels, read_s3

START = datetime.fromisoformat("2027-01-09T08:00:00+09:00")
STEP = timedelta(minutes=10)


def release(n):
    return {
        "version": f"v{n}",
        "approved": True,
        "validFrom": (START + n * STEP).isoformat(),
        "validUntil": (START + 6 * STEP).isoformat(),
        "forecast": {"version": f"c{n}", "sha256": str(n) * 64},
        "mileage": {"version": "p0", "sha256": "a" * 64},
    }


def schedule(*items):
    return json.dumps(
        {
            "format": "inference-v1",
            "region": "seoul",
            "tenantId": "001",
            "releases": items,
        }
    ).encode()


@pytest.fixture
def loader(monkeypatch):
    load = Mock(
        side_effect=lambda read, region, kind, ref: Component(
            ref, {"feature_columns": ["slot_10min"]}, {}
        )
    )
    monkeypatch.setattr(releases, "load_component", load)
    return load


def test_supported_external_features_do_not_require_live_data_at_load(loader):
    loader.side_effect = lambda read, region, kind, ref: Component(
        ref, {"feature_columns": ["sea_level_pressure_hpa", "is_holiday"]}, {}
    )
    store = RegionalModels("001")
    assert store.refresh(lambda *_: schedule(release(0)))
    assert store.select(START).release.version == "v0"


def test_boundary_reuse_and_explicit_rollback(loader, monkeypatch):
    monkeypatch.setattr(releases, "current_round", lambda: START + STEP)
    store = RegionalModels("001")
    first, second = release(0), release(1)
    assert store.refresh(lambda *_: schedule(first, second))
    old = store.select(START)
    new = store.select(START + STEP)
    assert old.release.version == "v0" and new.release.version == "v1"
    assert old.mileage is new.mileage
    assert store.refresh(lambda *_: schedule(first, second))
    assert loader.call_count == 3
    assert not store.refresh(lambda *_: schedule({**second, "version": "renamed"}))
    assert not store.refresh(
        lambda *_: schedule({**second, "forecast": first["forecast"]})
    )
    assert store.select(START + STEP) is new
    rollback = {**release(2), "forecast": first["forecast"]}
    assert store.refresh(lambda *_: schedule(second, rollback))
    assert store.select(START + 2 * STEP).forecast is old.forecast
    assert store.select(START + STEP) is new
    with pytest.raises(ServiceUnavailable):
        store.select(START + 6 * STEP)
    with pytest.raises(ServiceUnavailable):
        store.select(START - STEP)


def test_readiness_does_not_pin_a_release_or_ignore_expiry(loader, monkeypatch):
    from contextlib import asynccontextmanager

    from fastapi.testclient import TestClient

    from ai_backend.inference.server import create_server

    store = RegionalModels("001")
    at = START + STEP

    @asynccontextmanager
    async def open_models(bucket):
        yield {"seoul": store}

    monkeypatch.setenv("MODUTA_MODEL_BUCKET", "test")
    for tenant in ("001", "002"):
        monkeypatch.setenv(f"MODUTA_AI_TOKEN_SHA256_{tenant}", tenant[-1] * 64)
    monkeypatch.setattr(releases, "open_models", open_models)
    monkeypatch.setattr("ai_backend.inference.health.current_round", lambda: at)
    assert store.refresh(lambda *_: schedule(release(0)))
    with TestClient(create_server()) as client:
        missing = client.get("/ready")
        assert missing.status_code == 503
        assert missing.json()["regions"]["seoul"] == "stations_unavailable"
        monkeypatch.setattr(store.stations, "select", lambda _: object())
        assert client.get("/ready").status_code == 200
        # 실제 첫 요청 전 같은 회차에 새 판본이 도착하면 그 판본이 선택된다.
        assert store.refresh(lambda *_: schedule(release(0), release(1)))
        assert store.select(at).release.version == "v1"
        at = START + 6 * STEP
        expired = client.get("/ready")
        assert expired.status_code == 503
        assert expired.json()["regions"]["seoul"] == "model_unavailable"
        assert client.get("/health").status_code == 200


def test_failure_recovery_and_retry_pin(loader, caplog):
    store = RegionalModels("001")
    assert store.refresh(lambda *_: schedule(release(0)))
    old = store.select(START)
    normal = loader.side_effect
    loader.side_effect = OSError("private-detail")
    assert not store.refresh(lambda *_: schedule(release(1)))
    assert "private-detail" not in caplog.text
    assert store.select(START + STEP) is old
    loader.side_effect = normal
    assert store.refresh(lambda *_: schedule(release(1)))
    assert store.select(START + STEP) is old
    assert store.select(START + 2 * STEP).release.version == "v1"
    with pytest.raises(ServiceUnavailable):
        store.select(START + 6 * STEP)


def test_restart_with_damaged_previous_release(loader):
    normal = loader.side_effect

    def corrupted(read, region, kind, ref):
        if ref.version == "c0":
            raise ValueError("broken")
        return normal(read, region, kind, ref)

    loader.side_effect = corrupted
    store = RegionalModels("001")
    assert not store.refresh(lambda *_: schedule(release(0), release(1)))
    with pytest.raises(ServiceUnavailable):
        store.select(START)
    assert store.select(START + STEP).release.version == "v1"
    loader.side_effect = normal
    assert store.refresh(lambda *_: schedule(release(0), release(1)))
    assert store.select(START).release.version == "v0"


def test_no_lock_held_during_download(loader):
    store = RegionalModels("001")
    assert store.refresh(lambda *_: schedule(release(0)))
    entered, proceed = Event(), Event()
    normal = loader.side_effect

    def slow_load(*args):
        entered.set()
        assert proceed.wait(5)
        return normal(*args)

    loader.side_effect = slow_load
    with ThreadPoolExecutor() as pool:
        update = pool.submit(store.refresh, lambda *_: schedule(release(1)))
        try:
            assert entered.wait(5)
            assert store.select(START).release.version == "v0"
        finally:
            proceed.set()
        assert update.result()
    assert store.select(START + STEP).release.version == "v1"


@pytest.mark.parametrize(
    "change",
    [
        {"approved": False},
        {"approved": 1},
        {"centerMap": {"service1": "c1", "service2": "c1"}},
        {"version": "../escape"},
        {"validFrom": "2027-01-09T08:02:00+09:00"},
        {"forecast": {"version": "c1", "sha256": "bad"}},
        {"validUntil": START.isoformat()},
    ],
)
def test_bad_schedule_never_loads(loader, change):
    store = RegionalModels("001")
    assert not store.refresh(lambda *_: schedule({**release(0), **change}))
    assert not RegionalModels("002").refresh(lambda *_: schedule(release(0)))
    loader.assert_not_called()
    with pytest.raises(ServiceUnavailable):
        store.select(START)


def test_unknown_model_center_rejects_new_release(loader):
    loader.side_effect = lambda read, region, kind, ref: Component(
        ref,
        {"spec": {"policy": {"center_ids": ["c1"]}}, "feature_columns": ["slot_10min"]},
        {},
    )
    store = RegionalModels("001")
    first = {**release(0), "centerMap": {"service": "c1"}}
    assert store.refresh(lambda *_: schedule(first))
    second = {**release(1), "centerMap": {"service": "c2"}}
    assert not store.refresh(lambda *_: schedule(first, second))
    assert store.select(START + STEP).release.version == "v0"


@pytest.mark.parametrize("size", [0, 2, 4, 10])
def test_s3_stream_closed_on_truncation_or_excess(size):
    client = Mock()
    body = io.BytesIO(b"abc")
    client.get_object.return_value = {"ContentLength": size, "Body": body}
    with pytest.raises(ValueError):
        read_s3(client, "bucket", "key", 5)
    assert body.closed
    client.get_object.assert_called_once_with(Bucket="bucket", Key="key")


@pytest.mark.parametrize("pin", [False, True])
def test_future_releases_keep_active_until_next_round(loader, monkeypatch, pin):
    now = START
    monkeypatch.setattr(releases, "current_round", lambda: now)
    store = RegionalModels("001")
    assert store.refresh(lambda *_: schedule(release(0)))
    first = store.select(now, pin=pin)
    future = schedule(release(1), release(2))
    assert not store.refresh(lambda *_: future)
    assert store.select(now) is first
    assert loader.call_count == 3  # 공통 지급 모델과 시점별 예측 모델 두 개
    assert store.select(now + STEP, pin=False).release.version == "v1"
    assert len(store._bundles) == 2
    now += STEP
    assert store.refresh(lambda *_: future)
    assert store.select(now).release.version == "v1"
    assert store.select(now + STEP).release.version == "v2"


def test_pinned_retry_survives_same_round_replacement(loader, monkeypatch):
    at = START + STEP
    monkeypatch.setattr(releases, "current_round", lambda: at)
    store = RegionalModels("001")
    assert store.refresh(lambda *_: schedule(release(0)))
    pinned = store.select(at)
    assert not store.refresh(lambda *_: schedule(release(1), release(2)))
    assert store.select(at) is pinned
    assert store.select(at + STEP).release.version == "v2"


@pytest.mark.parametrize("expires", [2, 5])
def test_pinned_round_keeps_latest_eligible_release(loader, monkeypatch, expires):
    at = START + STEP * 2
    monkeypatch.setattr(releases, "current_round", lambda: at)
    store = RegionalModels("001")
    assert store.refresh(lambda *_: schedule(release(0)))
    pinned = store.select(at)
    middle = {**release(1), "validUntil": (START + STEP * expires).isoformat()}
    store.refresh(lambda *_: schedule(middle, release(2)))
    assert store.select(at) is pinned
    assert store.select(at + STEP).release.version == "v2"
    assert len(store._bundles) == 2


@pytest.mark.parametrize("current_expires", [3, 6])
def test_expired_replacement_never_revives_pinned_model(
    loader, monkeypatch, current_expires
):
    at = START + STEP * 2
    monkeypatch.setattr(releases, "current_round", lambda: at)
    store = RegionalModels("001")
    current = {**release(0), "validUntil": (START + STEP * current_expires).isoformat()}
    assert store.refresh(lambda *_: schedule(current))
    pinned = store.select(at)
    expired = {**release(1), "validUntil": at.isoformat()}
    store.refresh(lambda *_: schedule(expired, release(4)))
    assert store.select(at) is pinned
    with pytest.raises(ServiceUnavailable):
        store.select(at + STEP)
    if current_expires == 3:
        assert store.select(at + 2 * STEP).release.version == "v4"
