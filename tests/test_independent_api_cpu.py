"""A14 · 단일 프로세스 TestClient로 두 지역의 실제 CPU 추론을 겹쳐 실행한다.

uv run --locked --group rl pytest -q -s tests/test_independent_api_cpu.py
합성 대여소 각 1곳, 메모리 파일을 사용한다. 네트워크·전역·AWS 부하 시험이 아니다.
"""

import json
import secrets
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import timedelta
from hashlib import sha256
from math import ceil
from statistics import median
from threading import Barrier, Event, Thread
from time import perf_counter

import psutil
import pytest
from fastapi.testclient import TestClient

pytest.importorskip("gymnasium")
torch = pytest.importorskip("torch")

from test_independent_bundle import AT, STEP, _body, _dump, _files, _parquet

from ai_backend.api.independent import create_independent_app
from ai_backend.api.independent_bundle import BundleResolver

AREAS = {"001": "seoul", "002": "daejeon"}
PAIRS = 10


def _local(tenant, region, *, average_slots=12):
    # 같은 서비스 번호·요청 ID를 쓰는 두 지역이다. 두 번째 회차는 08:10이다.
    files = _files(tenant, region)
    prefix = f"models/{region}"
    pointer = prefix + "/active.json"
    manifest = prefix + "/forecast/c/manifest.json"
    features = prefix + "/forecast/c/features.parquet"
    files[features] = _parquet(
        {
            "sourceStationId": ["0001"] * 2,
            "predictionAt": [AT, AT + STEP],
            "availableAt": [t - timedelta(minutes=3) for t in (AT, AT + STEP)],
            "slot": [48, 49],
        },
        region=region,
        run_id="c",
    )
    model = json.loads(files[manifest])
    model["sha256"]["features.parquet"] = sha256(files[features]).hexdigest()
    files[manifest] = _dump(model)
    release = json.loads(files[pointer])
    # 10칸 대여소에서도 2시간 기준 재고 범위가 성립하도록 구성한다.
    average = prefix + "/forecast/a/average.parquet"
    files[average] = _parquet(
        {
            "sourceStationId": ["0001"] * average_slots,
            "slot": list(range(48, 48 + average_slots)),
            "isoWeekday": [1] * average_slots,
            "rentals": [0.1] * average_slots,
            "returns": [0] * average_slots,
        },
        month="2025-04",
        history_through="2025-03-31",
        region=region,
    )
    release["average"]["sha256"] = sha256(files[average]).hexdigest()
    release["forecast"]["sha256"] = sha256(files[manifest]).hexdigest()
    files[pointer] = _dump(release)
    return files


@pytest.mark.parametrize("missing", ["forecast", "average"])
def test_incomplete_rollout_keeps_ready_bundle_for_next_slot(missing):
    files = _local("001", "seoul")
    pointer = "models/seoul/active.json"
    now = AT
    resolver = BundleResolver(lambda key, limit: files[key], clock=lambda: now)
    old = resolver("001")
    assert old.missing_at(AT + STEP) == []
    candidate = json.loads(files[pointer]) | {"version": "v2"}
    if missing == "forecast":
        partial = _files("001", "seoul")
        files.update(
            {key: value for key, value in partial.items() if "/forecast/c/" in key}
        )
        candidate["forecast"] = json.loads(partial[pointer])["forecast"]
    else:
        path = "models/seoul/forecast/a/average.parquet"
        files[path] = _parquet(
            {
                "sourceStationId": ["0001"],
                "slot": [48],
                "isoWeekday": [1],
                "rentals": [1],
                "returns": [0],
            },
            region="seoul",
            month="2025-04",
            history_through="2025-03-31",
        )
        candidate["average"]["sha256"] = sha256(files[path]).hexdigest()
    files[pointer] = _dump(candidate)
    now += STEP
    # 손상된 파일이 아니라 해당 시각의 자료만 부족한 후보임을 확인한다.
    fresh = BundleResolver(lambda key, limit: files[key], clock=lambda: now)
    assert fresh("001").missing_at(now) == [missing]
    token = secrets.token_hex()
    app = create_independent_app(resolver, token=token, clock=lambda: now)
    with TestClient(app, headers={"Authorization": "Bearer " + token}) as client:
        status = client.get("/readyz/001")
        assert status.status_code == 200 and status.json()["bundleVersion"] == "v1"
        assert resolver("001") is old
        payload = _request("001", 2, now)
        payload["bundleVersion"] = "v1"
        response = client.post("/api/v2/tenants/001/predict", json=payload)
        assert response.status_code == 200
        assert response.json()["stations"][0]["forecast"]["available"]


def _request(tenant, seq, slot):
    payload = _body(tenant)
    times = {
        "snapshotAt": (slot - timedelta(minutes=4)).isoformat(),
        "receivedAt": (slot - timedelta(minutes=3)).isoformat(),
    }
    payload.update(policySeq=seq, requestId=f"cpu-{seq}", baseTime=slot.isoformat())
    payload["stations"][0].update(**times, normalInventory=1 if tenant == "001" else 4)
    payload["budget"].update(times)
    payload["centers"] = [
        {
            "centerId": "c",
            "operationsAvailable": True,
            "planVersion": 1,
            **times,
            "activeTruckCount": 1,
            "damagedLoad": 0,
            "freeCapacity": 12,
            "normalLoad": 3,
            "stations": [
                {
                    "stationId": "service-1",
                    "pendingDeliveryQty": 0,
                    "pendingPickupQty": 0,
                    "inProgress": False,
                    "arrivalProtected": False,
                    "nextEta": None,
                }
            ],
        }
    ]
    if slot != AT:
        payload["planType"] = "TRUCK_TARGETS"
        payload["bundleVersion"] = "v1" if tenant == "001" else "v2"
        payload["centers"][0]["currentPlan"] = {
            "planId": "existing",
            "validFrom": AT.isoformat(),
            "validUntil": (AT + timedelta(hours=2)).isoformat(),
            "stations": [
                {
                    "stationId": "service-1",
                    "minInventory": 1,
                    "targetInventory": 4,
                    "maxInventory": 7,
                }
            ],
        }
    return payload


@pytest.mark.parametrize("tenant,region", AREAS.items())
@pytest.mark.parametrize("missing", ["forecast", "average", None])
def test_final_pointer_read_crosses_cutoff(tenant, region, missing):
    # v1은 08:00과 08:10 모두 120분 과거 평균을 제공한다.
    files = _local(tenant, region, average_slots=13)
    pointer = f"models/{region}/active.json"
    now = AT - STEP
    reads = 0

    def read(key, limit):
        nonlocal now, reads
        if key == pointer and now > AT:
            reads += 1
            if reads == 2:  # 후보 검증 후 최종 포인터 조회에 100ms 소요
                now += timedelta(milliseconds=100)
        return files[key]

    resolver = BundleResolver(read, clock=lambda: now)
    old = resolver(tenant)
    if missing == "average":
        # 08:10의 60분 평균은 있지만 복구용 FULL_PLAN의 마지막 칸이 없다.
        files = _local(tenant, region, average_slots=12)
    candidate = json.loads(files[pointer])
    if missing == "forecast":
        partial = _files(tenant, region)
        files.update({k: v for k, v in partial.items() if "/forecast/c/" in k})
        candidate["forecast"] = json.loads(partial[pointer])["forecast"]
    files[pointer] = _dump(candidate | {"version": "v2"})
    now = AT + timedelta(minutes=8, milliseconds=-50)
    assert resolver(tenant) is old
    assert reads == 2

    # 새 회차에서 다시 검증한 뒤에만 전환한다. 실제 요청도 같은 판본으로 처리한다.
    expected = "v1" if missing else "v2"
    token = secrets.token_hex()
    app = create_independent_app(resolver, token=token, clock=lambda: now)
    with TestClient(app, headers={"Authorization": "Bearer " + token}) as client:
        status = client.get(f"/readyz/{tenant}")
        assert status.status_code == 200
        assert status.json()["bundleVersion"] == expected
        payload = _request(tenant, 2, AT + STEP)
        payload["bundleVersion"] = expected
        payload["planType"] = "FULL_PLAN"
        del payload["centers"][0]["currentPlan"]
        result = client.post(f"/api/v2/tenants/{tenant}/predict", json=payload)
        assert result.status_code == 200, result.text
        assert result.json()["bundleVersion"] == expected
        row = result.json()["stations"][0]
        assert row["forecast"]["available"] and row["truck"]["available"]


@pytest.mark.parametrize("path", ["/readyz", "/readyz/002"])
def test_readiness_crossing_cutoff_matches_next_prediction(path):
    # 서울은 두 회차 모두, 대전은 08:00만 예측할 수 있다.
    files = _local("001", "seoul") | _files("002", "daejeon")
    pointer = "models/daejeon/active.json"
    files[pointer] = _dump(json.loads(files[pointer]) | {"version": "v2"})
    now = AT - STEP
    boundary = AT + timedelta(minutes=8)
    waiting = Event()

    def read(key, limit):
        nonlocal now
        if key == "models/seoul/active.json" and now > AT:
            now = boundary + timedelta(milliseconds=50)
        return files[key]

    resolver = BundleResolver(read, clock=lambda: now)
    assert resolver("001") is not None

    def resolve(tenant):
        waiting.set()
        return resolver(tenant)

    now = boundary - timedelta(milliseconds=50)
    token = secrets.token_hex()
    app = create_independent_app(resolve, token=token, clock=lambda: now)
    with TestClient(app, headers={"Authorization": "Bearer " + token}) as client:
        if path == "/readyz":
            result = client.get(path)  # 서울 포인터를 읽는 도중 회차 전환
            assert result.json()["tenants"]["001"]["ready"]
            daejeon = result.json()["tenants"]["002"]
        else:
            with ThreadPoolExecutor(max_workers=1) as pool:
                with resolver.regions["002"].lock:
                    pending = pool.submit(client.get, path)
                    assert waiting.wait(timeout=10)
                    now = boundary
                result = pending.result(timeout=30)
            daejeon = result.json()

        assert result.status_code == 503
        assert not daejeon["ready"] and daejeon["missing"] == ["forecast"]
        assert daejeon["bundleVersion"] == "v2"
        assert client.get(path).json() == result.json()
        response = client.post(
            "/api/v2/tenants/002/predict", json=_request("002", 2, AT + STEP)
        )
        assert response.status_code == 200, response.text
        forecast = response.json()["stations"][0]["forecast"]
        assert (
            not forecast["available"] and forecast["reason"] == "FORECAST_UNAVAILABLE"
        )


def _post(client, tenant, seq, slot, barrier=None):
    request = _request(tenant, seq, slot)
    if barrier:
        barrier.wait(timeout=30)
    begin = perf_counter()
    response = client.post(f"/api/v2/tenants/{tenant}/predict", json=request)
    ms = (perf_counter() - begin) * 1000
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["tenantId"] == tenant and body["policySeq"] == seq
    assert body["bundleVersion"] == request["bundleVersion"]
    row = body["stations"][0]
    for name, policy in [
        ("forecast", "MODEL_C"),
        ("truck", "RULE"),
        ("mileage", "E0-A"),
    ]:
        assert row[name]["available"] and row[name]["policy"] == policy, row[name]
    assert row["mileage"]["value"]["returnMileage"] == 100
    assert row["forecast"]["value"]["60"]["inventory"] == (3 if tenant == "001" else 6)
    return body, round(ms, 3)


@contextmanager
def _rss():
    process = psutil.Process()
    done = Event()
    stats = {"start": process.memory_info().rss}
    stats["peak"] = stats["start"]

    def sample():
        while not done.wait(0.005):
            stats["peak"] = max(stats["peak"], process.memory_info().rss)

    thread = Thread(target=sample, daemon=True)
    thread.start()
    try:
        yield stats
    finally:
        done.set()
        thread.join()
        stats["peak"] = max(stats["peak"], process.memory_info().rss)
        stats["increase"] = stats["peak"] - stats["start"]


def _times(samples):
    return {
        "n": len(samples),
        "median": round(median(samples), 3),
        "p95": sorted(samples)[ceil(len(samples) * 0.95) - 1],
        "max": max(samples),
    }


def test_concurrent_cpu_and_independent_activation():
    files = _local("001", "seoul") | _local("002", "daejeon")
    now = AT

    def clock():
        return now

    resolver = BundleResolver(lambda key, limit: files[key], clock=clock)
    token = secrets.token_hex()

    def client():
        # 같은 정책이라도 앱을 분리하면 순차 비교군이 동시 요청의 캐시를 읽지 않는다.
        app = create_independent_app(resolver, token=token, clock=clock)
        return TestClient(app, headers={"Authorization": f"Bearer {token}"})

    result = {}
    pending = []
    with (
        client() as concurrent,
        client() as serial,
        ThreadPoolExecutor(max_workers=2) as pool,
        _rss() as memory,
    ):
        for seq in range(1, 2 * (PAIRS + 1) + 1):
            if seq == PAIRS + 2:
                # 한 지역은 잘못된 가중치, 나머지 지역은 정상판. 동시에 새 시각에 진입한다.
                for region in AREAS.values():
                    key = f"models/{region}/active.json"
                    files[key] = _dump(json.loads(files[key]) | {"version": "v2"})
                files["models/seoul/policy/mileage/e/policy.pt"] += b"damaged"
                now = AT + STEP
            barrier = Barrier(2)
            futures = [
                pool.submit(_post, concurrent, t, seq, now, barrier) for t in AREAS
            ]
            calls = [job.result(timeout=35) for job in futures]
            for tenant, (body, _) in zip(AREAS, calls, strict=True):
                expected, _ = _post(serial, tenant, seq, now)
                assert body == expected
                assert resolver(tenant).mileage.mean.device.type == "cpu"
            times = [ms for _, ms in calls]
            if seq in (1, PAIRS + 2):
                result["load_ms" if seq == 1 else "rollover_ms"] = dict(
                    zip(AREAS, times, strict=True)
                )
                assert concurrent.get("/readyz").status_code == 200
            else:
                pending.extend(times)
                if seq in (PAIRS + 1, 2 * (PAIRS + 1)):
                    result["full_ms" if now == AT else "targets_ms"] = _times(pending)
                    pending.clear()
    result.update(
        torch_version=torch.__version__,
        torch_threads=torch.get_num_threads(),
        rss_mib={k: round(v / 1024**2, 2) for k, v in memory.items()},
        matching_responses=2 * seq,
        stations_per_region=1,
    )
    print("A14 CPU", json.dumps(result, sort_keys=True))
