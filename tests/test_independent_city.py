"""A14 · 실제 CPU 모델 파일을 다시 읽어 대여소별 로컬 결정을 대조한다.

MODUTA_CITY_API_TEST=1이면 두 도시 크기의 합성 입력을 로컬 HTTP로 전송한다.
실제 대여소, 실제 모델 평가, 운영 부하 시험과 분리한다.
"""

import io
import json
import os
import secrets
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import timedelta
from hashlib import sha256
from socket import socket
from threading import Barrier, Thread
from time import monotonic, sleep

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient

pytest.importorskip("gymnasium")
torch = pytest.importorskip("torch")

from test_independent_api_cpu import AREAS, _local, _request, _rss
from test_independent_bundle import AT, STEP, _dump, _parquet

from ai_backend.api.independent import create_independent_app
from ai_backend.api.independent_bundle import BundleResolver, create_app, local_reader
from ai_backend.rebalancing.adapters.base import return_options
from ai_backend.rebalancing.contracts import CityBudget, Usage
from ai_backend.rebalancing.contracts.independent import MileageStation, MileageView
from ai_backend.rebalancing.gym_env import policy_spec
from ai_backend.rebalancing.joint_policy import ActionSpace
from ai_backend.rebalancing.mileage_model import MileageModel
from ai_backend.rebalancing.observations import E0A_WIDTH, SlotLayout


def _city(folder, tenant, count):
    region = AREAS[tenant]
    files = _local(tenant, region)
    root = f"models/{region}/"
    pointer = root + "active.json"
    active = json.loads(files[pointer])
    ids = [f"{i:04}" for i in range(1, count + 1)]
    centers = tuple(f"c{i}" for i in range(11 if tenant == "001" else 1))
    slots = SlotLayout(tuple(ids), centers)
    # 두 지역 모두 동일한 서비스 ID를 가지도록 한다. 행 순서나 지역이 섞이면 값이 달라진다.
    positions = {
        key: (36.1 + (i // 55) * 0.002, 127.1 + (i % 55) * 0.002)
        for i, key in enumerate(ids)
    }
    neighbors = return_options(positions, 300)
    records = []
    requests = {}
    expected = {}

    def put(key, data):
        files[key] = data
        return sha256(data).hexdigest()

    with torch.random.fork_rng(devices=[]):
        local = MileageModel(slots, state_width=E0A_WIDTH)
    # 학습한 가중치 대신 재고에 따라 반납 또는 대여를 제안하는 결정적 모델을 쓴다.
    with torch.no_grad():
        for param in local.parameters():
            param.zero_()
        local.encoder[0].weight[0, 0] = 1
        local.encoder[0].bias[0] = -4
        local.actor[0].weight[0, 0] = 1
        local.actor[-1].weight[1, 0] = 1
        local.actor[-1].weight[3, 0] = -1
    local.eval()
    for slot in (AT, AT + STEP):
        req = _request(tenant, 1, slot)
        req["bundleVersion"] = "v1"
        base = req["centers"][0]
        groups = {c: {**base, "centerId": c, "stations": []} for c in centers}
        if slot != AT:
            for c, group in groups.items():
                group["currentPlan"] = {
                    **base["currentPlan"],
                    "planId": f"plan-{c}",
                    "stations": [],
                }
        rows = []
        view = []
        for i, key in enumerate(ids):
            center = centers[i % len(centers)]
            service = f"service-{i + 1}"
            qty = 1 if (i + int(tenant) + slot.minute // 10) % 2 == 0 else 7
            rows.append(
                {
                    **req["stations"][0],
                    "stationId": service,
                    "normalInventory": qty,
                    "centerId": center,
                }
            )
            groups[center]["stations"].append(
                {**base["stations"][0], "stationId": service}
            )
            if slot != AT:
                groups[center]["currentPlan"]["stations"].append(
                    {**base["currentPlan"]["stations"][0], "stationId": service}
                )
            else:
                lat, lon = positions[key]
                records.append(
                    f"{tenant},{service},{key},{center},10,{lat},{lon},2025-04-01T00:00:00+09:00"
                )
            view.append(
                MileageStation(
                    key,
                    center,
                    True,
                    qty,
                    10,
                    (Usage(0, 0),) * 3,
                    tuple((n.station_no, n.meters) for n in neighbors[key]),
                )
            )
        req["centers"] = list(groups.values())
        req["stations"] = rows[::-1]
        requests[slot] = req
        offers = local.offers(
            MileageView(
                region,
                slot,
                slot - timedelta(minutes=2),
                tuple(view),
                CityBudget(1000, 500),
            )
        )
        assert len(set(offers.values())) == 2
        expected[slot] = {
            row["stationId"]: (offers[key].rental_points, offers[key].return_points)
            for row, key in zip(rows, ids, strict=True)
        }
    station_key = f"stations/{tenant}/2025-04-01.csv"
    header = files[station_key].splitlines()[0]
    active["stations"]["sha256"] = put(
        station_key, header + b"\n" + ("\n".join(records) + "\n").encode()
    )
    mileage = root + "policy/mileage/e/"
    meta = json.loads(files[mileage + "manifest.json"])
    meta["spec"]["policy"] = policy_spec(slots, ActionSpace.MILEAGE, E0A_WIDTH)
    binary = io.BytesIO()
    torch.save(local.state_dict(), binary)
    meta["sha256"]["policy.pt"] = put(mileage + "policy.pt", binary.getvalue())
    active["mileage"]["sha256"] = put(mileage + "manifest.json", _dump(meta))
    active["average"]["sha256"] = put(
        root + "forecast/a/average.parquet",
        _parquet(
            {
                # 08:00과 08:10 모두 전체 계획을 복구할 수 있는 13칸이다.
                "sourceStationId": ids * 13,
                "slot": [j for j in range(48, 61) for _ in ids],
                "isoWeekday": [1] * 13 * count,
                "rentals": [0.1] * 13 * count,
                "returns": [0] * 13 * count,
            },
            month="2025-04",
            history_through="2025-03-31",
            region=region,
        ),
    )
    forecast = root + "forecast/c/"
    meta = json.loads(files[forecast + "manifest.json"])
    times = [AT] * count + [AT + STEP] * count
    meta["sha256"]["features.parquet"] = put(
        forecast + "features.parquet",
        _parquet(
            {
                "sourceStationId": ids * 2,
                "predictionAt": times,
                "availableAt": [t - timedelta(minutes=3) for t in times],
                "slot": [48] * count + [49] * count,
            },
            region=region,
            run_id="c",
        ),
    )
    active["forecast"]["sha256"] = put(forecast + "manifest.json", _dump(meta))
    files[pointer] = _dump(active)
    for key, raw in files.items():
        path = folder / key
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(raw)
    return requests, expected


@contextmanager
def _client(app, token, large):
    headers = {"Authorization": f"Bearer {token}"}
    if not large:
        with TestClient(app, headers=headers) as client:
            yield client
        return
    with socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(
            uvicorn.Config(app, log_level="warning", access_log=False, ws="none")
        )
        worker = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        worker.start()
        try:
            deadline = monotonic() + 15
            while not server.started:
                assert worker.is_alive() and monotonic() < deadline
                sleep(0.02)
            url = f"http://127.0.0.1:{sock.getsockname()[1]}"
            with httpx.Client(
                base_url=url, headers=headers, trust_env=False, timeout=40
            ) as client:
                yield client
        finally:
            server.should_exit = True
            worker.join(15)
            assert not worker.is_alive()


def _rollout(folder, case):
    """체크섬이 정상인 새 판본을 게시하고 자료 제공 범위만 바꾼다."""
    root = folder / "models/daejeon"
    pointer = root / "active.json"
    candidate = json.loads(pointer.read_bytes()) | {"version": "v2"}
    ids = ["0001", "0002", "0003"]
    slot = AT + STEP
    if case in ("forecast", "station_change"):
        old = root / "forecast/c"
        new = root / "forecast/c2"
        new.mkdir()
        manifest = json.loads((old / "manifest.json").read_bytes())
        manifest["run_id"] = "c2"
        for name in old.glob("*.txt"):
            (new / name.name).write_bytes(name.read_bytes())
        keep = ids[:1] if case == "forecast" else ids[:2]
        raw = _parquet(
            {
                "sourceStationId": keep,
                "predictionAt": [slot] * len(keep),
                "availableAt": [slot - timedelta(minutes=3)] * len(keep),
                "slot": [49] * len(keep),
            },
            region="daejeon",
            run_id="c2",
        )
        (new / "features.parquet").write_bytes(raw)
        manifest["sha256"]["features.parquet"] = sha256(raw).hexdigest()
        (new / "manifest.json").write_bytes(_dump(manifest))
        candidate["forecast"] = {
            "version": "c2",
            "sha256": sha256(_dump(manifest)).hexdigest(),
        }
        if case == "station_change":
            # 폐지된 서비스 ID의 자료 누락은 나머지 대여소의 교체를 막지 않는다.
            path = folder / "stations/002/2025-04-01.csv"
            raw = path.read_bytes().replace(b"service-3,", b"service-4,")
            (path.parent / "2025-04-02.csv").write_bytes(raw)
            candidate["stations"] = {
                "day": "2025-04-02",
                "sha256": sha256(raw).hexdigest(),
            }
    else:
        keep = ids[:1] if case == "average" else ids
        slots = 6 if case == "recovery" else 12
        n = len(keep) * slots
        raw = _parquet(
            {
                "sourceStationId": keep * slots,
                "slot": [i for i in range(49, 49 + slots) for _ in keep],
                "isoWeekday": [1] * n,
                "rentals": [0.1] * n,
                "returns": [0] * n,
            },
            month="2025-04",
            history_through="2025-03-31",
            region="daejeon",
        )
        path = root / "forecast/a2/average.parquet"
        path.parent.mkdir()
        path.write_bytes(raw)
        candidate["average"] = {"version": "a2", "sha256": sha256(raw).hexdigest()}
    pointer.write_bytes(_dump(candidate))


@pytest.mark.parametrize("case", ["forecast", "average", "recovery", "station_change"])
def test_rollout_preserves_each_station_and_recovery_range(tmp_path, case):
    requests, _ = _city(tmp_path, "002", 3)
    now = AT
    read = local_reader(tmp_path)
    resolver = BundleResolver(read, clock=lambda: now)
    old = resolver("002")
    assert old.version == "v1"
    _rollout(tmp_path, case)
    now += STEP
    # 첫 기동에서는 자료 일부만 있는 후보도 파일·준비 검사를 통과한다.
    fresh = BundleResolver(read, clock=lambda: now)("002")
    assert fresh.version == "v2" and not fresh.missing_at(now)
    if case == "station_change":
        assert resolver("002").version == "v2"
        return
    assert resolver("002") is old
    req = requests[now]
    if case == "recovery":
        req["planType"] = "FULL_PLAN"
        for center in req["centers"]:
            del center["currentPlan"]
    token = secrets.token_hex()
    app = create_independent_app(resolver, token=token, clock=lambda: now)
    with TestClient(app, headers={"Authorization": f"Bearer {token}"}) as client:
        assert client.get("/readyz/002").json()["bundleVersion"] == "v1"
        response = client.post("/api/v2/tenants/002/predict", json=req)
        assert response.status_code == 200, response.text
        rows = response.json()["stations"]
        assert len(rows) == 3
        assert all(r["forecast"]["available"] and r["truck"]["available"] for r in rows)


def test_independent_city_parity(tmp_path, monkeypatch):
    large = os.getenv("MODUTA_CITY_API_TEST") == "1"
    sizes = {"001": 2799, "002": 1000} if large else {"001": 22, "002": 8}
    inputs = {t: _city(tmp_path, t, n) for t, n in sizes.items()}
    token = secrets.token_hex()
    monkeypatch.setenv("MODUTA_INFERENCE_TOKEN", token)
    monkeypatch.delenv("MODUTA_MODEL_BUCKET", raising=False)
    monkeypatch.setenv("MODUTA_BUNDLE_ROOT", str(tmp_path))
    at = AT

    def send(tenant, seq, barrier):
        req, expected = inputs[tenant]
        payload = {**req[at], "requestId": f"sample-{seq}", "policySeq": seq}
        barrier.wait(timeout=15)
        start = monotonic()
        res = client.post(f"/api/v2/tenants/{tenant}/predict", json=payload)
        elapsed = round((monotonic() - start) * 1000, 2)
        assert res.status_code == 200, res.text[:300]
        rows = res.json()["stations"]
        assert len(rows) == sizes[tenant]
        for row in rows:
            assert all(
                row[name]["available"] for name in ("mileage", "forecast", "truck")
            )
            assert row["mileage"]["policy"] == "E0-A"
            action = row["mileage"]["value"]
            assert (action["rentalMileage"], action["returnMileage"]) == expected[at][
                row["stationId"]
            ]
        assert len({r["stationId"] for r in rows}) == len(rows)
        return sha256(res.content).digest(), elapsed

    app = create_app(clock=lambda: at)
    with (
        _client(app, token, large) as client,
        ThreadPoolExecutor(max_workers=2) as pool,
        _rss() as mem,
    ):
        samples = []
        for at, seq in [(AT, 1), (AT + STEP, 2)]:
            previous = None
            for attempt in (1, 2):
                barrier = Barrier(2)
                futures = [pool.submit(send, t, seq, barrier) for t in AREAS]
                calls = [job.result(timeout=50) for job in futures]
                results = [r for r, _ in calls]
                if previous is not None:
                    assert previous == results
                previous = results
                samples.append((at.isoformat(), attempt, [ms for _, ms in calls]))
        assert client.get("/readyz").status_code == 200
    print(
        json.dumps(
            {
                "stations": sizes,
                "ms": samples,
                "peak_mib": round(mem["peak"] / 2**20, 2),
            }
        )
    )
