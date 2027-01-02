"""한 서버에서 서로 다른 지역 모델을 읽고 세 API와 교체 실패 복구를 확인한다."""

import json
from datetime import timedelta
from hashlib import sha256

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient
from test_inference_package import (
    _forecast_candidate,
    digest,
    other_forecast_candidate,
    write_record,
)
from test_split_bundle import AT, headers, sample

from ai_backend.api.independent_bundle import BundleResolver
from ai_backend.inference.package import build_package
from ai_backend.inference.split import create_split_app
from ai_backend.inference.split_demo import demo_files


def city_files(folder, tenant, algorithm):
    region, station = ("seoul", "101") if tenant == "001" else ("daejeon", "ST0003")
    folder.mkdir()
    if algorithm == "lightgbm":
        source, record = _forecast_candidate(folder, "rental_last_10m")
        model = None
        record["category_values"]["station_no"] = [station]
        static = {"station_no": [station]}
    else:
        source, model, _ = other_forecast_candidate(
            folder, algorithm, "rental_last_10m"
        )
        record = json.loads((source / "manifest.json").read_bytes())
        static = {}
    record["region"] = region
    write_record(source, record)
    rows = pa.table(
        {
            "sourceStationId": [station],
            "predictionAt": [AT],
            "availableAt": [AT - timedelta(minutes=3)],
            **static,
        }
    ).replace_schema_metadata(
        {"region": region, "run_id": record["run_id"], "local_only": "false"}
    )
    features = folder / "features.parquet"
    pq.write_table(rows, features)
    path = build_package(
        source, folder, region, "forecast", algorithm, split_features=features
    )
    files = demo_files(tenant, region, AT, with_truck=True)
    files.update(
        {f.relative_to(folder).as_posix(): f.read_bytes() for f in path.iterdir()}
    )
    key = f"models/{region}/active.json"
    pointer = json.loads(files[key])
    pointer["forecast"] = {
        "version": algorithm,
        "sha256": digest(path / "manifest.json"),
    }
    files[key] = json.dumps(pointer).encode()
    return files, model


def expected_totals(algorithm, model, rentals):
    if algorithm == "lightgbm":
        # 테스트용 여섯 구간 모델의 정답은 순서대로 1~6이다.
        return {"rental": (1, 4, 9), "return": (2, 6, 12)}

    # 나머지 후보는 여섯 타깃에 같은 모델을 저장한다. 요청값과 0건을 구별해야 한다.
    data = np.array([[rentals[0]], [0]], dtype=float)
    if algorithm == "xgboost":
        import xgboost

        data = xgboost.DMatrix(data, feature_names=["rental_last_10m"], nthread=1)
    first, zero = model.predict(data)
    assert first != pytest.approx(zero)
    totals = (first, 2 * first, 3 * first)
    return {"rental": totals, "return": totals}


def test_station_mismatch_keeps_active_model(tmp_path):
    files, _ = city_files(tmp_path / "001", "001", "lightgbm")
    now = AT - timedelta(minutes=10)
    resolver = BundleResolver(
        lambda name, limit: files[name], split=True, clock=lambda: now
    )
    resolver.synthetic = True
    active = resolver("001")
    assert active is not None

    # 파일과 명세 해시가 모두 유효해도 다른 대여소의 피처가 들어간 후보는 거절한다.
    root = "models/seoul/forecast/lightgbm/"
    rows = pq.read_table(pa.BufferReader(files[root + "features.parquet"]))
    rows = rows.set_column(
        rows.column_names.index("station_no"), "station_no", pa.array(["102"])
    )
    buf = pa.BufferOutputStream()
    pq.write_table(rows, buf)
    files[root + "features.parquet"] = buf.getvalue().to_pybytes()
    manifest = json.loads(files[root + "manifest.json"])
    manifest["sha256"]["features.parquet"] = sha256(
        files[root + "features.parquet"]
    ).hexdigest()
    files[root + "manifest.json"] = json.dumps(manifest).encode()
    digest_hex = sha256(files[root + "manifest.json"]).hexdigest()
    files[root + "COMPLETE"] = digest_hex.encode()
    key = "models/seoul/active.json"
    pointer = json.loads(files[key])
    pointer["version"] = "wrong-station"
    pointer["forecast"]["sha256"] = digest_hex
    files[key] = json.dumps(pointer).encode()
    now = AT
    assert resolver("001") is active


@pytest.mark.parametrize(
    ("seoul", "daejeon"),
    [
        ("lightgbm", "catboost"),
        ("catboost", "random_forest"),
        ("random_forest", "xgboost"),
        ("xgboost", "lightgbm"),
    ],
)
def test_two_cities_with_different_models(tmp_path, monkeypatch, seoul, daejeon):
    now = AT - timedelta(minutes=10)
    files = {}
    models = {}
    algorithms = {"001": seoul, "002": daejeon}
    for tenant, algo in algorithms.items():
        city, models[tenant] = city_files(tmp_path / tenant, tenant, algo)
        files.update(city)
        monkeypatch.setenv(
            "MODUTA_AI_TOKEN_SHA256_" + tenant,
            sha256(headers(tenant)["X-Internal-Token"].encode()).hexdigest(),
        )
    resolver = BundleResolver(
        lambda name, limit: files[name], split=True, clock=lambda: now
    )
    resolver.synthetic = True
    old = {tenant: resolver(tenant) for tenant in algorithms}
    assert all(old.values())
    # 서울 후보만 손상시켜도 양 지역의 기존 정상 정책을 계속 사용할 수 있어야 한다.
    key = "models/seoul/active.json"
    files[key] = json.dumps(dict(json.loads(files[key]), version="broken")).encode()
    files[f"models/seoul/forecast/{seoul}/features.parquet"] = b"broken"
    now = AT
    with TestClient(create_split_app(resolver, clock=lambda: now)) as client:
        for tenant, algo in algorithms.items():
            assert resolver(tenant) is old[tenant]
            assert (
                client.get("/readyz/" + tenant, headers=headers(tenant)).status_code
                == 200
            )
            for kind, policy, version in (
                ("forecast", "MODEL_C", algo),
                ("mileage", "E0-A", "e"),
                ("truck", "T", "t"),
            ):
                request = sample(tenant, kind)
                if kind == "forecast":
                    request["stations"][0]["rentals"] = [8, 11, 14]
                response = client.post(
                    f"/api/v2/tenants/{tenant}/{kind}",
                    headers=headers(tenant),
                    json=request,
                )
                assert response.status_code == 200, response.text
                result = response.json()["stations"][0][kind]
                assert result["available"] and result["policy"] == policy, result
                assert result["version"] == version
                if kind == "forecast":
                    totals = result["value"]
                    assert set(totals) == {"30", "60", "120"}
                    expected = expected_totals(
                        algo, models[tenant], request["stations"][0]["rentals"]
                    )
                    for direction, values in expected.items():
                        assert [
                            totals[h][direction] for h in ("30", "60", "120")
                        ] == pytest.approx(values)
