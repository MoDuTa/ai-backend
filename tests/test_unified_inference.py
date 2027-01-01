"""공통 학습셋 v2로 학습한 모델 C를 재배치 예측기와 서울 API에 연결한다."""

import json
from dataclasses import replace
from datetime import datetime
from hashlib import sha256
from shutil import copyfile

import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient
from test_daejeon_training import monthly as monthly  # noqa: PLC0414
from test_full_plan import EXAMPLES
from test_rental_status import START, STEP, event, save, stock
from test_target_bundle import seoul_plan
from test_unified import identity_inputs

from ai_backend.api.seoul import seoul_app
from ai_backend.features.dataset_catalog import shared_training_dir
from ai_backend.features.registry import (
    INVENTORY_COUNTS,
    RENTAL_COUNTS,
    STATION_SNAPSHOTS,
)
from ai_backend.features.target_bundle import policy_for
from ai_backend.preprocessing.rental_status import build_rental_status
from ai_backend.rebalancing.evaluation.supervised import ModelCSource
from ai_backend.training.model_catalog import read_model_run
from ai_backend.training.prediction_horizons import PredictionHorizon
from ai_backend.training.train_model_c import Selection, train_model_c


def test_seoul_unified_fixed_forecast(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    plan = replace(seoul_plan(tmp_path), horizon=PredictionHorizon(120))
    stations = plan.drive / STATION_SNAPSHOTS
    with stations.open("a", encoding="utf8") as out:
        out.write("2024-02,2024-02-01,0101,60,127\n")
    # 예측일은 학습·검증 월보다 뒤에 둔다. 120분 타깃 여섯 개가 모두 관측되는 구간을 둔다.
    at = datetime(2024, 3, 1, 8)
    for month, start in (
        ("2024-01", START),
        ("2024-02", datetime(2024, 2, 1)),
        ("2024-03", at),
    ):
        rows = [event(start + i * STEP, count=1 + i % 3) for i in range(24)]
        if month == "2024-01":
            # 첫 한 시간 중 다섯 칸은 101의 재고와 202의 실적으로 추정한다.
            rows[5] = event(start + 5 * STEP)
            rows[:5] = [event(start + i * STEP, "202") for i in range(6)]
        save(plan.drive / RENTAL_COUNTS / f"{month}.parquet", rows)
    save(plan.drive / INVENTORY_COUNTS / "2024-03.parquet", [stock(at, 5)])
    months = ("2024-01", "2024-02", "2024-03")
    for month in months:
        build_rental_status(plan.drive, month)
    for month in months:
        plan.generate(month)

    quality = json.loads((plan.folder(months[0]) / "quality.json").read_bytes())
    assert (
        quality["target_files"]["targets_estimated.parquet"][
            "estimated_target_windows"
        ]["0_30"]
        > 0
    )
    folder = plan.publish(months[-1], plan.verify(months[-1]))
    info = json.loads((folder / "manifest.json").read_bytes())
    assert info["available_policies"] == ["T01", "T02"]
    # 2월 검증 후 3월 추론에는 피처와 명세만 제공한다.
    drive = tmp_path / "inference"
    source = (
        plan.horizon.dataset_root(drive / "training_sets") / plan.profile / months[-1]
    )
    source.mkdir(parents=True)
    for name in ("features.parquet", "manifest.json"):
        copyfile(folder / name, source / name)
    request = json.loads(
        json.dumps(EXAMPLES["full"]["request"]).replace("2027-01-09", "2024-03-01")
    )
    versions = set()
    for choice in ("T01", "T02"):
        model = train_model_c(
            plan.horizon.dataset_root(plan.datasets),
            tmp_path / "models",
            Selection(plan.profile, months[:1], months[1], months[1], 120, choice),
            settings={"rounds": 2, "num_threads": 1, "min_data_in_leaf": 2},
            training_features=("month",),
            tracking_dir=tmp_path / "tracking",
        )
        run = read_model_run(model, "로컬")
        assert policy_for(run.manifest) == choice
        assert "month_of_year" in run.columns and "season" not in run.columns
        app = seoul_app(drive=drive, day=at.date(), tenant_id="001", model_c=model)
        with TestClient(app) as client:
            result = client.post("/api/v1/tenants/001/predict", json=request)
        assert result.status_code == 200, result.text
        response = result.json()
        version = f"{run.identity}/{info['feature_id']}"
        assert (
            response["forecastVersion"]
            == f"ml-{sha256(version.encode()).hexdigest()[:32]}"
        )
        versions.add(response["forecastVersion"])
        predictions = response["stations"][0]["predictions"]
        assert all(predictions[str(t)] is not None for t in (30, 60, 120))
    assert len(versions) == 2

    # 같은 열 구성의 다른 파일을 원래 피처 판본으로 읽으면 안 된다.
    path = source / "features.parquet"
    meta = source / "manifest.json"
    meta.write_text(json.dumps({**info, "schema_id": "wrong"}), encoding="utf8")
    with pytest.raises(ValueError, match="스키마"):
        seoul_app(drive=drive, day=at.date(), tenant_id="001", model_c=model)
    copyfile(folder / "manifest.json", meta)
    other = pq.read_table(path).slice(1)
    pq.write_table(other, path)
    with pytest.raises(ValueError, match="피처 체크섬"):
        seoul_app(drive=drive, day=at.date(), tenant_id="001", model_c=model)


def test_daejeon_unified_weighted_forecast(monthly, tmp_path):
    identity_inputs(monthly)
    plan = replace(
        monthly,
        horizon=PredictionHorizon(120),
        station_identity=True,
        target_policy="C",
        unified_revision=1,
    )
    train, valid = "2025-06", "2025-07"
    for month in (train, valid):
        plan.generate(month)
    folder = plan.publish(valid, plan.verify(valid))
    info = json.loads((folder / "manifest.json").read_bytes())
    assert info["available_policies"] == ["A", "B", "C"]
    model = train_model_c(
        plan.output,
        tmp_path / "models",
        Selection(plan.profile, (train,), valid, valid, 120, "C"),
        region=plan.region,
        settings={"rounds": 2, "num_threads": 1},
        training_features=("month",),
        tracking_dir=tmp_path / "tracking",
    )
    # 검증 월의 피처로 정책 예측기 입력만 대조한다. 독립 평가에 재사용하지 않는다.
    day = datetime(2025, 7, 1).date()
    source = ModelCSource(
        model,
        shared_training_dir(plan.drive, plan.region),
        tmp_path,
        (day,),
        region=plan.region,
    )
    assert policy_for(source.model.manifest) == "C"
    assert "model_station_id" in source.model.columns
    forecast = source(day)
    assert forecast.metadata["sha256"] == info["feature_id"]
    assert forecast.metadata["dataset_id"] == info["dataset_id"]
    assert "ST0003" in forecast.slots[0]

    # 다음 월의 사본 검사가 실패한 뒤 이전 월에 잘못된 사본이 남지 않아야 한다.
    following = folder.parent / "2025-08"
    following.mkdir()
    (following / "manifest.json").write_text(
        json.dumps({**info, "month": following.name}), encoding="utf8"
    )
    (following / "features.parquet").write_bytes(b"broken")
    with pytest.raises(ValueError, match="피처 체크섬"):
        source(datetime(2025, 8, 1).date())
    assert source(day).profiles_sha256 == forecast.profiles_sha256
