"""배포 후보 조회는 실제 공유 자료와 운영 서버를 사용하지 않는다."""

import json
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from shutil import copytree

import pytest
from test_inference_package import _forecast_candidate, write_record

from ai_backend.features.regions import regional_output, shared_artifact_dir
from ai_backend.rebalancing.regions import get_region
from ai_backend.training.prediction_horizons import PredictionHorizon
from ai_backend.training.run_history import SELECTED_FEATURE_MODELS
from ai_backend.ui import deployment_models
from ai_backend.ui.deployment_models import list_deployment_models, policy_candidate


def test_local_and_shared_forecasts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    local, drive = tmp_path / "models", tmp_path / "drive"
    source, record = _forecast_candidate(tmp_path, "slot_10min")
    record.update(validation_months=["2025-03"], run_title="서울 검증")
    write_record(source, record)
    horizon = PredictionHorizon(120)
    scores = {key: {"samples": 5, "mae": 2.0} for key in horizon.flow_metrics}
    (source / "metrics.json").write_text(
        json.dumps(
            {
                "max_minutes": 120,
                "inventory_included": False,
                "overall": scores,
                "monthly": {"2025-03": scores},
            }
        )
    )
    copytree(source, local / "run-local")
    shared = horizon.dataset_root(shared_artifact_dir(drive, "models", "seoul"))
    target = shared / SELECTED_FEATURE_MODELS / "lightgbm" / "run-01" / "artifacts"
    copytree(source, target)
    write_record(source, dict(record, local_only=True))
    copytree(source, local / "run-blocked")
    (local / "run-partial").mkdir()

    rows, errors = list_deployment_models(local, drive)
    assert len(errors) == 1 and "run-partial" in errors[0]
    candidates = [row for row in rows if not row.blocked_reason]
    assert {row.source for row in candidates} == {"공유 Drive", "설정 모델 폴더"}
    assert any(row.blocked_reason and "로컬 전용" in row.blocked_reason for row in rows)
    for row in candidates:
        assert row.title == "서울 검증" and row.metrics["mae"] == 2
        assert row.validation == ("2025-03",)
        row.verify_weights()
    (target / next(iter(record["models"].values()))).write_bytes(b"changed")
    with pytest.raises(ValueError, match="체크섬"):
        next(row for row in candidates if row.source == "공유 Drive").verify_weights()
    assert list_deployment_models(local, drive, region="daejeon") == ([], [])


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_forecast_candidate_pins_the_parsed_manifest(tmp_path, monkeypatch, region):
    monkeypatch.chdir(tmp_path)

    models = tmp_path / "models"
    source, record = _forecast_candidate(tmp_path, "slot_10min")
    folder = regional_output(models, region) / "run-test"
    copytree(source, folder)
    record.update(region=region, run_title="기존 판본")
    write_record(folder, record)
    expected = sha256((folder / "manifest.json").read_bytes()).hexdigest()
    discover = deployment_models.discover_model_runs

    def replace_after_read(*args, **kwargs):
        result = discover(*args, **kwargs)
        write_record(folder, {**record, "run_title": "교체 판본"})
        return result

    monkeypatch.setattr(deployment_models, "discover_model_runs", replace_after_read)
    rows, errors = list_deployment_models(models, region=region)
    assert not errors
    [candidate] = rows
    assert candidate.title == "기존 판본"
    assert candidate.manifest_sha256 == expected
    assert expected != sha256((folder / "manifest.json").read_bytes()).hexdigest()


@pytest.mark.parametrize(("region", "tenant"), [("seoul", "001"), ("daejeon", "002")])
def test_policy_candidates_and_earlier_step(tmp_path, monkeypatch, region, tenant):
    pytest.importorskip("gymnasium")
    pytest.importorskip("torch")
    from ai_backend.inference.split_demo import demo_files
    from ai_backend.rebalancing.version import execution_version

    monkeypatch.chdir(tmp_path)
    at = datetime(2026, 1, 2, 8, tzinfo=timezone(timedelta(hours=9)))
    files = demo_files(tenant, region, at, with_truck=True)
    for kind, version in (("mileage", "e"), ("truck", "t")):
        key = f"models/{region}/policy/{kind}/{version}/"
        record = json.loads(files[key + "manifest.json"])
        for steps in (144, 288):
            folder = get_region(region).run_path(kind) / f"step-{steps:09d}"
            folder.mkdir(parents=True)
            (folder / "policy.pt").write_bytes(files[key + "policy.pt"])
            (folder / "resume.pt").write_bytes(b"resume")
            update = {
                "steps": steps,
                "policy_loss": 0.2,
                "value_loss": 0.3,
                "actions": [1, 0, 0],
                "forced_actions": int(kind == "truck" and steps == 144),
            }
            record.update(run_id=kind, local_only=True, steps=steps, updates=[update])
            write_record(folder, record)
            digest = sha256((folder / "manifest.json").read_bytes()).hexdigest()
            (folder / "COMPLETE").write_text(digest, encoding="ascii")

    rows, errors = list_deployment_models(tmp_path / "models", region=region)
    assert not errors and {r.algorithm for r in rows} == {"E0-A", "T"}
    for row in rows:
        assert not row.blocked_reason and "승인 필요" in row.status
        assert row.steps == 288 and row.available_steps == (288, 144)
        assert row.metrics["policy_loss"] == 0.2
        row.verify_weights()
        manifest = row.folder / "manifest.json"
        original = manifest.read_bytes()
        read_step = deployment_models.read_step

        def replace_after_read(
            *args, folder=row.folder, manifest_bytes=original, read=read_step, **kwargs
        ):
            result = read(*args, **kwargs)
            record = json.loads(manifest_bytes)
            record["updates"][0]["policy_loss"] = 0.9
            write_record(folder, record)
            return result

        with monkeypatch.context() as changed:
            changed.setattr(deployment_models, "read_step", replace_after_read)
            selected = policy_candidate(region, row.run_id, row.steps)
        assert selected.metrics["policy_loss"] == 0.2
        assert selected.manifest_sha256 == sha256(original).hexdigest()
        assert selected.manifest_sha256 != sha256(manifest.read_bytes()).hexdigest()
        manifest.write_bytes(original)
    earlier = policy_candidate(region, "truck", 144)
    assert earlier.steps == 144 and earlier.folder.name == "step-000000144"
    assert earlier.blocked_reason and "직접 선택" in earlier.blocked_reason
    policy_candidate(region, "mileage", 144).verify_weights()

    latest = earlier.folder.parent / "step-000000288"
    record = json.loads((latest / "manifest.json").read_bytes())
    spec = record["spec"]
    model = "model-" + "a" * 64
    spec["predictor_version"] = "model-c:" + model
    spec["model_period_sha256"] = "2" * 64
    spec["execution"] = execution_version(
        region, "main", spec["predictor_version"], "T"
    )
    for day in spec["inputs"]["days"].values():
        day.update(
            forecast_model=model,
            forecast_inference="dynamic-v1",
            profiles_sha256="1" * 64,
        )
    write_record(latest, record)
    digest = sha256((latest / "manifest.json").read_bytes()).hexdigest()
    (latest / "COMPLETE").write_text(digest, encoding="ascii")
    rows, errors = list_deployment_models(tmp_path / "models", region=region)
    assert not errors
    truck = next(row for row in rows if row.kind == "truck")
    assert truck.blocked_reason and "과거 평균" in truck.blocked_reason

    (latest / "COMPLETE").write_text("broken")
    rows, errors = list_deployment_models(tmp_path / "models", region=region)
    assert [row.kind for row in rows] == ["mileage"]
    assert len(errors) == 1 and "체크섬" in errors[0]
