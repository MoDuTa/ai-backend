"""로컬 배포 화면이 만드는 패키지를 실제 분리 API 로더로 검증한다."""

import json
from dataclasses import replace
from datetime import date, timedelta
from hashlib import sha256
from shutil import copytree

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_inference_package import _forecast_candidate, digest, write_record
from test_split_bundle import AT

from ai_backend.features.regions import regional_output
from ai_backend.inference.deployment import verify_deployment_package
from ai_backend.inference.split_demo import demo_files
from ai_backend.inference.split_package import (
    BundleInputs,
    ModelSource,
    build_split_bundle,
    release_at,
)
from ai_backend.rebalancing import truck_partner
from ai_backend.rebalancing.engine.seoul_campaign import SeoulCampaign
from ai_backend.ui.deployment_models import list_deployment_models
from ai_backend.ui.deployment_workspace import _to_source


def candidate_inputs(tmp_path, region, tenant, *, truck=True):
    source, run = _forecast_candidate(tmp_path, "slot_10min")
    number = "101" if region == "seoul" else "ST0003"
    run.update(region=region, category_values={"station_no": [number]})
    write_record(source, run)
    files = demo_files(tenant, region, AT, with_truck=truck)
    root = f"models/{region}/"
    active = json.loads(files[root + "active.json"])
    stage = tmp_path / "inputs"
    for key, raw in files.items():
        path = stage / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)

    def policy(kind, ver):
        folder = tmp_path / kind / "step-000000144"
        folder.mkdir(parents=True)
        key = root + f"policy/{kind}/{ver}/"
        manifest = json.loads(files[key + "manifest.json"])
        row = {"steps": 144, "actions": [1, 0, 0], "forced_actions": 0}
        manifest.update(
            local_only=True, run_id=kind, updates=[row], operator_name="private"
        )
        manifest["spec"]["inputs"]["days"]["2025-01-02"]["source_path"] = "private"
        raw = json.dumps(manifest).encode()
        checksum = sha256(raw).hexdigest()
        (folder / "manifest.json").write_bytes(raw)
        (folder / "policy.pt").write_bytes(files[key + "policy.pt"])
        (folder / "resume.pt").write_bytes(b"resume")
        (folder / "COMPLETE").write_text(checksum, encoding="ascii")
        return ModelSource(folder, checksum)

    features = stage / "features.parquet"
    pq.write_table(
        pa.table(
            {
                "sourceStationId": [number],
                "predictionAt": [AT],
                "availableAt": [AT - timedelta(minutes=3)],
                "slot_10min": [48],
                "station_no": [number],
            }
        ).replace_schema_metadata(
            {
                "region": region,
                "run_id": run["run_id"],
                "local_only": "false",
            }
        ),
        features,
    )
    day = date.fromisoformat(active["stations"]["day"])
    return BundleInputs(
        ModelSource(source, digest(source / "manifest.json")),
        policy("mileage", "e"),
        stage / f"stations/{tenant}/{day}.csv",
        day,
        features,
        stage / root / "forecast/a/average.parquet",
        {AT.year: stage / root / f"calendar/h/{AT.year}.json"},
        active["centerMap"],
        AT,
        "검토 이슈 #1",
        policy("truck", "t") if truck else None,
    )


def _select_forecast(tmp_path, inputs, region):
    models = tmp_path / "models"
    folder = regional_output(models, region) / "run-01" / "artifacts"
    copytree(inputs.forecast.folder, folder)
    candidates, errors = list_deployment_models(models, region=region)
    assert not errors
    [model] = candidates
    assert model.kind == "forecast"
    assert model.folder == folder
    assert model.manifest_sha256 == digest(folder / "manifest.json")
    return replace(inputs, forecast=_to_source(model, None))


@pytest.mark.parametrize(
    ("region", "tenant", "truck"), [("seoul", "001", True), ("daejeon", "002", False)]
)
def test_build_and_restore_from_catalog(tmp_path, monkeypatch, region, tenant, truck):
    monkeypatch.chdir(tmp_path)
    inputs = candidate_inputs(tmp_path, region, tenant, truck=truck)
    inputs = _select_forecast(tmp_path, inputs, region)
    output = tmp_path / "deployments"
    folder, coverage = build_split_bundle(output, region, "test-001", inputs)
    assert folder == output / region / "test-001"
    assert (folder / "COMPLETE").is_file()
    assert coverage == {
        "mapped": 1,
        "forecast": 1,
        "average": 1,
        "unmapped": 0,
        "mileage_center_unmapped": 0,
    }
    manifest = verify_deployment_package(folder)
    assert manifest.release["tenantId"] == tenant
    assert manifest.approval_reference == "검토 이슈 #1"
    assert "approved" not in manifest.release
    assert not any(f.key.endswith(("active.json", "resume.pt")) for f in manifest.files)
    policy = folder / "files" / f"models/{region}/policy/mileage/test-001/manifest.json"
    assert "private" not in policy.read_text(encoding="utf-8")
    release, checked = release_at(folder, inputs.slot)
    assert (release.truck != "RULE") == truck
    assert checked == coverage
    with pytest.raises(FileExistsError):
        build_split_bundle(output, region, "test-001", inputs)
    policy.write_bytes(b"bad")
    with pytest.raises(ValueError, match="SHA-256"):
        release_at(folder, inputs.slot)


@pytest.mark.parametrize(
    ("region", "tenant", "second", "outside"),
    [("seoul", "001", "102", "103"), ("daejeon", "002", "ST0004", "ST0005")],
)
def test_center_coverage(tmp_path, monkeypatch, region, tenant, second, outside):
    monkeypatch.chdir(tmp_path)
    inputs = candidate_inputs(tmp_path, region, tenant, truck=False)
    forecast = json.loads((inputs.forecast.folder / "manifest.json").read_bytes())
    forecast["category_values"]["station_no"].append(second)
    write_record(inputs.forecast.folder, forecast)
    inputs = _select_forecast(tmp_path, inputs, region)

    checkpoint = inputs.mileage.folder
    policy = json.loads((checkpoint / "manifest.json").read_bytes())
    policy["spec"]["policy"]["station_ids"].append(second)
    write_record(checkpoint, policy)
    checksum = digest(checkpoint / "manifest.json")
    (checkpoint / "COMPLETE").write_text(checksum, encoding="ascii")
    inputs = replace(inputs, mileage=ModelSource(checkpoint, checksum))

    with inputs.stations.open("a", encoding="utf-8", newline="") as csv_file:
        day = inputs.station_day
        csv_file.write(
            f"{tenant},svc-secondary,{second},new-center,20,36.2,127.2,{day}T00:00:00+09:00\n"
            f"{tenant},svc-outside,{outside},new-center,20,36.3,127.3,{day}T00:00:00+09:00\n"
        )
    for path, id_columns in (
        (inputs.features, ("sourceStationId", "station_no")),
        (inputs.average, ("sourceStationId",)),
    ):
        original = pq.read_table(path)
        added = original
        for column in id_columns:
            index = original.schema.get_field_index(column)
            added = added.set_column(index, column, pa.array([second] * len(added)))
        pq.write_table(pa.concat_tables([original, added]), path)

    folder, coverage = build_split_bundle(
        tmp_path / "deployments", region, "cc", inputs
    )
    assert coverage == {
        "mapped": 2,
        "forecast": 2,
        "average": 2,
        "unmapped": 1,
        "mileage_center_unmapped": 1,
    }
    _, restored = release_at(folder, inputs.slot)
    assert restored == coverage


def test_build_and_restore_truck_with_seoul_campaign(tmp_path, monkeypatch):
    if not hasattr(truck_partner, "truck_rules"):
        pytest.skip("서울 C0와 T의 학습 계약(#165)이 필요합니다.")
    monkeypatch.chdir(tmp_path)
    inputs = candidate_inputs(tmp_path, "seoul", "001")
    manifest = inputs.truck.folder / "manifest.json"
    original = json.loads(manifest.read_bytes())
    spec = original["spec"]
    spec["mileage_partner"] = {"policy": "C0"}
    day, data = next(iter(spec["inputs"]["days"].items()))
    campaign_day = date.fromisoformat(day).replace(month=5)
    campaign = SeoulCampaign(
        campaign_day, False, frozenset({"101"}), frozenset(), "synthetic"
    ).signature()
    spec["inputs"]["days"] = {
        campaign_day.isoformat(): {**data, "seoul_campaign": campaign}
    }
    write_record(inputs.truck.folder, original)
    checksum = digest(manifest)
    (inputs.truck.folder / "COMPLETE").write_text(checksum, encoding="ascii")
    inputs = replace(inputs, truck=ModelSource(inputs.truck.folder, checksum))

    folder, coverage = build_split_bundle(
        tmp_path / "deployments", "seoul", "c0", inputs
    )
    release, restored = release_at(folder, inputs.slot)
    assert restored == coverage
    assert release.truck.version == "c0"
    deployed = folder / "files/models/seoul/policy/truck/c0/manifest.json"
    [day] = json.loads(deployed.read_bytes())["spec"]["inputs"]["days"].values()
    assert day["seoul_campaign"] == campaign
    assert "source_path" not in day


@pytest.mark.parametrize(("region", "tenant"), [("seoul", "001"), ("daejeon", "002")])
@pytest.mark.parametrize(
    ("changed_file", "error"),
    [("manifest", "명세가 변경"), ("weight", "체크섬 불일치")],
)
def test_reject_forecast_changed_after_selection(
    tmp_path, monkeypatch, region, tenant, changed_file, error
):
    monkeypatch.chdir(tmp_path)
    inputs = candidate_inputs(tmp_path, region, tenant, truck=False)
    inputs = _select_forecast(tmp_path, inputs, region)
    source = inputs.forecast.folder
    record = json.loads((source / "manifest.json").read_bytes())
    if changed_file == "manifest":
        write_record(source, {**record, "run_title": "조회 후 변경"})
    else:
        (source / next(iter(record["models"].values()))).write_bytes(b"changed")

    output = tmp_path / "deployments"
    with pytest.raises(ValueError, match=error):
        build_split_bundle(output, region, "test-001", inputs)
    assert list(output.iterdir()) == []
