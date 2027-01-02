"""지역별 패키지 경로와 파일 무결성 검증."""

import json
from hashlib import sha256

import pytest

from ai_backend.inference.deployment import (
    build_deployment_package,
    verify_deployment_package,
)


@pytest.mark.parametrize(("region", "tenant"), [("seoul", "001"), ("daejeon", "002")])
def test_package_records_object_keys_and_copies_payload(tmp_path, region, tenant):
    model = tmp_path / "model"
    model.write_bytes(b"weights")
    stations = tmp_path / "stations"
    stations.write_bytes(b"stationId,stationNo")
    inputs = {
        f"stations/{tenant}/2026-12-31.csv": stations,
        f"models/{region}/forecast/model-01/rental_0_30.ubj": model,
        f"models/{region}/calendar/h01/2027.json": stations,
        f"models/{region}/forecast/model-avg/average.parquet": stations,
    }
    output = tmp_path / "packages"
    package = build_deployment_package(output, region, "release-01", inputs)

    assert package == output / region / "release-01"
    model.write_bytes(b"changed training file")
    manifest = verify_deployment_package(package)
    assert (manifest.format, manifest.region, manifest.tenant_id, manifest.version) == (
        "split-v2",
        region,
        tenant,
        "release-01",
    )
    assert [file.key for file in manifest.files] == sorted(inputs)
    forecast = next(entry for entry in manifest.files if entry.key.endswith(".ubj"))
    assert forecast.size == len(b"weights")
    assert forecast.sha256 == sha256(b"weights").hexdigest()
    assert (package / "files" / forecast.key).read_bytes() == b"weights"

    with pytest.raises(FileExistsError, match="새 배포 경로"):
        build_deployment_package(output, region, "release-01", inputs)
    assert verify_deployment_package(package) == manifest


@pytest.mark.parametrize(
    "key",
    [
        "../stations/001/2026-12-31.csv",
        "stations/002/2026-12-31.csv",
        "stations/001/2026-02-30.csv",
        "models/daejeon/forecast/v01/manifest.json",
        "models/seoul/active.json",
        "models/seoul/policy/mileage/v01/resume.pt",
        "models/seoul/policy/truck/v01/../policy.pt",
        r"models/seoul/forecast/v01\other/manifest.json",
    ],
)
def test_package_rejects_invalid_keys(tmp_path, key):
    with pytest.raises(ValueError, match="지역 또는 경로|40자"):
        build_deployment_package(tmp_path, "seoul", "01", {key: tmp_path / "missing"})
    assert not (tmp_path / "seoul").exists()


@pytest.mark.parametrize("version", ["../v01", "x" * 41, ".v01"])
def test_package_version_matches_server_id_limit(tmp_path, version):
    with pytest.raises(ValueError, match="40자"):
        build_deployment_package(tmp_path, "seoul", version, {})


@pytest.mark.parametrize("damage", ["payload", "missing", "manifest", "marker"])
def test_verification_checks_stored_package(tmp_path, damage):
    source = tmp_path / "artifact"
    source.write_bytes(b"abc")
    key = "models/seoul/policy/truck/t1/policy.pt"
    package = build_deployment_package(tmp_path, "seoul", "01", {key: source})
    if damage == "payload":
        (package / "files" / key).write_bytes(b"xyz")  # 크기가 같아도 탐지한다.
    elif damage == "missing":
        (package / "files" / key).unlink()
    elif damage == "manifest":
        (package / "deployment.json").write_bytes(b"{}")
    else:
        (package / "COMPLETE").unlink()
    with pytest.raises(ValueError, match="SHA-256|완료 표시|파일이 없"):
        verify_deployment_package(package)


def test_copy_failure_leaves_version_available_for_retry(tmp_path):
    source = tmp_path / "artifact"
    source.write_bytes(b"weights")
    missing = tmp_path / "missing"
    files = {
        "models/seoul/policy/mileage/e01/policy.pt": source,
        "models/seoul/policy/truck/t01/policy.pt": missing,
    }
    with pytest.raises(ValueError, match="파일이 없"):
        build_deployment_package(tmp_path, "seoul", "retry", files)
    assert not list((tmp_path / "seoul").iterdir())

    missing.write_bytes(b"truck weights")
    package = build_deployment_package(tmp_path, "seoul", "retry", files)
    assert len(verify_deployment_package(package).files) == 2


def test_valid_marker_does_not_bypass_region_validation(tmp_path):
    source = tmp_path / "artifact"
    source.write_bytes(b"weights")
    key = "models/seoul/policy/truck/t1/policy.pt"
    package = build_deployment_package(tmp_path, "seoul", "01", {key: source})
    manifest = package / "deployment.json"
    data = json.loads(manifest.read_bytes())
    data["tenant_id"] = "002"
    raw = json.dumps(data).encode("utf-8")
    manifest.write_bytes(raw)
    (package / "COMPLETE").write_bytes(sha256(raw).hexdigest().encode("ascii"))

    with pytest.raises(ValueError, match="지역과 지자체"):
        verify_deployment_package(package)
