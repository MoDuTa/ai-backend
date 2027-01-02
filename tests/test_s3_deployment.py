"""S3의 조건부 쓰기와 분리 API 로딩을 테스트 버킷으로 검증한다."""

import json
from datetime import timedelta

import pyarrow.parquet as pq
import pytest
from conftest import MemoryS3Error
from test_split_bundle import AT
from test_split_deployment import _add_second_station, candidate_inputs

from ai_backend.api.independent_bundle import BundleResolver, s3_reader
from ai_backend.inference.s3_deployment import (
    ActiveReleaseUnavailable,
    DeploymentConflict,
    S3Deployment,
)
from ai_backend.inference.split_package import build_split_bundle
from ai_backend.inference.stations import s3_updates


@pytest.mark.parametrize(
    ("region", "tenant", "other_region"),
    [("seoul", "001", "daejeon"), ("daejeon", "002", "seoul")],
)
def test_s3_publish_retry_conflict_and_rollback(
    tmp_path, memory_s3, region, tenant, other_region
):
    inputs = candidate_inputs(tmp_path, region, tenant)
    output = tmp_path / "deployments"
    one, _ = build_split_bundle(output, region, "one", inputs)
    two, _ = build_split_bundle(output, region, "two", inputs)
    client = memory_s3(AT - timedelta(days=2))
    publisher = S3Deployment(client, "test-only")
    prefix = f"models/{region}"
    pointer = f"{prefix}/active.json"
    other = f"models/{other_region}/active.json"
    client.objects[other] = (b"independent", None)

    client.fail_on = f"{prefix}/policy/mileage/one/policy.pt"
    with pytest.raises(RuntimeError, match="모의 S3 응답: 500"):
        publisher.upload(one)
    assert pointer not in client.objects
    key = f"{prefix}/deployments/one/deployment.json"
    assert key not in client.objects

    results = []
    first = publisher.upload(
        one, progress=lambda seen, total: results.append((seen, total))
    )
    assert first.created > 0 and first.reused > 0 and first.manifest_key == key
    assert results[-1][0] == results[-1][1] == first.created + first.reused
    assert publisher.upload(one).created == 0
    assert pointer not in client.objects
    initial = publisher.read_pointer(region)
    assert publisher.activate(one, initial, AT) == "one"
    old = publisher.read_pointer(region)

    publisher.upload(two)
    with pytest.raises(DeploymentConflict, match="현재 판본"):
        publisher.activate(two, initial, AT)
    assert publisher.read_pointer(region) == old
    assert publisher.activate(two, old, AT) == "two"
    assert publisher.archived_versions(region) == ["one"]
    assert publisher.rollback("one", publisher.read_pointer(region), AT) == "one"
    assert publisher.archived_versions(region) == ["two", "one"]
    assert client.objects[other][0] == b"independent"

    client.objects[f"{prefix}/forecast/two/average.parquet"] = (b"untrusted", None)
    with pytest.raises(DeploymentConflict, match="다른 내용"):
        publisher.activate(two, publisher.read_pointer(region), AT)
    assert publisher.read_pointer(region) == old


def test_pointer_conditions_prevent_lost_update(tmp_path, memory_s3):
    inputs = candidate_inputs(tmp_path, "daejeon", "002", truck=False)
    output = tmp_path / "deployments"
    one, _ = build_split_bundle(output, "daejeon", "one", inputs)
    client = memory_s3(AT - timedelta(days=2))
    publisher = S3Deployment(client, "test-only", current_slot=lambda: AT)
    publisher.upload(one)
    before = publisher.read_pointer("daejeon")
    client.before_switch = b"other operator"
    with pytest.raises(DeploymentConflict, match="직전에"):
        publisher.activate(one, before, AT)
    assert client.objects["models/daejeon/active.json"][0] == b"other operator"


@pytest.mark.parametrize(("replace_active", "status"), [(False, 409), (True, 412)])
def test_switch_accepts_lost_response_when_pointer_matches(
    tmp_path, memory_s3, monkeypatch, replace_active, status
):
    region, tenant = "daejeon", "002"
    inputs = candidate_inputs(tmp_path, region, tenant, truck=False)
    output = tmp_path / "deployments"
    client = memory_s3(AT - timedelta(days=2))
    publisher = S3Deployment(client, "test-only")
    if replace_active:
        one, _ = build_split_bundle(output, region, "one", inputs)
        publisher.upload(one)
        publisher.activate(one, publisher.read_pointer(region), AT)
    candidate, _ = build_split_bundle(output, region, "two", inputs)
    publisher.upload(candidate)

    put = client.put_object

    def lose_response(**options):
        put(**options)
        if options["Key"] == f"models/{region}/active.json":
            raise MemoryS3Error(status)

    monkeypatch.setattr(client, "put_object", lose_response)
    assert publisher.activate(candidate, publisher.read_pointer(region), AT) == "two"
    assert publisher.read_pointer(region).version == "two"


def test_legacy_archive_can_reactivate_without_rewriting_archive(tmp_path, memory_s3):
    region, tenant = "seoul", "001"
    inputs = candidate_inputs(tmp_path, region, tenant, truck=False)
    output = tmp_path / "deployments"
    one, _ = build_split_bundle(output, region, "one", inputs)
    two, _ = build_split_bundle(output, region, "two", inputs)
    client = memory_s3(AT - timedelta(days=2))
    publisher = S3Deployment(client, "test-only")
    publisher.upload(one)
    publisher.activate(one, publisher.read_pointer(region), AT)
    pointer_key = f"models/{region}/active.json"
    old = json.loads(client.objects[pointer_key][0])
    assert old.pop("synthetic") is False
    legacy = json.dumps(old).encode()
    archive_key = f"models/{region}/releases/one/active.json"
    client.objects[pointer_key] = client.objects[archive_key] = (legacy, None)

    publisher.upload(two)
    publisher.activate(two, publisher.read_pointer(region), AT)
    assert publisher.activate(one, publisher.read_pointer(region), AT) == "one"
    assert client.objects[archive_key][0] == legacy

    two_archive = f"models/{region}/releases/two/active.json"
    changed = json.loads(client.objects[two_archive][0])
    changed["average"]["sha256"] = "0" * 64
    client.objects[two_archive] = (json.dumps(changed).encode(), None)
    pointer = publisher.read_pointer(region)
    with pytest.raises(DeploymentConflict, match="다른 내용으로 보관된"):
        publisher.activate(two, pointer, AT)
    assert publisher.read_pointer(region) == pointer


def _resolver(client, clock):
    return BundleResolver(
        s3_reader("test-only", client=client),
        clock=clock,
        split=True,
        station_updates=s3_updates(client, "test-only"),
    )


@pytest.mark.parametrize(
    ("region", "tenant", "second"),
    [("seoul", "001", "102"), ("daejeon", "002", "ST0004")],
)
def test_rollback_cannot_reduce_coverage_for_warm_or_new_pod(
    tmp_path, memory_s3, region, tenant, second
):
    inputs = _add_second_station(
        candidate_inputs(tmp_path, region, tenant, truck=False), tenant, second
    )
    output = tmp_path / "deployments"
    features = pq.read_table(inputs.features)
    pq.write_table(features.slice(0, 1), inputs.features)
    one, _ = build_split_bundle(output, region, "one", inputs)
    pq.write_table(features, inputs.features)
    two, _ = build_split_bundle(output, region, "two", inputs)
    client = memory_s3(AT - timedelta(days=2))
    publisher = S3Deployment(client, "test-only")
    publisher.upload(one)
    publisher.activate(one, publisher.read_pointer(region), AT)
    publisher.upload(two)
    publisher.activate(two, publisher.read_pointer(region), AT)

    now = AT - timedelta(minutes=3)
    warm = _resolver(client, lambda: now)
    assert warm(tenant).version == "two"
    pointer = publisher.read_pointer(region)
    with pytest.raises(ValueError, match="예측·배차 범위를 줄입니다"):
        publisher.rollback("one", pointer, AT)
    assert publisher.read_pointer(region) == pointer
    now = AT
    for pod in (warm, _resolver(client, lambda: now)):
        runtime = pod(tenant)
        assert runtime.version == "two"
        assert second in runtime.forecast.coverage_at(AT)


@pytest.mark.parametrize(
    ("region", "tenant", "missing"),
    [("seoul", "001", False), ("daejeon", "002", True)],
)
def test_operating_file_damage_requires_explicit_recovery(
    tmp_path, memory_s3, region, tenant, missing
):
    inputs = candidate_inputs(tmp_path, region, tenant, truck=False)
    output = tmp_path / "deployments"
    one, _ = build_split_bundle(output, region, "one", inputs)
    two, _ = build_split_bundle(output, region, "two", inputs)
    client = memory_s3(AT - timedelta(days=2))
    publisher = S3Deployment(client, "test-only")
    publisher.upload(one)
    publisher.activate(one, publisher.read_pointer(region), AT)
    pointer = publisher.read_pointer(region)
    publisher.upload(two)
    assert publisher.archived_versions(region) == []
    with pytest.raises(ValueError, match="일반 전환"):
        publisher.activate(two, pointer, AT, recovery=True)

    now = AT - timedelta(minutes=3)
    warm = _resolver(client, lambda: now)
    assert warm(tenant).version == "one"
    key = f"models/{region}/forecast/one/average.parquet"
    if missing:
        del client.objects[key]
    else:
        client.objects[key] = (b"damaged", None)
    with pytest.raises(
        ActiveReleaseUnavailable, match="제공 범위를 비교하지 못했습니다"
    ):
        publisher.activate(two, pointer, AT)
    assert publisher.read_pointer(region) == pointer
    assert _resolver(client, lambda: AT)(tenant) is None

    candidate_key = f"models/{region}/forecast/two/average.parquet"
    original = client.objects.pop(candidate_key)
    with pytest.raises(ValueError, match="게시된 배포 파일이 누락"):
        publisher.activate(two, pointer, AT, recovery=True)
    assert publisher.read_pointer(region) == pointer
    client.objects[candidate_key] = original

    assert publisher.activate(two, pointer, AT, recovery=True) == "two"
    now = AT
    for pod in (warm, _resolver(client, lambda: now)):
        runtime = pod(tenant)
        assert runtime.version == "two"
        assert not runtime.missing_at(AT)
