"""S3의 조건부 쓰기와 분리 API 로딩을 테스트 버킷으로 검증한다."""

from datetime import timedelta

import pytest
from test_split_bundle import AT
from test_split_deployment import candidate_inputs

from ai_backend.inference.s3_deployment import (
    DeploymentConflict,
    S3Deployment,
)
from ai_backend.inference.split_package import build_split_bundle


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
