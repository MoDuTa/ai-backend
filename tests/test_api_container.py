"""두 검증 이미지의 기본 바인딩과 렌더링된 Compose 설정을 확인한다."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_api_images_use_local_cli_defaults():
    entries = [
        json.loads(line.removeprefix("ENTRYPOINT "))
        for line in (ROOT / "Dockerfile.api").read_text(encoding="utf8").splitlines()
        if line.startswith("ENTRYPOINT ")
    ]
    assert len(entries) == 2
    for entry in entries:
        assert entry[:3] == ["python", "-m", "ai_backend.api.seoul"]
        assert "--host" not in entry


@pytest.mark.parametrize("target", ["average", "models"])
def test_compose_isolates_prediction_network(target, tmp_path):
    docker = shutil.which("docker")
    if (
        not docker
        or subprocess.run(
            [docker, "compose", "version"], check=False, capture_output=True
        ).returncode
    ):
        pytest.skip("Docker Compose CLI 필요")
    result = subprocess.run(
        [docker, "compose", "-f", "compose.api.yaml", "config", "--format", "json"],
        cwd=ROOT,
        env={
            **os.environ,
            "MODUTA_API_TARGET": target,
            "MODUTA_API_INPUT": str(tmp_path),
        },
        check=True,
        capture_output=True,
    )
    config = json.loads(result.stdout)
    service = config["services"]["prediction"]
    assert service["build"]["target"] == target
    [port] = service["ports"]
    assert port["host_ip"] == "127.0.0.1" and port["target"] == 8000
    assert set(service["networks"]) == {"validation"}
    network = config["networks"]["validation"]
    assert network["driver"] == "bridge" and not network.get("external")
    assert network["driver_opts"]["com.docker.network.bridge.enable_icc"] == "false"
    [volume] = service["volumes"]
    assert volume["target"] == "/inputs" and volume["read_only"]
