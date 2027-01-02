"""학습 플랫폼과 게시 도구가 공유하는 로컬 분리 API 배포 패키지."""

from collections.abc import Mapping
from datetime import date
from hashlib import file_digest, sha256
from os import fstat
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ai_backend.checkpoint_files import direct_path
from ai_backend.features.publish_directory import publish_directory
from ai_backend.training.prediction_horizons import PredictionHorizon

from .artifacts import SUFFIXES
from .auth import TENANT_REGIONS
from .package import validate_deployment_version

_FORECAST_FILES = {
    "manifest.json",
    "COMPLETE",
    "features.parquet",
    "average.parquet",
} | {
    f"{target}.{suffix}"
    for target in PredictionHorizon(120).targets
    for suffixes in SUFFIXES.values()
    for suffix in suffixes
}
_POLICY_FILES = {"manifest.json", "policy.pt", "COMPLETE"}


def _validate_object_key(region: str, tenant_id: str, key: str) -> None:
    """허용된 지역의 운영 파일 경로만 그대로 사용한다."""
    root, *parts = key.split("/")
    if root == "stations" and len(parts) == 2 and parts[0] == tenant_id:
        name = parts[1]
        if name.endswith(".csv"):
            try:
                if date.fromisoformat(name[:-4]).isoformat() == name[:-4]:
                    return
            except ValueError:
                pass
    if root == "models" and len(parts) >= 4 and parts[0] == region:
        family = parts[1]
        if len(parts) == 4 and family in {"forecast", "calendar"}:
            version, name = parts[2:]
            calendars = (
                len(name) == 9
                and name.endswith(".json")
                and name[:4].isascii()
                and name[:4].isdigit()
                and not name.startswith("0")
            )
            if (family == "forecast" and name in _FORECAST_FILES) or (
                family == "calendar" and calendars
            ):
                validate_deployment_version(version)
                return
        if len(parts) == 5 and family == "policy":
            kind, version, name = parts[2:]
            if kind in {"mileage", "truck"} and name in _POLICY_FILES:
                validate_deployment_version(version)
                return
    raise ValueError(f"배포 파일의 지역 또는 경로가 잘못되었습니다. {key}")


class DeploymentFile(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    key: str
    size: Annotated[int, Field(gt=0)]
    sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class DeploymentManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    schema_version: Literal[1]
    format: Literal["split-v2"]
    region: Literal["seoul", "daejeon"]
    tenant_id: str
    version: str
    files: Annotated[tuple[DeploymentFile, ...], Field(min_length=1)]
    release: dict[str, Any] | None = None
    approval_reference: str | None = None

    @model_validator(mode="after")
    def check_keys(self) -> Self:
        validate_deployment_version(self.version)
        if TENANT_REGIONS.get(self.tenant_id) != self.region:
            raise ValueError("배포 패키지의 지역과 지자체 번호가 다릅니다.")
        if self.release is not None and (
            self.release.get("format") != self.format
            or self.release.get("region") != self.region
            or self.release.get("tenantId") != self.tenant_id
            or self.release.get("version") != self.version
            or "approved" in self.release
            or not self.approval_reference
        ):
            raise ValueError("배포안의 지역·판본 또는 검토 근거를 확인하세요.")
        keys = set()
        for entry in self.files:
            _validate_object_key(self.region, self.tenant_id, entry.key)
            normalized = entry.key.casefold()
            if normalized in keys:
                raise ValueError(f"배포 파일 경로가 중복되었습니다. {entry.key}")
            keys.add(normalized)
        return self


def _readable_file(root: Path, path: Path) -> Path:
    if not direct_path(root, path) or not path.is_file():
        raise ValueError(f"배포 파일이 없거나 연결 경로입니다. {path}")
    return path


def _file_record(root: Path, key: str) -> DeploymentFile:
    path = _readable_file(root, root / "files" / key)
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
        size = fstat(stream.fileno()).st_size
    return DeploymentFile(key=key, size=size, sha256=digest)


def build_deployment_package(
    output: Path,
    region: str,
    version: str,
    files: Mapping[str, Path],
    *,
    release: dict | None = None,
    approval_reference: str | None = None,
) -> Path:
    """준비된 운영 파일을 output/<지역>/<판본>에 스냅샷으로 저장한다."""
    tenant_id = next(
        (tid for tid, name in TENANT_REGIONS.items() if name == region), None
    )
    if tenant_id is None:
        raise ValueError("지원하지 않는 배포 지역입니다.")
    validate_deployment_version(version)
    for key in files:
        _validate_object_key(region, tenant_id, key)
    if not files or len({key.casefold() for key in files}) != len(files):
        raise ValueError("배포 파일이 없거나 경로가 중복되었습니다.")

    destination = output / region / version
    if not direct_path(output, destination) or destination.exists():
        raise FileExistsError(f"비어 있는 새 배포 경로가 필요합니다. {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".build-") as temp:
        stage = Path(temp) / "candidate"
        payload = stage / "files"
        for key, source in files.items():
            target = payload / key
            target.parent.mkdir(parents=True, exist_ok=True)
            copyfile(_readable_file(source.parent, source), target)
        manifest = DeploymentManifest(
            schema_version=1,
            format="split-v2",
            region=region,
            tenant_id=tenant_id,
            version=version,
            files=tuple(_file_record(stage, key) for key in sorted(files)),
            release=release,
            approval_reference=approval_reference,
        )
        raw = (manifest.model_dump_json(indent=2) + "\n").encode("utf-8")
        (stage / "deployment.json").write_bytes(raw)
        (stage / "COMPLETE").write_bytes(sha256(raw).hexdigest().encode("ascii"))
        publish_directory(stage, destination)
    return destination


def verify_deployment_package(folder: Path) -> DeploymentManifest:
    """패키지 명세와 업로드 대상 파일의 현재 바이트를 대조한다."""
    raw = _readable_file(folder, folder / "deployment.json").read_bytes()
    complete = _readable_file(folder, folder / "COMPLETE").read_bytes()
    if complete != sha256(raw).hexdigest().encode("ascii"):
        raise ValueError("배포 패키지의 명세와 완료 표시가 다릅니다.")
    manifest = DeploymentManifest.model_validate_json(raw)
    for entry in manifest.files:
        if _file_record(folder, entry.key) != entry:
            raise ValueError(f"배포 파일의 크기 또는 SHA-256이 다릅니다. {entry.key}")
    return manifest
