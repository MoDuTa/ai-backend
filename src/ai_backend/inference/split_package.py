"""학습 산출물과 적용 시점의 운영 입력으로 분리 API 배포 후보를 만든다."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from ai_backend.checkpoint_files import direct_path
from ai_backend.features.publish_directory import publish_directory

from .artifacts import MIB
from .auth import TENANT_REGIONS
from .deployment import build_deployment_package, verify_deployment_package
from .package import (
    _copy,
    _digest,
    build_package,
    check_policy_deployment_compatibility,
    validate_deployment_version,
)
from .stations import APPLY, MAX_BYTES


@dataclass(frozen=True)
class ModelSource:
    folder: Path
    manifest_sha256: str


@dataclass(frozen=True)
class BundleInputs:
    forecast: ModelSource
    mileage: ModelSource
    stations: Path
    station_day: date
    features: Path
    average: Path
    calendars: Mapping[int, Path]
    center_map: Mapping[str, str]
    slot: datetime
    approval_reference: str
    truck: ModelSource | None = None
    neighbors: Path | None = None


def _checkpoint_export(source: ModelSource, folder: Path, region: str, kind: str):
    from ai_backend.rebalancing.version import check_checkpoint

    origin = source.folder
    manifest, complete = (origin / name for name in ("manifest.json", "COMPLETE"))
    if not all(
        direct_path(origin, path) and path.is_file() for path in (manifest, complete)
    ):
        raise ValueError("선택한 체크포인트의 명세와 완료 표시가 필요합니다.")
    if manifest.stat().st_size > 16 * MIB:
        raise ValueError("정책 원본 명세는 16 MiB 이하여야 합니다.")
    raw = manifest.read_bytes()
    if sha256(raw).hexdigest() != source.manifest_sha256 or (
        complete.read_text(encoding="ascii").strip() != source.manifest_sha256
    ):
        raise ValueError("선택한 체크포인트가 바뀌었습니다. 목록을 다시 불러오세요.")
    record = json.loads(raw)
    check_checkpoint(record, region, "main")
    spec = record["spec"]
    steps = record["steps"]
    if (
        spec["policy"]["policy"] != kind
        or record.get("local_only") is not True
        or type(steps) is not int
        or steps <= 0
        or origin.name != f"step-{steps:09d}"
        or origin.parent.name != record["run_id"]
        or sum(u["steps"] for u in record["updates"]) != steps
    ):
        raise ValueError("선택한 정책과 체크포인트의 실행 ID·학습 단계가 다릅니다.")
    check_policy_deployment_compatibility(spec)
    # 학습 경로, 실행자, 재개 상태를 제외하고 복원에 필요한 항목을 남긴다.
    spec_keys = (
        "region",
        "purpose",
        "policy",
        "holidays",
        "independent",
        "predictor_version",
        "experiment",
        "execution",
        "dispatch",
        "mileage_partner",
    )
    compact = {key: spec[key] for key in spec_keys if key in spec}
    compact["experiment"] = {
        key: spec["experiment"][key]
        for key in ("lead_minutes", "approved_points")
        if key in spec["experiment"]
    }
    compact["independent"] = {
        key: spec["independent"][key]
        for key in ("region", "budget_mode", "preflight_sha256", "input_sha256")
        if key in spec["independent"]
    }
    compact["inputs"] = {
        "days": {
            day: {
                key: item[key]
                for key in ("forecast_model", "routes", "seoul_campaign")
                if key in item
            }
            for day, item in spec["inputs"]["days"].items()
        }
    }
    # 배차 판본 비교에는 실제 라우팅 설정과 주기만 사용한다.
    for item in compact["inputs"]["days"].values():
        if isinstance(item.get("routes"), dict):
            item["routes"] = {
                key: item["routes"][key]
                for key in ("routing", "cadence")
                if key in item["routes"]
            }
    if kind == "T":
        from .split_truck import check_deployment_campaign

        check_deployment_campaign(spec)
        compact["rewards"] = {"approved_points": spec["rewards"]["approved_points"]}
    updates = (
        [
            {key: row[key] for key in ("actions", "forced_actions")}
            for row in record["updates"]
        ]
        if kind == "T"
        else []
    )
    digest = record["sha256"]["policy.pt"]
    folder.mkdir(parents=True)
    if (origin / "policy.pt").stat().st_size > 8 * MIB:
        raise ValueError("정책 가중치는 8 MiB 이하여야 합니다.")
    _copy(origin / "policy.pt", folder / "policy.pt", digest)
    payload = json.dumps(
        {
            "schema": record["schema"],
            "steps": steps,
            "spec": compact,
            "local_only": False,
            "run_id": record["run_id"],
            "source_manifest_sha256": source.manifest_sha256,
            "updates": updates,
            "sha256": {"policy.pt": digest},
            "normalization": record["normalization"],
        },
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
    ).encode()
    (folder / "manifest.json").write_bytes(payload)
    (folder / "COMPLETE").write_text(sha256(payload).hexdigest(), encoding="ascii")


def release_at(folder: Path, slot: datetime):
    """패키지 바이트와 서비스 로더, 지정 회차의 예측·배차 입력을 검증한다."""
    from ai_backend.api.independent import KST
    from ai_backend.api.independent_artifacts import Release, load_release
    from ai_backend.api.independent_bundle import local_reader

    from .split_truck import LoadedTruckPolicy

    manifest = verify_deployment_package(folder)
    if manifest.release is None:
        raise ValueError("분리 API 배포안이 들어 있는 패키지가 필요합니다.")
    _check_slot(slot)
    if slot.tzinfo != KST:
        slot = slot.astimezone(KST)
    release = Release.model_validate_json(
        json.dumps({**manifest.release, "approved": True})
    )
    if release.synthetic or release.stations.day > (slot - APPLY).date():
        raise ValueError("적용 가능한 운영 대여소 기준판이 필요합니다.")
    if not release.forecast or str(slot.year) not in release.calendars:
        raise ValueError("지정 회차의 모델 C와 연도별 공휴일이 필요합니다.")
    reader = local_reader(folder / "files")
    keys = {item.key for item in manifest.files}

    def read(key, limit, *, version_id=None):
        if key not in keys:
            raise ValueError(f"배포 목록에 없는 파일입니다. {key}")
        return reader(key, limit, version_id=version_id)

    runtime = load_release(read, manifest.tenant_id, release, slot=slot)
    if runtime.missing_at(slot):
        raise ValueError("지정 회차의 수요 예측 또는 배차용 과거 평균이 없습니다.")
    sources = {row.source_id for row in runtime.stations.values()}
    forecast = runtime.forecast.coverage_at(slot) & sources
    dispatch = runtime.average.coverage_at(slot, full_plan=True) & sources
    policy_centers = set(runtime.mileage.layout.center_ids)
    if not forecast or not dispatch:
        raise ValueError("지정 회차에 예측·배차 입력을 연결할 대여소가 필요합니다.")
    coverage = {
        "mapped": len(sources),
        "forecast": len(forecast),
        "average": len(dispatch),
        "unmapped": len(runtime.unsupported_station_ids),
        "mileage_center_unmapped": sum(
            row.center_id not in policy_centers for row in runtime.stations.values()
        ),
    }
    if release.truck != "RULE":
        truck = runtime.truck
        if not isinstance(truck, LoadedTruckPolicy):
            raise ValueError("트럭 T의 학습 대여소·센터 명세가 없습니다.")
        truck_stations = set(truck.layout.station_ids)
        truck_centers = set(truck.layout.center_ids)
        mapped = sum(
            row.source_id in truck_stations and row.center_id in truck_centers
            for row in runtime.stations.values()
        )
        if not mapped:
            raise ValueError("트럭 T에 연결되는 운영 대여소·센터 매핑이 없습니다.")
        coverage.update(truck_mapped=mapped, truck_unmapped=len(sources) - mapped)
    return release, coverage


def _check_slot(slot: datetime) -> None:
    from ai_backend.api.independent import KST

    if slot.utcoffset() != KST.utcoffset(slot) or (
        slot.minute % 10 or slot.second or slot.microsecond
    ):
        raise ValueError("검증 시각은 한국 시각의 10분 경계여야 합니다.")


def build_split_bundle(output: Path, region: str, version: str, inputs: BundleInputs):
    from ai_backend.api.independent_artifacts import (
        LEAD,
        Release,
        _mileage,
        _stations,
        probe_offer,
    )
    from ai_backend.api.independent_bundle import local_reader

    validate_deployment_version(version)
    tenant = next((k for k, v in TENANT_REGIONS.items() if v == region), None)
    if tenant is None:
        raise ValueError("지원하지 않는 배포 지역입니다.")
    slot = inputs.slot
    _check_slot(slot)
    if not inputs.approval_reference.strip() or len(inputs.approval_reference) > 300:
        raise ValueError("모델 선정·자료 공유 검토 근거를 300자 이내로 입력하세요.")
    if inputs.station_day > (slot - APPLY).date() or slot.year not in inputs.calendars:
        raise ValueError("회차에 적용되는 대여소 기준일과 공휴일 연도를 선택하세요.")
    target = output / region / version
    if not direct_path(output, target) or target.exists():
        raise FileExistsError(f"새 배포 판본을 입력하세요. {version}")

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output, prefix=".bundle-") as tmp:
        temporary = Path(tmp)
        stage = temporary / "stage"
        root = f"models/{region}"

        def prepare(key, original, limit):
            path = stage / key
            path.parent.mkdir(parents=True, exist_ok=True)
            if original.stat().st_size > limit:
                raise ValueError(f"운영 입력 크기 제한 초과 · {original.name}")
            digest = _digest(original)
            _copy(original, path, digest)
            return digest

        def ref(digest):
            return {"version": version, "sha256": digest}

        forecast = build_package(
            inputs.forecast.folder,
            stage,
            region,
            "forecast",
            version,
            split_features=inputs.features,
            neighbors=inputs.neighbors,
            expected_manifest=inputs.forecast.manifest_sha256,
        )
        policies = {}
        for name, kind, source in (
            ("mileage", "E0-A", inputs.mileage),
            ("truck", "T", inputs.truck),
        ):
            if source is not None:
                folder = stage / root / "policy" / name / version
                _checkpoint_export(source, folder, region, kind)
                policies[name] = ref(_digest(folder / "manifest.json"))

        day = inputs.station_day.isoformat()
        station = prepare(f"stations/{tenant}/{day}.csv", inputs.stations, MAX_BYTES)
        average = prepare(
            f"{root}/forecast/{version}/average.parquet", inputs.average, 128 * MIB
        )
        calendars = {
            str(year): ref(prepare(f"{root}/calendar/{version}/{year}.json", path, MIB))
            for year, path in inputs.calendars.items()
            if type(year) is int and 1000 <= year <= 9999
        }
        if len(calendars) != len(inputs.calendars):
            raise ValueError("공휴일 연도는 네 자리 숫자여야 합니다.")
        data = {
            "format": "split-v2",
            "tenantId": tenant,
            "region": region,
            "version": version,
            "stations": {"day": day, "sha256": station},
            "forecast": ref(_digest(forecast / "manifest.json")),
            "average": ref(average),
            "centerMap": dict(inputs.center_map),
            "calendars": calendars,
            "truck": "RULE",
            "probe": {
                "stationId": "pending",
                "at": slot.isoformat(),
                "expected": "none",
            },
            **policies,
        }
        release = Release.model_validate_json(json.dumps({**data, "approved": True}))
        read = local_reader(stage)
        model = _mileage(read, release)
        stations, _, _, _ = _stations(
            read, release, slot - LEAD, set(model.layout.station_ids)
        )
        compatible = sorted(
            name
            for name, row in stations.items()
            if row.center_id in model.layout.center_ids
        )
        if not compatible:
            raise ValueError("선택한 정책과 연결되는 대여소·센터 매핑이 없습니다.")
        name = compatible[0]
        data["probe"] = {
            "stationId": name,
            "at": slot.isoformat(),
            "expected": probe_offer(model, region, stations[name], slot),
        }
        draft = Release.model_validate_json(
            json.dumps({**data, "approved": True})
        ).model_dump(
            mode="json",
            by_alias=True,
            exclude={"approved"},
            exclude_none=True,
        )
        files = {
            path.relative_to(stage).as_posix(): path
            for path in stage.rglob("*")
            if path.is_file()
        }
        candidate = build_deployment_package(
            temporary / "verified",
            region,
            version,
            files,
            release=draft,
            approval_reference=inputs.approval_reference.strip(),
        )
        _, coverage = release_at(candidate, slot)
        target.parent.mkdir(exist_ok=True)
        publish_directory(candidate, target)
    return target, coverage
