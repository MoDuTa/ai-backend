"""월별 데이터 준비·재사용·검증·공유. Prefect 실행 기록이나 모델 학습과 독립적이다."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import pyarrow.parquet as pq

from ai_backend.features import local_data, target_bundle, unified
from ai_backend.features.build_monthly_dataset import BuildStage, build_monthly_dataset
from ai_backend.features.custom_features import load_custom_features
from ai_backend.features.daejeon_monthly import (
    source_path,
    target_path,
    validate_prebuilt,
)
from ai_backend.features.data_versions import checksum, dataset_checksum, file_versions
from ai_backend.features.dataset_catalog import MONTH_PATTERN, feature_profile
from ai_backend.features.dataset_sharing import (
    QUALITY_FILE,
    publish_monthly_dataset,
)
from ai_backend.features.drive_catalog import read_catalog
from ai_backend.features.monthly_inputs import (
    DAEJEON_PRESSURE_RELEASE,
    DAEJEON_WEATHER_VERSION,
    PRESSURE_RELEASE,
    WEATHER_LAG_MINUTES,
    MonthInputs,
    find_month_inputs,
)
from ai_backend.features.monthly_quality import read_quality, read_report
from ai_backend.features.profile_versions import GRID_GROUPS, WEATHER_POLICY
from ai_backend.features.regions import (
    DAEJEON,
    SEOUL,
    nationwide_destination,
    regional_output,
)
from ai_backend.features.registry import DAEJEON_PROFILE, DAEJEON_PROFILE_BASIS
from ai_backend.features.station_batches import BatchCallback
from ai_backend.flows.seoul_preparation import prepare_seoul_inputs
from ai_backend.preprocessing.neighbor_usage_nd import nd_metadata
from ai_backend.preprocessing.rental_profile_pf import pf_metadata
from ai_backend.storage.inputs import comparable_sources
from ai_backend.training import daejeon_policy
from ai_backend.training.build_targets import ESTIMATED_TARGET_BASIS
from ai_backend.training.model_c_data import manifest_target_basis
from ai_backend.training.prediction_horizons import DEFAULT_HORIZON, PredictionHorizon


def _receipt_extended(inputs: MonthInputs, paths: tuple[Path, ...], prior: object) -> bool:
    """이전 명세의 적용 범위를 증명할 수 없는 월에는 전체 해시 일치를 요구한다."""
    from ai_backend.training.daejeon_targets import prebuilt_scope, receipt_scope

    if not isinstance(prior, dict):
        return False
    last = prior.get("last_month")
    if not isinstance(last, str) or not MONTH_PATTERN.fullmatch(last):
        return False
    try:
        if "prebuilt_release" in inputs.files:
            release = validate_prebuilt(
                paths[0], inputs.start.strftime("%Y-%m"), inputs.files.get("station_identity"),
                checksum(inputs.files["rentals"][0]),
            )
            scope = prebuilt_scope(inputs, release)
        else:
            scope = receipt_scope(inputs, paths)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("대전 정답 또는 10분 실적 명세가 올바르지 않습니다.") from exc
    return scope is not None and last < scope["last_month"] and prior.get("sha256") == scope["sha256"]


def _verification_snapshot(folder: Path, manifest: dict, policy: str | None):
    # 기록 정책은 조회 도중 추정 정답만 추가돼도 같은 학습 입력을 사용한다.
    recorded = policy is None or policy == target_bundle.policies(manifest.get("region"))[0]
    return unified.read_coverage_snapshot(folder, manifest, refresh=recorded)


def verified_dataset_id(folder: Path, manifest: dict, policy=None) -> str:
    """정책 검사를 마친 월과 구버전 게시 재시도에서 동일하게 파일 무결성을 확인한다."""
    month = folder.name
    if manifest.get("unified_schema") or folder.parent.name.startswith(unified.PREFIX):
        manifest, coverage = _verification_snapshot(folder, manifest, policy)
        if target_bundle.is_bundle(manifest):
            target_bundle.check_bundle(manifest, coverage, folder)
            unified.validate_fields(folder / "features.parquet", manifest["unified_schema"])
            return target_bundle.choose(manifest, policy)["dataset_id"]
        unified.validate_fields(folder / "features.parquet", manifest["unified_schema"])
    quality = read_quality(folder / "quality.json", preserve_io=True)
    files = (folder / "features.parquet", folder / "targets.parquet")
    if not quality or not all(path.is_file() for path in files):
        raise ValueError(
            f"{month} 학습셋 파일 또는 품질 기록이 불완전합니다. {folder}"
        )
    versions = file_versions(files)
    dataset_id = dataset_checksum(files)
    rows = tuple(pq.read_metadata(path).num_rows for path in files)
    if (
        dataset_id != manifest.get("dataset_id")
        or dataset_id != quality["dataset_id"]
        or rows != (manifest.get("feature_rows"), manifest.get("target_rows"))
        or rows != (quality.get("feature_rows"), quality.get("target_rows"))
        or not all(rows)
        or file_versions(files) != versions
    ):
        raise ValueError(
            f"{month} 학습셋 체크섬 또는 행 수가 품질 기록과 다릅니다."
        )
    return dataset_id


@dataclass(frozen=True)
class MonthlyPipeline:
    drive: Path
    datasets: Path
    features: tuple[str, ...]
    region: str
    prepare_missing: bool = False
    include_estimated_zeros: bool = False
    target_policy: str | None = None
    station_identity: bool | None = None
    horizon: PredictionHorizon = DEFAULT_HORIZON
    unified_revision: int | None = None

    def __post_init__(self) -> None:
        if self.region not in (SEOUL, DAEJEON):
            raise ValueError("이 지역은 월별 학습셋 생성을 지원하지 않습니다.")
        if self.region == SEOUL and (
            self.target_policy is not None or self.station_identity
        ):
            raise ValueError("서울에는 대전 정답 정책을 적용할 수 없습니다.")
        if self.region == DAEJEON:
            if (
                self.target_policy is not None
                and self.target_policy not in daejeon_policy.BASES
            ):
                raise ValueError("대전 정답 정책 A·B·C 중 하나를 선택하세요.")
            if self.station_identity is None:
                table = source_path(self.drive, "station_identity", "")
                object.__setattr__(self, "station_identity", table.is_file())
            if self.include_estimated_zeros:
                raise ValueError(
                    "대전은 기록 기반 A 또는 추정 0건을 포함하는 정책 B·C를 선택하세요."
                )
            if self.prepare_missing:
                raise ValueError(
                    "대전은 정제된 입력이 필요합니다. 자동 정제를 해제하세요."
                )

        if self.unified_revision is not None:
            custom = load_custom_features(self.drive, strict_io=True) if self.region == SEOUL else {}
            groups = unified.groups_for(self.region, custom)
            if self.features and self.features != groups:
                raise ValueError("공통 피처 정의가 달라졌습니다. 다시 확인하세요.")
            object.__setattr__(self, "features", groups)
            schema = unified.schema_for(self.region, custom, self.station_identity,
                self.target_policy or "A", self.include_estimated_zeros, self.horizon.max_minutes)
            object.__setattr__(self, "_profile", unified.profile_name(schema, self.unified_revision))

    @property
    def profile(self) -> str:
        if self.unified_revision is not None:
            return self._profile
        return feature_profile(
            self.features,
            region=self.region,
            include_estimated_zeros=self.include_estimated_zeros,
            station_identity=bool(self.station_identity),
            target_policy=self.target_policy or "A",
        )

    @property
    def output(self) -> Path:
        return regional_output(self.horizon.dataset_root(self.datasets), self.region)

    def folder(self, month: str) -> Path:
        if not MONTH_PATTERN.fullmatch(month):
            raise ValueError("월은 YYYY-MM 형식이어야 합니다.")
        return self.output / self.profile / month

    @property
    def selected_policy(self):
        if self.unified_revision is None:
            return None
        if self.region == DAEJEON:
            return self.target_policy or "A"
        return "T02" if self.include_estimated_zeros else "T01"

    @property
    def _requires_estimates(self) -> bool:
        return self.selected_policy in ("T02", "B", "C")

    def _target_mode(self, month: str, manifest: dict | None) -> str | None:
        """신규 월은 자동 선택하고 재개 시에는 기존 월의 정답 출처를 유지한다."""
        if self.region != DAEJEON or self.horizon.max_minutes != 120 or (self.unified_revision is None and self.target_policy not in (None, "A")):
            return None
        if manifest is None:
            path = self.folder(month) / "manifest.json"
            if not path.is_file():
                return None
            manifest = read_report(path, preserve_io=True)
        if "target_mode" in manifest:
            mode = manifest["target_mode"]
            if mode not in ("prebuilt", "augmented"):
                raise ValueError(f"{month} 대전 120분 정답 생성 방식이 올바르지 않습니다.")
            return mode

        # 이전 명세도 실제 사용한 정답 경로로 판별한다. 해시는 matching_sources에서 재검사한다.
        sources = {
            item.get("path") for item in manifest.get("source_versions", [])
            if isinstance(item, dict) and isinstance(item.get("path"), str)
        }
        prebuilt = target_path(self.drive, month, self.horizon)
        if prebuilt.relative_to(self.drive).as_posix() in sources:
            return "prebuilt"
        if any(source_path(self.drive, key, month).relative_to(self.drive).as_posix() in sources
               for key in ("targets", "id_targets")):
            return "augmented"
        raise ValueError(f"{month} 기존 학습셋의 정답 출처를 확인할 수 없습니다.")

    def _inputs(self, month: str, manifest: dict | None = None) -> MonthInputs:
        inputs = find_month_inputs(
            self.drive,
            month,
            horizon=self.horizon,
            custom_keys=self.features, strict=self.unified_revision is not None,
            region=self.region,
            check_status=self.include_estimated_zeros or self.unified_revision is not None,
            target_mode=self._target_mode(month, manifest),
        )
        inputs.select_features(self.features, unified=self.unified_revision is not None)
        if self.region == DAEJEON:
            if self.station_identity != ("station_identity" in inputs.files):
                raise ValueError(
                    "대전 내부 ID 적용 여부가 바뀌었습니다. 새 실행을 시작하세요."
                )
            if self.target_policy in ("B", "C") and not self.station_identity:
                raise ValueError(
                    "대전 B·C에는 내부 ID v1과 번호 변경 보정본이 필요합니다."
                )
        if self.include_estimated_zeros and "rental_status" not in inputs.files:
            raise ValueError(inputs.custom_errors["rental_status"])
        return inputs

    def prepare(self, month: str) -> list[str]:
        """지역별로 필요한 전처리만 수행한 뒤 생성에 쓸 입력을 확인한다."""
        created = []
        if self.region == SEOUL and (self.unified_revision is None or (self.prepare_missing and not self.folder(month).exists())):
            features = self.features
            if self.unified_revision is not None:
                from ai_backend.flows.monthly_selection import Period, inspect_month
                period = Period(self.drive, self.region, self.horizon, (month,), (), True,
                                self.include_estimated_zeros, None)
                features = tuple(inspect_month(period, month).automatic - {"rentals"})
            created = prepare_seoul_inputs(
                self.drive, month, features, prepare_missing=self.prepare_missing
            )
        inputs = self._inputs(month)
        if self.region == DAEJEON and self.target_policy in ("B", "C"):
            from ai_backend.training.daejeon_targets import policy_inputs

            paths = policy_inputs(self.drive, inputs, self.target_policy)
            missing = [path.stem for path in paths[1:] if not path.is_file()]
            if missing:
                raise ValueError(f"대전 B·C 10분 실적 누락 월: {', '.join(missing)}")
            if not inputs.extended_targets and "estimate_base" not in inputs.files:
                raise ValueError(f"{month} 대전 B·C에는 60분 기준 정답과 10분 실적이 필요합니다.")
        return created

    def _check_manifest(self, month: str, manifest: dict) -> None:
        if manifest.get("max_minutes", 60) != self.horizon.max_minutes or (
            self.horizon.max_minutes == 120 and manifest.get("target_columns") != list(self.horizon.target_columns)
        ):
            raise ValueError("월별 정답과 요청한 예측 시간이 다릅니다.")
        if manifest.get("region", SEOUL) != self.region:
            raise ValueError(f"{month} 기존 학습셋의 지역이 다릅니다.")
        unified.validate_manifest(manifest, self.profile)
        if manifest.get("month") != month or set(
            manifest.get("feature_groups", ())
        ) != set(self.features):
            raise ValueError(f"{month} 기존 학습셋의 월 또는 피처 조합이 다릅니다.")
        manifest = target_bundle.choose(manifest, self.selected_policy)
        active = set(self.features)
        if self.unified_revision is not None:
            active.difference_update(manifest["missing_optional_groups"])
        if self.region == DAEJEON:
            basis = daejeon_policy.BASES[self.target_policy or "A"]
            if not set(DAEJEON_PROFILE).isdisjoint(active):
                profile = manifest.get("rental_profile")
                if not isinstance(profile, dict) or profile.get("basis") != DAEJEON_PROFILE_BASIS:
                    raise ValueError(f"{month} 기존 대전 학습셋의 평소 이용량 B 기준이 다릅니다.")
            identity = manifest.get("station_identity")
            if self.station_identity:
                matches_identity = (
                    isinstance(identity, dict) and identity.get("version") == "station_rekey_v1"
                )
            else:
                matches_identity = identity is None
            if manifest_target_basis(manifest) != basis or not matches_identity:
                raise ValueError(
                    f"{month} 기존 학습셋의 대전 정답 정책 또는 내부 ID 버전이 다릅니다."
                )
        if (
            manifest.get("target_basis") == ESTIMATED_TARGET_BASIS
        ) != self.include_estimated_zeros:
            raise ValueError(
                f"{month} 기존 학습셋의 추정 0건 포함 여부가 요청과 다릅니다."
            )
        release = DAEJEON_PRESSURE_RELEASE if self.region == DAEJEON else PRESSURE_RELEASE
        if self.region == SEOUL and set(GRID_GROUPS).intersection(active):
            fallback = manifest.get("weather_fallback")
            if not isinstance(fallback, dict) or fallback.get("policy") != WEATHER_POLICY:
                raise ValueError(f"{month} 기존 학습셋의 인접 격자 기준이 다릅니다. 새 폴더에서 다시 생성하세요.")
        if (
            self.region == DAEJEON
            and {"weather", "precipitation"}.intersection(active)
            and (
                manifest.get("weather_version") != DAEJEON_WEATHER_VERSION
                or manifest.get("weather_lag_minutes") != WEATHER_LAG_MINUTES
            )
        ):
            raise ValueError(f"{month} 기존 대전 학습셋의 실황 보완본 또는 공개 시차가 다릅니다.")
        if "pressure" in active and manifest.get("pressure_release") != release:
            raise ValueError(
                f"{month} 기존 학습셋의 해면기압 기준이 다릅니다. 새 폴더에서 다시 생성하세요."
            )

    def matching_sources(self, month: str, manifest: dict) -> dict[str, str]:
        """기존 월과 호환되는 현재 입력의 해시를 반환해 복구 시에도 고정한다."""
        self._check_manifest(month, manifest)
        drive = self.drive
        inputs = self._inputs(month, manifest)
        selected = inputs.select_features(self.features, unified=self.unified_revision is not None)
        if self.unified_revision is not None and set(self.features) - set(selected) != set(manifest["missing_optional_groups"]):
            raise ValueError(f"{month} 선택 입력이 변경됐습니다. 새 판본을 생성하세요.")
        if self.region == SEOUL:
            nd = nd_metadata(selected, inputs.files)
            if nd and manifest.get("neighbor_nd") != nd:
                raise ValueError(f"{month} 기존 학습셋의 N-D 계산 기준이 다릅니다. 새 폴더에서 다시 생성하세요.")
            if "usual_pf" in selected and manifest.get("usual_pf") != pf_metadata(
                inputs.files["usual_pf"], inputs.start
            ):
                raise ValueError(f"{month} 기존 학습셋의 P-F 계산 기준이 다릅니다. 새 폴더에서 다시 생성하세요.")
        paths = inputs.dataset_source_paths(
            selected, include_estimated_zeros=self.include_estimated_zeros and self.unified_revision is None
        )
        extra = ()
        if self.region == DAEJEON and ((inputs.extended_targets and self.horizon.max_minutes == 120) or (self.unified_revision is None and self.target_policy in ("B", "C"))):
            from ai_backend.training.daejeon_targets import policy_inputs

            if manifest.get("target_horizon_minutes") != self.horizon.max_minutes:
                raise ValueError(f"{month} 기존 학습셋에는 120분 정답이 없습니다. 새 경로에 생성하세요.")
            extra = policy_inputs(drive, inputs, "A" if self.unified_revision else self.target_policy or "A")
            paths = (*paths, *extra)
        if self._requires_estimates:
            from ai_backend.features.bundle_generation import (
                estimate_inputs,
                source_records,
            )
            estimates, reason = estimate_inputs(drive, inputs)
            if not estimates or source_records(drive, estimates) != manifest["target_files"][target_bundle.ESTIMATED]["sources"]:
                raise ValueError(f"{month} 추정 정답 판본이 다릅니다. {reason}")
        versions = file_versions(paths)
        current = {
            local_data.source_name(path, drive): checksum(path) for path in paths
        }
        stored = manifest.get("source_versions", [])
        recorded = {}
        if isinstance(stored, list):
            for item in stored:
                if not isinstance(item, dict) or not isinstance(item.get("path"), str):
                    break
                name = item["path"]
                if name not in current and (
                    moved := nationwide_destination(PurePosixPath(name), self.region)
                ):
                    name = moved.as_posix()
                if name in recorded:
                    break
                recorded[name] = item.get("sha256")
            else:
                # 공휴일은 두 지역 모두 같은 입력이다. 대전 전용 경로는 변환하지 않는다.
                current = comparable_sources(current)
                recorded = comparable_sources(recorded)
                matches = current == recorded
                receipts = extra or inputs.files.get("prebuilt_release", ())
                if not matches and receipts:
                    receipt = local_data.source_name(receipts[0], drive)
                    # 명세 하나만 바뀌고 모든 월별 파일의 경로와 해시가 일치해야 한다.
                    if receipt in recorded and current == {**recorded, receipt: current[receipt]}:
                        matches = _receipt_extended(inputs, receipts, manifest.get("target_receipt_scope"))
                if matches and file_versions(paths) == versions:
                    return current
        raise ValueError(
            f"{month} 기존 학습셋의 입력 버전을 확인할 수 없습니다. "
            "해당 산출물을 확인하거나 새 학습셋 폴더에서 실행하세요."
        )

    def generate(
        self,
        month: str,
        *,
        reuse: bool = True,
        complete_optional_estimates: bool = True,
        repair_manifest: dict | None = None,
        progress: Callable[[BuildStage], None] | None = None,
        batch_progress: BatchCallback | None = None,
        expected_catalog: str | None = None,
    ) -> tuple[int, int] | None:
        """입력 버전이 같은 기존 월은 재사용하고, 새 월은 피처·정답 행 수를 반환한다.

        기존 월의 선택적 추정 정답은 기간 생성에서만 보완한다. 추정 정책은 항상 보완을 시도한다.
        """
        folder = self.folder(month)
        if reuse and folder.exists():
            if not (folder / "manifest.json").is_file():
                raise ValueError(f"{month} 학습셋 재사용 불가 · 누락 파일: manifest.json")
            manifest = read_report(folder / "manifest.json", preserve_io=True)
            if self.unified_revision:
                if target_bundle.is_bundle(manifest):
                    from ai_backend.features.bundle_generation import (
                        recover_local_quality,
                    )

                    recover_local_quality(folder, manifest)
                manifest, _ = _verification_snapshot(folder, manifest, self.selected_policy)
            if (
                self.unified_revision
                and (complete_optional_estimates or self._requires_estimates)
                and target_bundle.is_bundle(manifest)
                and not manifest["target_files"][target_bundle.ESTIMATED]["ready"]
            ):
                from ai_backend.features.bundle_generation import estimate_inputs
                paths, reason = estimate_inputs(self.drive, self._inputs(month, manifest))
                if paths:
                    self.generate(month, reuse=False, repair_manifest=manifest, expected_catalog=expected_catalog)
                    manifest = read_report(folder / "manifest.json", preserve_io=True)
                elif self._requires_estimates:
                    raise ValueError(f"{month} · {reason}")
            required = ("features.parquet", "manifest.json", *target_bundle.names(manifest))
            missing = [name for name in (*required, QUALITY_FILE) if not (folder / name).is_file()]
            if missing:
                raise ValueError(f"{month} 학습셋 재사용 불가 · 누락 파일: {', '.join(missing)}")
            if expected_catalog is not None and (
                manifest.get("regional_catalog_sha256") != expected_catalog
                or read_catalog(self.drive, self.region).digest != expected_catalog
            ):
                raise ValueError("기존 학습셋과 요청의 지역 카탈로그 버전이 다릅니다.")
            self.matching_sources(month, manifest)
            return None
        return build_monthly_dataset(
            self.drive,
            self.datasets,
            month,
            self.features,
            horizon=self.horizon,
            region=self.region,
            include_estimated_zeros=self.include_estimated_zeros,
            target_policy=self.target_policy,
            progress=progress,
            batch_progress=batch_progress,
            expected_catalog=expected_catalog, unified_revision=self.unified_revision,
            expected_station_identity=self.station_identity,
            target_mode=(
                self._target_mode(month, repair_manifest)
                if repair_manifest is not None
                else None
            ),
        )

    def verify(self, month: str) -> str:
        folder = self.folder(month)
        manifest = read_report(folder / "manifest.json", preserve_io=True)
        self._check_manifest(month, manifest)
        return verified_dataset_id(folder, manifest, self.selected_policy)

    def publish(self, month: str, dataset_id: str) -> Path:
        return publish_monthly_dataset(
            self.folder(month),
            self.datasets,
            self.drive,
            expected_id=dataset_id,
            region=self.region,
            selected_policy=self.selected_policy,
            expected_policy=self.target_policy or "A" if self.region == DAEJEON else None,
        )
