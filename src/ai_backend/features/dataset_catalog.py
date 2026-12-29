"""List project datasets and read one preview record from a selected file."""

import calendar
import csv
import gzip
import io
import json
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from functools import lru_cache
from hashlib import sha256
from pathlib import Path, PurePosixPath
from threading import Lock
from time import monotonic
from zipfile import ZipFile

import pyarrow.compute as pc
import pyarrow.parquet as pq
from openpyxl import load_workbook

from ai_backend.core.paths import RegionPaths
from ai_backend.features.catalog_index import FileIndex
from ai_backend.features.custom_features import (
    CUSTOM_KEY,
    CustomFeature,
    load_custom_features,
)
from ai_backend.features.drive_catalog import (
    Catalog,
    CatalogDefinitions,
    read_catalog,
)
from ai_backend.features.monthly_quality import read_report, read_report_strict
from ai_backend.features.profile_versions import (
    LEGACY_ESTIMATED_SUFFIX,
    POLICY_LABELS,
    policy_suffix,
)
from ai_backend.features.regions import (
    DAEJEON,
    SEOUL,
    artifact_region,
    regional_output,
    shared_artifact_dir,
)
from ai_backend.features.registry import (
    DAEJEON_LABELS,
    DAEJEON_PROFILE,
    FEATURE_LABELS,
    Source,
)
from ai_backend.preprocessing.inventory_hourly import (
    SOURCE_COLUMNS as INVENTORY_COLUMNS,
)
from ai_backend.preprocessing.station_event_map import iso_day, parse_events
from ai_backend.storage.filesystem import CheckedFile
from ai_backend.storage.inputs import input_key
from ai_backend.training.prediction_horizons import (
    DEFAULT_HORIZON,
    PredictionHorizon,
)

MONTH_PATTERN = re.compile(r"20\d\d-(0[1-9]|1[0-2])")


@dataclass(frozen=True)
class CatalogEntry:
    name: str
    kind: str
    description: str
    period: str
    files: tuple[Path, ...]
    selection_key: str
    registered: bool = True
    source_url: str = ""
    metadata_only: bool = False


def file_period(path: Path) -> tuple[date, date] | None:
    name = path.name
    if release := re.fullmatch(
        r"kma_seoul_vilage_fcst_(\d{10})_(\d{10})\.(?:zip|csv)", name
    ):
        return (
            datetime.strptime(release[1], "%Y%m%d%H").date(),
            datetime.strptime(release[2], "%Y%m%d%H").date(),
        )
    quarter = re.search(r"(20\d\d)년도[_\s]+([1-4])분기", name)
    if quarter:
        year, month = int(quarter[1]), int(quarter[2]) * 3
        return date(year, month - 2, 1), date(
            year, month, calendar.monthrange(year, month)[1]
        )
    month_match = re.search(r"(?<!\d)(20\d\d)[-_](0[1-9]|1[0-2])(?=\D|$)", name)
    if month_match:
        year, month = map(int, month_match.groups())
        return date(year, month, 1), date(
            year, month, calendar.monthrange(year, month)[1]
        )
    snapshot = re.search(r"(?<!\d)\(?(\d{2})\.(\d{1,2})월", name)
    if snapshot:
        year, month = 2000 + int(snapshot[1]), int(snapshot[2])
        last = date(year, month, calendar.monthrange(year, month)[1])
        return last, last
    if weekly := re.search(r"(20\d\d)\.(\d{2})\.(\d{2})-(\d{2})\.(\d{2})", name):
        year, start_month, start_day, end_month, end_day = map(int, weekly.groups())
        return (
            date(year, start_month, start_day),
            date(year + (end_month < start_month), end_month, end_day),
        )
    if compact := re.search(r"(?<!\d)(20\d\d)(0[1-9]|1[0-2])(?:\d{2})?(?=\D|$)", name):
        year, month = map(int, compact.groups())
        return date(year, month, 1), date(
            year, month, calendar.monthrange(year, month)[1]
        )
    if re.fullmatch(r"20\d\d", path.parent.name):
        year = int(path.parent.name)
        if local_month := re.search(rf"_{year % 100:02d}(0[1-9]|1[0-2])\.csv$", name):
            month = int(local_month[1])
            return date(year, month, 1), date(
                year, month, calendar.monthrange(year, month)[1]
            )
    year_match = re.search(r"(?<!\d)(20\d\d)(?!\d)", name)
    if year_match or re.fullmatch(r"20\d\d", path.parent.name):
        year = int(year_match[1] if year_match else path.parent.name)
        return date(year, 1, 1), date(year, 12, 31)
    return None


def _inventory_period(files: tuple[Path, ...], coverage: str, snapshots) -> str:
    spans = set()
    if coverage == "observed-hours":
        # 동일한 표가 두 형식으로 있으면 시각 열만 읽는 Parquet을 우선한다.
        files = tuple(path for path in files if path.suffix == ".parquet") or files
    for path in files:
        if coverage == "observed-hours":
            spans.update(_file_spans(snapshots[path], coverage))
        elif path.suffix == ".csv":
            match = re.fullmatch(
                r"seoul_bike_inventory_hourly_(\d{10})_(\d{10})", path.stem
            )
            if not match:
                raise ValueError(f"재고 CSV 기간 확인 불가: {path.name}")
            spans.add(
                tuple(datetime.strptime(value, "%Y%m%d%H") for value in match.groups())
            )
        else:
            stamp = path.parent.parent.name + path.parent.name
            hour = datetime.strptime(stamp, "%Y-%m-%d%H%M")
            spans.add((hour, hour))
    ranges = []
    for start, end in sorted(spans):
        if ranges and start <= ranges[-1][1] + timedelta(hours=1):
            ranges[-1] = (ranges[-1][0], max(ranges[-1][1], end))
        else:
            ranges.append((start, end))
    return " / ".join(f"{a:%Y-%m-%d %H:%M} ~ {b:%Y-%m-%d %H:%M}" for a, b in ranges)


def _date_span(value):
    text = str(value).strip()
    if MONTH_PATTERN.fullmatch(text):
        return file_period(Path(text))
    try:
        day = date.fromisoformat(text[:10])
    except ValueError:
        return None
    return day, day


def _period_window() -> int:
    return int(monotonic() // 300)


def _file_spans(snapshot: CheckedFile, coverage: str):
    return _cached_spans(snapshot, coverage, _period_window())


@lru_cache(maxsize=2048)
def _cached_spans(snapshot: CheckedFile, coverage: str, window: int):
    """완전히 읽고 판본을 재확인한 기간만 최대 5분간 재사용한다."""
    with snapshot.open() as stream:
        return _read_spans(stream, snapshot.path.suffix, coverage)


def _read_spans(stream, suffix, coverage):
    if coverage == "observed-hours":
        if suffix == ".parquet":
            column = pq.read_table(stream, columns=["observed_at_kst"]).column(0)
            hours = pc.unique(column).to_pylist()
        else:
            with io.TextIOWrapper(stream, encoding="utf-8-sig", newline="") as text:
                values = {row["observed_at_kst"] for row in csv.DictReader(text)}
            hours = [datetime.fromisoformat(value) for value in values]
        # 중간에 수집이 끊긴 시각을 구분한다.
        return tuple((hour, hour) for hour in hours)

    values = set()
    if coverage == "metro-event-start":
        for _, node in ET.iterparse(stream):
            if node.tag == "item":
                values.add(node.findtext("SDate"))
                node.clear()
    elif coverage == "event-start":
        values.update(iso_day(row["시작일"]) for row in parse_events(stream.read()))
    elif coverage == "publication":
        with io.TextIOWrapper(stream, encoding="utf-8-sig", newline="") as text:
            values.update(date.fromisoformat(row["portal_modified_date"]) for row in csv.DictReader(text))
    else:
        kind, column = coverage.split(":", 1)
        if kind in {"csv-dates", "csv-dates-cp949"}:
            encoding = "cp949" if kind == "csv-dates-cp949" else "utf-8-sig"
            with io.TextIOWrapper(stream, encoding=encoding, newline="") as text:
                fields = column.split(",")
                values.update(row[key] for row in csv.DictReader(text) for key in fields)
        else:
            with pq.ParquetFile(stream) as pf:
                index = pf.schema.names.index(column)
                for i in range(pf.num_row_groups):
                    stats = pf.metadata.row_group(i).column(index).statistics
                    if stats is None or not stats.has_min_max:
                        return None
                    values.update((stats.min, stats.max))
    spans = [span for value in values if (span := _date_span(value))]
    if not spans:
        return ()
    return ((min(start for start, _ in spans), max(end for _, end in spans)),)


def _column_periods(snapshots, coverage):
    periods = []
    for snapshot in snapshots:
        spans = _file_spans(snapshot, coverage)
        if spans is None:  # 일부 Parquet의 통계가 없으면 전체 기간을 단정하지 않는다.
            return []
        periods.extend(spans)
    return periods


def _catalog_glob(pattern: str) -> str:
    """자료와 수집 기록에서 연·월 자리표시자를 같은 방식으로 탐색한다."""
    return pattern.replace("{year}", "*").replace("{month}", "*")


def _source_entry(
    root: Path, source_id: str, source: Source, region=SEOUL, *, layout=None, index=None
) -> CatalogEntry:
    if index is None:
        index = FileIndex.scan(root, region)
    matches = set()
    for pattern in (source.pattern, *source.additional_patterns):
        key = input_key(root, _catalog_glob(pattern), layout=layout)
        matches.update(index.registered_files(root, region, key))
    column_dates = source.coverage.startswith(
        ("csv-dates:", "csv-dates-cp949:", "parquet-dates:")
    ) or source.coverage in {"metro-event-start", "event-start", "publication"}
    # 파일명으로 기간을 알 수 있는 자료는 추가 메타데이터 조회를 피한다.
    snapshots = {} if column_dates or source.coverage == "observed-hours" else None
    files = tuple(sorted(index.checked_files(root, matches, snapshots)))
    period_label = "기간 확인 불가" if files else "파일 없음"
    try:
        if column_dates:
            selected = files[:1] if source.coverage == "publication" else files
            periods = _column_periods([snapshots[p] for p in selected], source.coverage)
        elif source.coverage == "static":
            if files:
                period_label = "공간 기준표"
            periods = []
        elif source.coverage == "trip-members":
            # 공개일이 적힌 대용량 ZIP 대신 검증된 10분 실적의 입력 기록을 읽는다.
            manifest = (
                root / "regions/daejeon/processed/bike/rental_10min/manifest.json"
            )
            report = read_report_strict(
                CheckedFile.capture(manifest, index.boundary / manifest.relative_to(root))
            ) if files else {}
            members = report.get("sources", {})
            if not isinstance(members, dict) or any(
                not isinstance(item, dict) or not isinstance(item.get("archive"), str)
                for item in members.values()
            ):
                raise ValueError("대전 대여이력 원본 명세를 확인하세요.")
            archives = {path.name for path in files}
            periods = [
                _date_span(month)
                for month, member in members.items()
                if member["archive"] in archives and MONTH_PATTERN.fullmatch(month)
            ]
        elif source.coverage == "snapshot-folder":
            periods = [
                span
                for path in files
                for part in path.parts[-3:-1]
                if re.fullmatch(r"\d{4}-\d{2}-\d{2}", part)
                and (span := _date_span(part))
            ]
        elif source.coverage == "forecast-issued":
            periods = [span for path in files if (span := _date_span(path.stem[:8]))]
        elif source.coverage == "year-month-folders":
            periods = [
                span
                for path in files
                if (span := _date_span(f"{path.parent.parent.name}-{path.parent.name}"))
            ]
        elif source.coverage in {"recent-inventory-files", "observed-hours"} and files:
            period_label = _inventory_period(files, source.coverage, snapshots) or period_label
            periods = []
        elif source.coverage in {"annual", "weather-folders"}:
            years = {
                int(path.parent.name)
                for path in files
                if re.fullmatch(r"20\d\d", path.parent.name)
            }
            if years and source.coverage == "weather-folders":
                period_label = f"{min(years)}년 ~ {max(years)}년 (폴더 기준)"
                periods = []
            else:
                periods = [(date(year, 1, 1), date(year, 12, 31)) for year in years]
        elif source.coverage == "partition-month":
            periods = [
                period
                for path in files
                if (period := file_period(Path(f"{path.parent.name}.parquet")))
                is not None
            ]
        elif source.coverage == "snapshot-day":
            periods = []
            for path in files:
                if stamp := re.search(r"_(\d{2})(\d{2})(\d{2})\.xlsx$", path.name):
                    day = date(2000 + int(stamp[1]), int(stamp[2]), int(stamp[3]))
                    periods.append((day, day))
        else:
            periods = [
                period for path in files if (period := file_period(path)) is not None
            ]
    except (OSError, ValueError, TypeError, KeyError, csv.Error, ET.ParseError):
        index.incomplete = True
        periods = []
    if periods:
        period_label = (
            f"{min(start for start, _ in periods)} ~ {max(end for _, end in periods)}"
        )
    return CatalogEntry(
        source.name,
        source.kind,
        source.describe(),
        period_label,
        files,
        selection_key=f"source:{source_id}",
        source_url=source.source_url,
    )


def discovered_entries(
    root: Path, known: set[Path], region: str = SEOUL, *, index=None
) -> list[CatalogEntry]:
    groups = defaultdict(list)
    if index is None:
        index = FileIndex.scan(root, region)
    for path, kind in index.unregistered(root, known):
        group = path.parent
        if re.fullmatch(r"0[1-9]|1[0-2]", group.name) and re.fullmatch(
            r"20\d{2}", group.parent.name
        ):
            group = group.parent.parent
        elif re.fullmatch(r"20\d{2}", group.name) or MONTH_PATTERN.fullmatch(group.name):
            group = group.parent
        groups[(group.relative_to(root).as_posix(), kind)].append(path)
    return [
        CatalogEntry(
            folder,
            kind,
            "표 형태의 원본·정제 파일에서 사용자 피처를 만들 수 있습니다.",
            "수록 기간 미확인",
            tuple(sorted(paths)),
            selection_key=f"folder:{kind}:{folder}",
            registered=False,
        )
        for (folder, kind), paths in sorted(groups.items())
    ]


def shared_training_dir(drive_root: Path, region: str = SEOUL) -> Path:
    return shared_artifact_dir(drive_root, "training_sets", region)


def output_months(
    output_dir: Path, *, shared: bool = False, region: str = SEOUL,
    missing_groups: dict[Path, frozenset[str]] | None = None,
) -> dict[str, tuple[Path, Path]]:
    from ai_backend.features import target_bundle
    months = {}
    for folder in sorted(output_dir.glob("20??-??")):
        features = folder / "features.parquet"
        targets = folder / (target_bundle.RECORDED if output_dir.name.startswith(target_bundle.PREFIX) else "targets.parquet")
        if (
            MONTH_PATTERN.fullmatch(folder.name)
            and features.is_file()
            and targets.is_file()
        ):
            manifest_path = folder / "manifest.json"
            manifest = read_report(manifest_path)
            try:
                if artifact_region(manifest) != region:
                    continue
            except ValueError:
                continue
            if shared and (
                manifest.get("month") != folder.name
                or (manifest.get("quality_file") and not (folder / "quality.json").is_file())
            ):
                continue
            # 목록 조회 때 읽은 명세를 활용해 월 선택마다 Drive를 재조회하지 않는다.
            if missing_groups is not None:
                missing = manifest.get("missing_optional_groups")
                if isinstance(missing, list) and missing:
                    missing_groups[features] = frozenset(k for k in missing if isinstance(k, str))
            months[folder.name] = (features, targets)
    return months


ESTIMATED_SUFFIX = "-estimated_zero_v2"


# Windows에서 Drive 경로와 임시 저장 폴더까지 포함할 수 있도록 긴 조합만 축약한다.
# 저장된 dj1 조합을 다시 읽을 때도 사용하므로 기존 코드의 의미는 유지한다.
_DJ_CODES = {
    "month": "mo", "season": "se", "weekend": "we", "srtm_elevation": "el",
    "commute": "cm", "sd": "sd", "od": "od", "dc": "dc", "holidays": "ho",
    "weather": "wx", "precipitation": "pt", "pressure": "pr", "profile_avg": "pa",
    "profile_windows": "pw", "recent_usage": "ru", "profile_quality": "pq",
}


def feature_profile(features: tuple[str, ...], *, include_estimated_zeros: bool = False,
                    station_identity: bool = False, target_policy: str = "A",
                    region: str | None = None) -> str:
    # 기존 타슈 호출은 지역 인자 없이 내부 ID·정답 정책만 지정하기도 한다.
    if region is None:
        region = DAEJEON if station_identity or target_policy in ("B", "C") else SEOUL
    if region == SEOUL:
        suffix = policy_suffix(features) + (ESTIMATED_SUFFIX if include_estimated_zeros else "")
        return _profile_with_suffix(features, suffix)
    base = [key for key in FEATURE_LABELS | DAEJEON_LABELS if key in features]
    custom = sorted({key for key in features if CUSTOM_KEY.fullmatch(key)})
    profile = "features-" + ("-".join((*base, *custom)) or "base")
    # 평균 산정 정책은 정답 정책과 별개다. 같은 열의 옛 기록 기반 학습셋도 보존한다.
    use_b = region == DAEJEON and not set(DAEJEON_PROFILE).isdisjoint(base)
    if region == DAEJEON and (use_b or len(profile) > 75):
        codes = [_DJ_CODES[key] for key in base]
        profile = ("features-dj3-" if use_b else "features-dj1-") + "-".join((*codes, *custom))
    if station_identity:
        profile += "-id_v1"
    if target_policy in ("B", "C"):
        profile += f"-daejeon_{target_policy.lower()}_v1"
    return profile + ESTIMATED_SUFFIX if include_estimated_zeros else profile


def unversioned_feature_profile(
    features: tuple[str, ...], *, include_estimated_zeros: bool = False
) -> str:
    """기상 정책 버전 도입 전에 완료된 모델의 게시 재시도 전용."""
    return _profile_with_suffix(features, ESTIMATED_SUFFIX if include_estimated_zeros else "")


def _profile_with_suffix(features: tuple[str, ...], suffix: str) -> str:
    base = [key for key in FEATURE_LABELS if key in features]
    custom = sorted({key for key in features if CUSTOM_KEY.fullmatch(key)})
    profile = "features-" + ("-".join((*base, *custom)) or "base")
    # 단일 경로 구성요소와 원격 요청의 255자 제한을 함께 지킨다.
    if len((profile + suffix).encode()) > 255:
        profile = "features-set_" + sha256(profile.encode()).hexdigest()[:32]
    return profile + suffix


def profile_groups(profile: str, months: dict | None = None) -> tuple[str, ...]:
    """축약 경로는 해시가 일치하는 월별 명세에서만 피처 이름을 복원한다."""
    key = profile.removesuffix(ESTIMATED_SUFFIX).removesuffix(LEGACY_ESTIMATED_SUFFIX)
    if key.startswith("features-unified"):
        from ai_backend.features.unified import validate_manifest
        for features, _ in (months or {}).values():
            info = read_report(features.with_name("manifest.json"))
            try:
                validate_manifest(info, profile)
            except ValueError:
                continue
            return tuple(info["feature_groups"])
        return ()
    if key.startswith("features-set_"):
        for features, _ in (months or {}).values():
            groups = read_report(features.with_name("manifest.json")).get("feature_groups")
            if not isinstance(groups, list) or not all(isinstance(g, str) for g in groups):
                continue
            if feature_profile(
                tuple(groups), include_estimated_zeros=profile.endswith(ESTIMATED_SUFFIX)
            ) == profile:
                return tuple(groups)
        return ()
    for suffix in ("-daejeon_b_v1", "-daejeon_c_v1", "-id_v1"):
        key = key.removesuffix(suffix)
    parts = key.removeprefix("features-").split("-")
    if parts[0] in ("dj1", "dj2", "dj3"):
        names = {code: name for name, code in _DJ_CODES.items()}
        return tuple(names.get(part, part) for part in parts[1:])
    if key in ("legacy", "features-base"):
        return ()
    return tuple(k for k in parts if k not in POLICY_LABELS)


def profile_keys(profile: str) -> list[str]:
    """기존 대전 조합 조회 API도 공통 접미사 및 축약 규칙을 따른다."""
    return list(profile_groups(profile)) or ["base"]


def profile_label(
    profile: str, labels: dict[str, str] | None = None, *, region: str = SEOUL, months: dict | None = None
) -> str:
    if profile.startswith("features-unified"):
        parts = profile.split("-")
        if len(parts) != 4 or not parts[2] or not parts[3]:
            return f"공통 학습셋 · 판본 확인 필요 · {profile}"
        first = next(iter((months or {}).values()), None)
        schema = read_report(first[0].with_name("manifest.json")).get("unified_schema") if first else None
        schema = schema if isinstance(schema, dict) else {}
        policy = schema.get("policy", "")
        if not isinstance(policy, str):
            policy = "정책 확인 필요"
        policy = {"standard":"기록·확인 기준", "estimated":"추정 0건 포함"}.get(policy, f"정답 {policy}" if policy else "")
        if schema.get("version") == 2:
            policy = "학습 시 정답 선택"
        identity = " · 내부 ID" if schema.get("identity") else ""
        return f"공통 학습셋 · {parts[2][:8]} · {parts[3]} · {policy}{identity}".rstrip(" ·")
    basis = ""
    if region == DAEJEON:
        labels = DAEJEON_LABELS | (labels or {})
        if not set(DAEJEON_PROFILE).isdisjoint(profile_groups(profile, months)):
            if profile.startswith("features-dj3-"):
                basis = " · 평소 이용량 B v2"
            else:
                # 이전 결과에 현재의 60~120분 열이 포함된 것처럼 표시하지 않는다.
                labels["profile_windows"] = "타슈 평소 30분 구간별 대여·반납·순유입량 (0~90분)"
                basis = " · 평소 이용량 B v1" if profile.startswith("features-dj2-") else " · 평소 이용량 A (기록만)"
    for policy in ("B", "C"):
        suffix = f"-daejeon_{policy.lower()}_v1"
        if profile.endswith(suffix):
            return profile_label(profile.removesuffix(suffix), labels) + basis + f" · 정답 {policy}"
    if region == DAEJEON:
        return profile_label(profile, labels) + basis + " · 정답 A"
    if profile.endswith("-id_v1"):
        return profile_label(profile.removesuffix("-id_v1"), labels) + " · 대전 내부 ID v1"
    if profile == "legacy":
        return "기존 기본 학습셋"
    if profile.endswith(LEGACY_ESTIMATED_SUFFIX):
        return profile_label(profile.removesuffix(LEGACY_ESTIMATED_SUFFIX), labels) + (
            " · 추정 0건 포함 (v1, 재생성 필요)"
        )
    keys = profile_groups(profile, months)
    # 과거 로컬 고도 학습셋은 기본 피처 조합과 구분해 표시한다.
    names = DAEJEON_LABELS | FEATURE_LABELS | {"elevation": "대여소 고도 (기존 로컬 전용)"} | (labels or {})
    label = (
        " + ".join(
            names.get(key, f"사용자 피처 {key[-8:]}")
            for key in keys
            if key in names or CUSTOM_KEY.fullmatch(key)
        )
        or (f"피처 조합 {profile[13:25]}" if profile.startswith("features-set_") else "기본 피처")
    )
    for part in profile.split("-"):
        if part in POLICY_LABELS:
            label += f" · {POLICY_LABELS[part]}"
    return label + " · 추정 0건 포함" if profile.endswith(ESTIMATED_SUFFIX) else label


def output_profiles(
    output_dir: Path, *, shared: bool = False, region: str = SEOUL,
    missing_groups: dict[Path, frozenset[str]] | None = None,
) -> dict[str, dict[str, tuple[Path, Path]]]:
    """이미 지역별로 선택한 학습셋 폴더에서 같은 지역의 월만 읽는다."""
    profiles = {}
    if months := output_months(
        output_dir, shared=shared, region=region, missing_groups=missing_groups
    ):
        profiles["legacy"] = months
    for folder in sorted(output_dir.glob("features-*")):
        if months := output_months(
            folder, shared=shared, region=region, missing_groups=missing_groups
        ):
            profiles[folder.name] = months
    return profiles


def _daejeon_long_targets(root, catalog, horizon, known, index, layout):
    """월마다 실제 사용하는 증강 기준과 사전 생성 정답을 구분한다."""
    from ai_backend.features.daejeon_monthly import (
        augmentation_available,
        mapping,
        rekey_manifest,
        source_path,
    )

    source = catalog.sources["targets"]
    version = PurePosixPath(source.pattern).parent.parent
    long = replace(
        source, additional_patterns=(), pattern=str(version.with_name(f"{version.name}_{horizon.storage_key}")
                            / PurePosixPath(source.pattern).relative_to(version)),
        name=f"{source.name} · 120분 사전 생성",
        description="기록 기반 A의 0~30분, 30~60분, 60~120분 정답입니다.",
    )
    def entry_for(key, spec):
        return _source_entry(root, key, spec, DAEJEON, index=index, layout=layout)

    base = entry_for("targets", source)
    corrected = entry_for("id_targets", catalog.sources["id_targets"])
    prebuilt = entry_for("targets", long)
    for entry in (base, corrected, prebuilt):
        known.update(entry.files)
    # 카탈로그에 추가한 다른 위치의 표는 표시하되 고정된 보정본과 결합하지 않는다.
    other_entries = []

    def release_files(entry, key):
        selected = tuple(
            p for p in entry.files
            if MONTH_PATTERN.fullmatch(p.parent.name) and p == source_path(root, key, p.parent.name)
        )
        canonical = set(selected)
        outside = tuple(p for p in entry.files if p not in canonical)
        if outside:
            spans = [span for p in outside if (span := _date_span(p.parent.name))]
            period = (
                f"{min(spans)[0]} ~ {max(spans)[1]}" if spans else "기간 확인 불가"
            )
            other_entries.append(replace(
                entry, files=outside, period=period,
                selection_key=f"{entry.selection_key}_other",
            ))
        return selected

    originals = release_files(base, "targets")
    replacements = release_files(corrected, "id_targets")
    identity = source_path(root, "station_identity", "")
    if not identity.is_file():
        return [prebuilt, *other_entries]
    release = identity.parent.parent / "station_rekey_v1"
    try:
        _, report = rekey_manifest(root, release / "manifest.json", boundary=index.boundary)
        outputs = mapping(report, "outputs")
    except (OSError, ValueError, KeyError):
        # 보정본을 판별하지 못한 임시 목록을 다른 화면의 월 선택에 쓰지 않는다.
        index.incomplete = True
        outputs = {}
    candidates = {p.parent.name: p for p in originals
                  if p.relative_to(release.parent).as_posix() not in outputs}
    candidates.update({p.parent.name: p for p in replacements
                       if p.relative_to(release).as_posix() in outputs})
    active = {}
    for month, path in candidates.items():
        if not MONTH_PATTERN.fullmatch(month):
            continue
        try:
            if augmentation_available(root, month, path, boundary=index.boundary):
                active[month] = path
        except (OSError, ValueError, TypeError, KeyError):
            # 나머지 월과 사전 생성본은 보여 주고 다음 조회에서 명세를 다시 읽는다.
            index.incomplete = True
            continue
    if not active:
        return [prebuilt, *other_entries]

    def subset(entry, files):
        paths = tuple(sorted(files, key=lambda p: p.parent.name))
        start = _date_span(paths[0].parent.name)[0]
        end = _date_span(paths[-1].parent.name)[1]
        return replace(entry, files=paths, period=f"{start} ~ {end}")

    entries = [subset(replace(base, name=f"{source.name} · 120분 증강용 60분 기준"), active.values())]
    remaining = [p for p in prebuilt.files
                 if MONTH_PATTERN.fullmatch(p.parent.name) and p.parent.name not in active]
    if remaining:
        entries.append(subset(replace(prebuilt, selection_key="source:targets_120m"), remaining))
    return [*entries, *other_entries]


def _source_entries(drive_root: Path, catalog: Catalog, horizon: PredictionHorizon):
    region = catalog.region
    entries = []
    index = FileIndex.scan(drive_root, region)
    layout = RegionPaths(drive_root)
    known = set()
    for source_id, source in catalog.sources.items():
        if region == DAEJEON and horizon.max_minutes == 120 and source_id in ("targets", "id_targets"):
            if source_id == "targets":
                entries.extend(_daejeon_long_targets(drive_root, catalog, horizon, known, index, layout))
            continue
        if (
            region == DAEJEON
            and source_id == "targets"
            and horizon != DEFAULT_HORIZON
            and not (drive_root / catalog.sources["station_identity"].pattern).is_file()
        ):
            version = PurePosixPath(source.pattern).parent.parent
            source = replace(
                source,
                pattern=str(
                    version.with_name(f"{version.name}_{horizon.storage_key}")
                    / PurePosixPath(source.pattern).relative_to(version)
                ),
            )
        entries.append(
            _source_entry(drive_root, source_id, source, region, layout=layout, index=index)
        )
    if catalog.dem:
        entries.append(
            CatalogEntry(
                catalog.dem["name"],
                "로컬 전용",
                catalog.dem["description"],
                "",
                (),
                selection_key="metadata:dem",
                metadata_only=True,
            )
        )
    known.update(p for entry in entries for p in entry.files)
    for pattern in catalog.metadata_patterns:
        key = input_key(drive_root, _catalog_glob(pattern), layout=layout)
        known.update(index.match(key))
    entries.extend(discovered_entries(drive_root, known, region, index=index))
    return entries, index


@dataclass
class _SourceSlot:
    lock: Lock = field(default_factory=Lock)
    version: tuple | None = None
    scanned: float = 0
    entries: tuple[CatalogEntry, ...] = ()


@lru_cache(maxsize=8)
def _source_slot(root: Path, region: str) -> _SourceSlot:
    # Drive와 지역별로 잠금을 나눠 동시 접속 시 같은 폴더를 거듭 읽지 않는다.
    return _SourceSlot()


@dataclass
class CatalogLookup:
    """화면 전용. 월별 생성과 게시에 필요한 입력 판정에는 사용하지 않는다."""

    refresh: bool = False
    reused: bool = False
    unreadable_dirs: set[Path] = field(default_factory=set, init=False)

    def sources(self, root: Path, catalog: Catalog, horizon: PredictionHorizon):
        slot = _source_slot(root, catalog.region)
        with slot.lock:
            # 기간 캐시의 구간이 끝나면 목록에 포함된 이전 표시값도 함께 만료한다.
            version = (catalog.digest, horizon.max_minutes, _period_window())
            self.unreadable_dirs = set()
            self.reused = (
                not self.refresh
                and slot.version == version
                and monotonic() - slot.scanned < 60
            )
            if not self.reused:
                slot.version = None  # 재조회가 실패하면 이전 결과를 성공으로 표시하지 않는다.
                entries, index = _source_entries(root, catalog, horizon)
                self.unreadable_dirs = index.unreadable_dirs
                if self.unreadable_dirs or index.incomplete:
                    return entries
                slot.entries = tuple(entries)
                slot.scanned = monotonic()
                slot.version = version
            # 호출자가 뒤에 붙일 학습셋은 매번 실제 게시 상태를 확인한다.
            return list(slot.entries)


def list_datasets(
    drive_root: Path | None,
    output_dir: Path,
    *,
    region: str = SEOUL,
    catalog: Catalog | None = None,
    recipes: dict[str, CustomFeature] | None = None,
    lookup: CatalogLookup | None = None,
    horizon: PredictionHorizon = DEFAULT_HORIZON,
) -> list[CatalogEntry]:
    output_dir = horizon.dataset_root(output_dir)
    catalog = catalog or read_catalog(drive_root, region)
    if catalog.region != region:
        raise ValueError("선택한 지역과 카탈로그 지역이 다릅니다.")
    if recipes is None:
        recipes = load_custom_features(drive_root, region=region)
    if any(recipe.region != region for recipe in recipes.values()):
        raise ValueError("선택한 지역과 사용자 피처 지역이 다릅니다.")
    entries = []
    if drive_root is not None:
        if not drive_root.is_dir():
            raise FileNotFoundError(f"Drive 폴더를 찾을 수 없습니다. {drive_root}")
        if lookup is None:
            entries, _ = _source_entries(drive_root, catalog, horizon)
        else:
            entries = lookup.sources(drive_root, catalog, horizon)
    labels = CatalogDefinitions(catalog, recipes).labels()
    if region == DAEJEON:
        labels = DAEJEON_LABELS | labels
    if region not in (SEOUL, DAEJEON):
        return entries
    local = regional_output(output_dir, region)
    entries.extend(training_entries(local, labels=labels, region=region))
    if drive_root is not None:
        shared = horizon.dataset_root(shared_training_dir(drive_root, region))
        if shared.resolve() != local.resolve():
            entries.extend(
                training_entries(shared, shared=True, labels=labels, region=region)
            )
    return entries


def training_entries(
    output_dir: Path, *, shared: bool = False, labels: dict[str, str] | None = None,
    region: str = SEOUL,
) -> list[CatalogEntry]:
    from ai_backend.features.target_bundle import ESTIMATED

    entries = []
    for profile, months in output_profiles(output_dir, shared=shared, region=region).items():
        title = profile_label(profile, labels, region=region, months=months)
        for month, (features, targets) in months.items():
            first, last = file_period(Path(f"{month}.parquet"))
            periods = "두 30분 구간"
            target_files = (targets,)
            if region == DAEJEON or profile.startswith("features-unified2-"):
                info = read_report(targets.with_name("manifest.json"))
                files = info.get("target_files")
                estimated = files.get(ESTIMATED) if isinstance(files, dict) else None
                if isinstance(estimated, dict) and estimated.get("ready") is True:
                    target_files += (targets.with_name(ESTIMATED),)
                if info.get("max_minutes") == 30:
                    periods = "0~30분 한 구간"
                elif info.get("max_minutes", info.get("target_horizon_minutes")) == 120:
                    periods = "0~30분·30~60분·60~120분 세 구간"
            suffix = f" · {title}" if profile != "legacy" else ""
            if shared:
                suffix += " · 공유 Drive"
            entries.extend(
                (
                    CatalogEntry(
                        f"{month} 학습 피처{suffix}",
                        "학습",
                        f"대여소 × 10분 예측 시각 단위입니다. 피처 조합 · {title}",
                        f"{first} ~ {last}",
                        (features,),
                        selection_key=f"training:{features}",
                    ),
                    CatalogEntry(
                        f"{month} 학습 정답{suffix}",
                        "학습",
                        f"{periods}의 기록·추정 정답을 같은 피처에 연결합니다." if len(target_files) == 2 else
                        f"{periods}의 대여·반납량에 추정 0건을 포함합니다."
                        if profile.endswith((ESTIMATED_SUFFIX, LEGACY_ESTIMATED_SUFFIX, "-daejeon_b_v1", "-daejeon_c_v1"))
                        else f"{periods}의 기록 기반 대여·반납량입니다. 피처 키로 붙입니다.",
                        f"{first} ~ {last}",
                        target_files,
                        selection_key=f"training:{targets}",
                    ),
                )
            )
    return entries


def holiday_page(path: Path) -> tuple[list[dict], dict]:
    """행과 페이지 정보를 같은 응답에서 읽어 수집 건수를 대조할 수 있게 한다."""
    content = json.loads(path.read_text(encoding="utf-8-sig"))
    response = content.get("response", {})
    if response.get("header", {}).get("resultCode", "00") != "00":
        raise ValueError(f"공휴일 원본에 조회 오류가 기록돼 있습니다. {path.name}")
    body = response.get("body", {})
    items = body.get("items") or {}
    rows = items.get("item", [])
    return ([rows] if isinstance(rows, dict) else rows), body


def holiday_items(path: Path) -> list[dict]:
    return holiday_page(path)[0]


def _csv_preview(read_bytes, *, inventory: bool = False) -> dict:
    # 텍스트의 앞부분만 읽고 서울시 파일에서 사용되는 두 인코딩을 처리합니다.
    raw = read_bytes(128 * 1024)
    for encoding in ("utf-8-sig", "cp949"):
        try:
            # 마지막 문자가 읽기 한계에서 잘렸을 수 있어 마지막 줄은 제외합니다.
            sample = (
                raw[: raw.rfind(b"\n") + 1]
                if raw.endswith(b"\n") or len(raw) == 128 * 1024
                else raw
            )
            text = sample.decode(
                encoding, errors="replace" if encoding == "cp949" else "strict"
            )
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("CSV 문자 인코딩을 읽을 수 없습니다.")
    records = csv.reader(io.StringIO(text, newline=""))
    headers = next(records, [])
    if (
        inventory
        and len(headers) == len(INVENTORY_COLUMNS)
        and re.fullmatch(r"\d{4}-\d{2}-\d{2}", headers[0])
    ):
        return dict(zip(INVENTORY_COLUMNS, headers))
    values = next((record for record in records if record), [])
    if (
        len(headers) == 5
        and headers[0].lstrip().startswith("format: day(UTC)")
        and values
    ):
        location = re.search(r"location:(\d+_\d+)", headers[-1])
        fields = ["day(UTC)", "hour(UTC)", "value", "day(KST)", "hour(KST)"]
        row = dict(zip(fields, (value.strip() for value in values)))
        if location:
            row["격자(nx_ny)"] = location[1]
        return row
    return dict(zip(headers, values))


def json_preview(path: Path) -> dict:
    opener = gzip.open if path.suffix.lower() == ".gz" else Path.open
    limit = 8 * 1024 * 1024
    with opener(path, "rb") as stream:
        sample = stream.read(limit + 1)
    if len(sample) > limit:
        raise ValueError("8 MiB 이하의 JSON만 미리 볼 수 있습니다.")
    content = json.loads(sample.decode("utf-8-sig"))
    if isinstance(content, dict) and "getStationListHist" in content:
        return next(iter(content["getStationListHist"].get("row", [])), {})
    if isinstance(content, dict):
        response = content.get("response", content)
        if isinstance(response, dict):
            body = response.get("body", response)
            if isinstance(body, dict):
                content = body.get(
                    "items", body.get("records", body.get("item", content))
                )
                if isinstance(content, dict) and "item" in content:
                    content = content["item"]
    row = next(iter(content), {}) if isinstance(content, list) else content
    return row if isinstance(row, dict) else {"value": row}


def preview_row(path: Path) -> tuple[str, dict]:
    """읽어 온 데이터 파일 안의 한 행과 실제 출처를 반환합니다."""
    source = path.name
    match path.suffix.lower():
        case ".parquet":
            batch = next(pq.ParquetFile(path).iter_batches(batch_size=1), None)
            row = {} if batch is None else batch.to_pylist()[0]
        case ".xml":
            try:
                with path.open("rb") as stream:
                    item = next(
                        (
                            node
                            for _, node in ET.iterparse(stream)
                            if node.tag == "item"
                        ),
                        None,
                    )
            except ET.ParseError as exc:
                raise ValueError(f"{source}의 XML 형식이 올바르지 않습니다.") from exc
            row = {field.tag: field.text for field in item} if item is not None else {}
        case ".gz" if path.name.lower().endswith(".json.gz"):
            row = json_preview(path)
        case ".csv" | ".gz":
            opener = gzip.open if path.suffix.lower() == ".gz" else Path.open
            with opener(path, "rb") as stream:
                row = _csv_preview(stream.read)
        case ".zip":
            with ZipFile(path, metadata_encoding="cp949") as archive:
                if re.fullmatch(
                    r"(?:N37E12[67]|N36E127)\.SRTMGL1\.hgt\.zip", path.name
                ):
                    tile = path.name.split(".")[0]
                    member = f"{tile}.hgt"
                    # HGT 첫 표본은 타일 북서쪽 모서리의 고도다.
                    with archive.open(member) as stream:
                        height = int.from_bytes(stream.read(2), "big", signed=True)
                    return f"{source} / {member}", {
                        "source_tile": tile,
                        "latitude": int(tile[1:3]) + 1,
                        "longitude": int(tile[-3:]),
                        "elevation_m": None if height == -32768 else height,
                    }
                if path.name.startswith("kma_seoul_vilage_fcst_") or (
                    "vilage" in path.parts and re.fullmatch(r"\d{12}", path.stem)
                ):
                    member = next(
                        (
                            entry
                            for entry in archive.namelist()
                            if entry.endswith((".json", ".json.gz"))
                        ),
                        None,
                    )
                    if member is None:
                        raise ValueError("미리 볼 기상청 단기예보 JSON이 없습니다.")
                    with archive.open(member) as stream:
                        if member.endswith(".gz"):
                            with gzip.GzipFile(fileobj=stream) as payload:
                                response = json.load(payload)
                        else:
                            response = json.load(stream)
                        rows = response["response"]["body"]["items"]["item"]
                    if not isinstance(rows, list) or not rows:
                        raise ValueError("예보 항목이 비어 있습니다.")
                    return f"{source} / {member}", rows[0]
                csv_member = next(
                    (
                        entry
                        for entry in archive.namelist()
                        if entry.lower().endswith(".csv")
                        and not entry.startswith("__MACOSX/")
                    ),
                    None,
                )
                if csv_member is None:
                    raise ValueError("ZIP에 미리 볼 CSV가 없습니다.")
                with archive.open(csv_member) as stream:
                    row = _csv_preview(
                        stream.read, inventory="inventory_hourly" in path.parts
                    )
                source = f"{source} / {csv_member}"
        case ".json":
            if "holiday" in path.parts:
                row = next(iter(holiday_items(path)), {})
            else:
                row = json_preview(path)
        case ".xlsx":
            workbook = load_workbook(path, read_only=True, data_only=True)
            try:
                rows = workbook.active.values
                if "sensor_locations" in path.parts:
                    headers = next(
                        (cells for cells in rows if "방문자 센서코드" in cells), ()
                    )
                elif "station" in path.parts:
                    headers = next(
                        (
                            cells
                            for cells in rows
                            if any("대여소" in str(cell) for cell in cells)
                        ),
                        (),
                    )
                else:
                    headers = next(
                        (
                            cells
                            for cells in rows
                            if any(cell is not None for cell in cells)
                        ),
                        (),
                    )
                values = next(
                    (
                        cells
                        for cells in rows
                        if any(cell is not None for cell in cells)
                    ),
                    (),
                )
                row = {
                    str(header).replace("\n", " "): value
                    for header, value in zip(headers, values)
                    if header is not None
                }
            finally:
                workbook.close()
        case _:
            raise ValueError(f"미리보기 형식이 지원되지 않습니다. {path.suffix}")
    return source, row
