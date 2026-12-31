"""번호 변환을 마친 Prediction 요청과 관측 마감까지 확보한 자료로 모델 C 입력을 만든다."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from ai_backend.api.main import ServiceUnavailable
from ai_backend.api.prediction_input import PredictRequest
from ai_backend.features.registry import (
    DAEJEON_PROFILE,
    GROUP_OUTPUT_COLUMNS,
    NEIGHBOR_GROUPS,
    RENTAL_PROFILE_GROUPS,
)
from ai_backend.features.unified import TYPES
from ai_backend.rebalancing.contracts import Usage
from ai_backend.rebalancing.evaluation.dynamic_features import (
    Edges,
    dynamic_columns,
    simulated_values,
)

from .auth import TENANT_REGIONS

if TYPE_CHECKING:
    from .releases import Bundle

type Row = Mapping[str, int | float | str | None]
type Grid = tuple[int, int, datetime]
type ProfileKey = tuple[str, int, int]
type Links = Mapping[str, tuple[str, ...]]


@dataclass(frozen=True)
class FeatureInputs:
    """공급자가 회차별로 고정한 원자료 색인. available_at은 사용 자료 중 가장 늦은 수신 시각."""

    region: str
    base_time: datetime
    available_at: datetime
    station_sha256: str
    version: str
    stations: Mapping[str, Row] = field(default_factory=dict)
    holidays: Mapping[date, tuple[str, ...]] = field(default_factory=dict)
    weather: Mapping[Grid, Row] = field(default_factory=dict)
    pressure: Mapping[datetime, float] = field(default_factory=dict)
    profiles: Mapping[ProfileKey, Row] = field(default_factory=dict)
    # SD·OD는 양방향 실적을 공유하고 DC는 대여/반납별로 다른 이웃을 쓴다.
    neighbors: Mapping[tuple[str, str], Links] = field(default_factory=dict)
    # 마감 시각 직전 6칸, 과거부터 최신 순. T4·N-D를 쓸 때만 필요하다.
    history: Mapping[str, tuple[Usage, ...]] = field(default_factory=dict)

    def matches(self, region: str, at: datetime, digest: str) -> bool:
        return bool(
            self.region == region
            and self.base_time == at
            and self.station_sha256 == digest
            and self.version
            and self.available_at.utcoffset() is not None
            and self.available_at <= at - timedelta(minutes=2)
        )

    def holiday_names(self, day: date) -> tuple[str, ...] | None:
        """빈 튜플만 비공휴일 확정이다. 날짜 누락이나 잘못된 값은 미수신이다."""
        names = self.holidays.get(day)
        if not isinstance(names, tuple) or not all(
            isinstance(name, str) and name.strip() for name in names
        ):
            return None
        return names


@dataclass(frozen=True)
class ForecastBatch:
    station_numbers: tuple[str, ...]
    features: pa.RecordBatch
    excluded: dict[str, str]
    input_version: str | None


class MissingFeatures(ServiceUnavailable):
    """선정 모델에 필요한 자료나 실시간 변환기가 준비되지 않았다."""


def _columns(groups):
    return {name for group in groups for name in GROUP_OUTPUT_COLUMNS[group]}


WEATHER = _columns(("weather", "precipitation"))
HOLIDAY = _columns(("holidays",))
PRESSURE = "sea_level_pressure_hpa"
STATIC = {"nx", "ny", "srtm_elevation_m"}


def _relations(columns, numbers, sources):
    # 요청에서 빠진 이웃도 매핑 수에는 포함하되 실적에는 미관측으로 넣는다.
    index = {key: i for i, key in enumerate(numbers)}
    result = {}
    for method in NEIGHBOR_GROUPS:
        for side in ("rental", "return") if method == "dc" else ("both",):
            prefix = method + "_" + (side + "_" if side != "both" else "")
            if not any(c.startswith((prefix, "nd_" + prefix)) for c in columns):
                continue
            links = sources.neighbors.get((method, side)) if sources else None
            if links is None:
                raise MissingFeatures(f"이웃 기준판 누락 · {method}/{side}")
            owners, others = [], []
            for key in numbers:
                targets = links.get(key, ())
                if key in targets or len(targets) != len(set(targets)):
                    raise MissingFeatures("자기 연결 또는 중복 이웃입니다.")
                for other in targets:
                    owners.append(index[key])
                    others.append(index.setdefault(other, len(index)))
            result[method, side] = Edges(
                np.asarray(owners, dtype=np.int32), np.asarray(others, dtype=np.int32)
            )
    return tuple(index), result


def history_matches(station, history: tuple[Usage, ...]) -> bool:
    """6칸 이력의 누적 대여·반납과 요청에서 관측된 값만 대조한다."""
    updated = replace(station, usage_history=history)
    return all(
        value is None or value == actual
        for value, actual in zip(
            station.recent_counts, updated.recent_counts, strict=True
        )
    )


def _observations(request, sources, columns, cutoff, excluded):
    rows = []
    recorded = any(c.startswith(("recorded_", "nd_")) for c in columns)
    inputs = {s.station_id: s for s in request.stations}
    snapshot = request.snapshot()
    for station in snapshot.stations:
        key = station.station_no
        if not station.operating:
            excluded[key] = "not_operating"
        elif inputs[key].snapshot_at > cutoff:
            excluded[key] = "after_cutoff"
        elif recorded:
            history = sources.history.get(key) if sources else None
            if (
                not history
                or len(history) != 6
                or any(u.rentals is None or u.returns is None for u in history)
            ):
                excluded[key] = "missing_history"
                continue
            # 누적값만으로는 거래 발생 칸 수를 알 수 없다. 별도 이력과 맞는지 확인한다.
            if not history_matches(station, history):
                excluded[key] = "history_mismatch"
                continue
        if key not in excluded:
            rows.append(station)
    return replace(snapshot, stations=tuple(rows), lead_minutes=2)


def _encode(name, values, manifest):
    """학습 시점의 범주 사전과 자료형을 적용한다. 요청별로 새 번호를 매기지 않는다."""
    algorithm = manifest["algorithm"]
    dtype = {
        "VARCHAR": pa.string(),
        "BOOLEAN": pa.bool_(),
        "UTINYINT": pa.uint8(),
        "INTEGER": pa.int32(),
        "DOUBLE": pa.float64(),
    }[TYPES.get(name, "DOUBLE")]
    array = pa.array(values, type=dtype, from_pandas=True)
    if algorithm in {"lightgbm", "random_forest"}:
        codes = manifest["category_values"]
        if name in codes:
            array = pc.index_in(
                array, value_set=pa.array(codes[name], type=pa.string())
            )
        array = array.cast(pa.float32())
    elif algorithm == "catboost":
        if name in manifest["categorical"]:
            encoding = manifest.get("category_encoding")
            if encoding is None:
                return array.cast(pa.string())
            if (
                encoding != "utf8_hex_v1"
                or manifest.get("category_missing_token") != "m"
            ):
                raise MissingFeatures("지원하지 않는 CatBoost 범주 변환입니다.")
            return pa.array(
                [
                    "v" + str(v).encode().hex().upper() if v is not None else "m"
                    for v in array.to_pylist()
                ],
                type=pa.string(),
            )
        array = array.cast(pa.float64())
    # XGBoost는 학습 때와 같이 원래 값을 받아 저장된 범주 사전으로 변환한다.
    if (
        pa.types.is_floating(array.type)
        and pc.any(pc.invert(pc.is_finite(array))).as_py()
    ):
        raise ValueError(f"유한하지 않은 입력 · {name}")
    return array


def feature_layout(region: str, columns: list[str], at: datetime):
    """배포 검사와 실시간 변환에 같은 열 구성을 쓴다. 자료 수신 여부는 요청 시 판정한다."""
    common = {
        "weekday": at.isoweekday(),
        "slot_10min": at.hour * 6 + at.minute // 10,
        "month_of_year": at.month,
        "season": (at.month % 12) // 3 or 4,
        "is_weekend": at.isoweekday() >= 6,
    }
    selected = set(columns)
    profiles = _columns(
        DAEJEON_PROFILE if region == "daejeon" else (*RENTAL_PROFILE_GROUPS, "usual_pf")
    )
    static = STATIC | ({"model_station_id"} if region == "daejeon" else {"rack_count"})
    dynamic = selected & dynamic_columns(region)
    unknown = selected - (
        common.keys()
        | static
        | profiles
        | dynamic
        | HOLIDAY
        | WEATHER
        | {"station_no", PRESSURE}
    )
    if unknown:
        raise MissingFeatures(f"공급 방식이 없는 모델 입력 · {sorted(unknown)}")
    return common, profiles, static, dynamic


def build_features(
    request: PredictRequest, bundle: "Bundle", sources: FeatureInputs | None = None
) -> ForecastBatch:
    """infer_mapped 안에서 호출한다. 반환한 번호 순서로만 회귀 결과를 결합한다."""
    at = request.base_time
    cutoff = at - timedelta(minutes=2)
    region = bundle.region
    table = bundle.stations
    manifest = bundle.forecast.manifest
    if (
        table is None
        or table.tenant != request.tenant_id
        or TENANT_REGIONS.get(request.tenant_id) != region
        or manifest["region"] != region
    ):
        raise MissingFeatures("요청과 대여소·모델 지역이 일치하지 않습니다.")
    if sources is not None and not sources.matches(region, at, table.digest):
        raise MissingFeatures(
            "외부 입력의 지역·회차·대여소 기준판·수신 시각을 확인하세요."
        )

    # 월별 학습셋과 같은 ISO 요일, 10분 슬롯, 직전 정각 실황을 사용한다.
    hour = at.replace(minute=0) - timedelta(hours=1)
    columns = manifest["feature_columns"]
    selected = set(columns)
    common, profiles, static, dynamic = feature_layout(region, columns, at)
    weekday, slot = common["weekday"], common["slot_10min"]
    excluded = {}
    observed = _observations(request, sources, dynamic, cutoff, excluded)
    version = sources.version if sources else None
    if not observed.stations:
        if all(reason == "not_operating" for reason in excluded.values()):
            return _batch(columns, [], manifest, excluded, version)
        raise MissingFeatures("마감 시점까지 사용할 수 있는 대여소 실적이 없습니다.")
    if selected & HOLIDAY:
        holidays = sources.holiday_names(at.date()) if sources else None
        if holidays is None:
            raise MissingFeatures("공휴일 자료가 없습니다.")
        names = sorted(set(holidays))
        common.update(
            is_holiday=bool(names),
            holiday_name=", ".join(names) or None,
            is_substitute_holiday=any("대체" in n for n in names),
        )
    if PRESSURE in selected:
        if sources is None or hour not in sources.pressure:
            raise MissingFeatures("해당 관측 시각의 해면기압이 없습니다.")
        common[PRESSURE] = sources.pressure[hour]

    numbers, relations = _relations(dynamic, tuple(observed.by_station), sources)
    dynamic_values = (
        simulated_values(
            observed,
            numbers,
            relations,
            dynamic,
            history_by_station=sources.history if sources else None,
        )
        if dynamic
        else {}
    )
    rows = []
    location_fields = sorted((selected & static) - {"rack_count"})
    grid_fields = sorted(selected & WEATHER)
    profile_fields = sorted(selected & profiles)
    for i, station in enumerate(observed.stations):
        key = station.station_no
        info = sources.stations.get(key, {}) if sources else {}
        row = {**common, "station_no": key, "rack_count": station.capacity}
        try:
            for name in location_fields:
                row[name] = info[name]
            if "model_station_id" in selected and not row["model_station_id"]:
                raise KeyError("model_station_id")
            if grid_fields:
                grid = (info["nx"], info["ny"], hour)
                weather = sources.weather.get(grid, {}) if sources else {}
                for name in grid_fields:
                    row[name] = weather[name]
            if profile_fields:
                profile = (
                    sources.profiles.get((key, weekday, slot), {}) if sources else {}
                )
                for name in profile_fields:
                    row[name] = profile[name]
        except KeyError as exc:
            excluded[key] = f"missing:{exc.args[0]}"
            continue
        for name in dynamic:
            row[name] = dynamic_values[name][i]
        rows.append(row)
    if not rows:
        raise MissingFeatures("모델 피처를 구성할 수 있는 대여소가 없습니다.")
    if "model_station_id" in selected:
        counts = Counter(r["model_station_id"] for r in rows)
        for row in rows:
            if counts[row["model_station_id"]] > 1:
                excluded[row["station_no"]] = "duplicate_model_station_id"
        rows = [r for r in rows if r["station_no"] not in excluded]
        if not rows:
            raise MissingFeatures("대전 학습용 대여소 ID가 중복됩니다.")
    return _batch(columns, rows, manifest, excluded, version)


def _batch(columns, rows, manifest, excluded, version):
    """정상 열은 한 번만 변환하고, 값 오류가 난 열에서만 잘못된 행을 찾는다."""
    keys = tuple(r["station_no"] for r in rows)
    arrays = []
    bad = set()
    for name in columns:
        values = [row[name] for row in rows]
        try:
            arrays.append(_encode(name, values, manifest))
        except (ValueError, TypeError, OverflowError) as exc:
            # 공통 입력·범주 사전 오류나 변환 규칙 미지원은 지점 누락으로 숨기지 않는다.
            invalid = set()
            for i, value in enumerate(values):
                try:
                    _encode(name, [value], manifest)
                except (ValueError, TypeError, OverflowError):
                    invalid.add(i)
                    excluded[keys[i]] = f"invalid:{name}"
                    values[i] = None
            bad.update(invalid)
            if not invalid or len(bad) == len(keys):
                raise MissingFeatures(
                    "모델 입력 자료형이 학습 명세와 다릅니다."
                ) from exc
            arrays.append(_encode(name, values, manifest))
    batch = pa.RecordBatch.from_arrays(arrays, names=columns)
    if bad:
        keep = [i for i in range(len(keys)) if i not in bad]
        keys = tuple(keys[i] for i in keep)
        batch = batch.take(keep)
    return ForecastBatch(keys, batch, excluded, version)
