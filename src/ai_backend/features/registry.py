"""Shared metadata for the Drive catalog and selectable feature groups."""

import tomllib
from dataclasses import dataclass
from importlib.resources import files
from pathlib import PurePosixPath


@dataclass(frozen=True)
class Source:
    name: str
    kind: str
    pattern: str
    description: str
    coverage: str = ""
    source_url: str = ""
    preprocess: str = ""
    keys: tuple[str, ...] = ()
    unit: str = ""
    additional_patterns: tuple[str, ...] = ()

    def describe(self) -> str:
        details = [self.description]
        if self.unit:
            details.append(f"단위 · {self.unit}")
        if self.keys:
            details.append(f"키 · {', '.join(self.keys)}")
        if self.preprocess:
            details.append(f"정제 · {self.preprocess}")
        return " · ".join(details)


with files("ai_backend").joinpath("config", "datasets.toml").open("rb") as stream:
    _registry = tomllib.load(stream)


def _sources(registry):
    return {
        key: Source(
            **{
                **values,
                "keys": tuple(values.get("keys", ())),
                "additional_patterns": tuple(values.get("additional_patterns", ())),
            }
        )
        for key, values in registry["sources"].items()
    }


SOURCES = _sources(_registry)
with files("ai_backend").joinpath("config", "daejeon.toml").open("rb") as stream:
    _daejeon = tomllib.load(stream)

CATALOG_SOURCES = {
    "seoul": SOURCES,
    "daejeon": {**_sources(_daejeon), "holidays": SOURCES["holidays"]},
}
CATALOG_METADATA = {"daejeon": _daejeon["metadata_patterns"]}
# 시뮬레이션에 공급하는 방식은 지역별 학습 피처와 함께 등록한다.
RL_SUPPLY = {
    region: {
        key: spec["rl_supply"]
        for key, spec in catalog["features"].items()
        if "rl_supply" in spec
    }
    for region, catalog in (("seoul", _registry), ("daejeon", _daejeon))
}
GROUP_OUTPUT_COLUMNS = {
    key: tuple(values["columns"]) for key, values in _registry["features"].items()
}
FEATURE_SOURCES = {
    key: tuple(values["sources"]) for key, values in _registry["features"].items()
}
FEATURE_LABELS = {
    key: values["label"]
    for key, values in _registry["features"].items()
    if not values.get("required")
}
REQUIRED_LABELS = {
    key: values["label"]
    for key, values in _registry["features"].items()
    if values.get("required")
}
DEFAULT_FEATURES = tuple(_registry["default_features"])
DAEJEON_LABELS = {key: spec["label"] for key, spec in _daejeon["features"].items()}
DAEJEON_REQUIRED = {"stations": "타슈 전월 대여소 기준정보", "rentals": "타슈 모델 C 기록 기반 정답"}
DAEJEON_SOURCES = {key: tuple(spec["sources"]) for key, spec in _daejeon["features"].items()}
DAEJEON_PROFILE_SOURCE = "profile_b_v2"
DAEJEON_PROFILE = tuple(k for k, sources in DAEJEON_SOURCES.items() if DAEJEON_PROFILE_SOURCE in sources)
DAEJEON_PROFILE_BASIS = "daejeon_profile_b_v2"
DAEJEON_PROFILE_WINDOWS = ((0, 30), (30, 60), (60, 90), (60, 120))
for _key, _spec in _daejeon["features"].items():
    # 대전 전용 묶음은 출력 명세만 등록한다. 서울의 선택 목록은 그대로 유지한다.
    _columns = tuple(_spec["columns"])
    if _columns != GROUP_OUTPUT_COLUMNS.setdefault(_key, _columns):
        raise ValueError(f"대전 {_key.upper()} 출력 열과 공통 피처 열이 다릅니다.")

STATION_SNAPSHOTS = SOURCES["stations"].pattern
STATION_CAPACITY = SOURCES["station_capacity"].pattern
WEATHER_FILES = SOURCES["weather"].pattern
PRECIPITATION_FILES = SOURCES["precipitation"].pattern
PRESSURE_FILES = SOURCES["asos_pressure_hourly"].pattern
HOLIDAY_FILES = SOURCES["holidays"].pattern
RENTAL_COUNTS = PurePosixPath(SOURCES["rentals"].pattern).parent.as_posix()
RENTAL_PROFILE = SOURCES["rental_profile"].pattern
RENTAL_PROFILE_GROUPS = ("usual_rentals", "usual_returns", "commute")
RECENT_USAGE = SOURCES["recent_usage"].pattern
RECENT_INPUT_GROUPS = tuple(
    key for key, sources in FEATURE_SOURCES.items() if "recent_usage" in sources
)
NEIGHBOR_GROUPS = ("sd", "od", "dc")
ND_GROUPS = {f"nd_{key}": key for key in NEIGHBOR_GROUPS}
RECENT_GROUPS = tuple(key for key in RECENT_INPUT_GROUPS if key not in NEIGHBOR_GROUPS)
INVENTORY_COUNTS = PurePosixPath(SOURCES["inventory"].pattern).parent.as_posix()
TARGET_EVIDENCE_FILES = (
    "processed/bike/seoul/features/station_operation_intervals.parquet",
    "processed/bike/seoul/features/rental_collection_intervals.parquet",
)
NEARBY_TRANSIT = PurePosixPath(SOURCES["nearby_transit"].pattern).parent.as_posix()
STATION_EVENTS = PurePosixPath(SOURCES["event_schedule"].pattern).parents[1].as_posix()
SDOT_FEATURE_FILE = SOURCES[FEATURE_SOURCES["population_sdot"][0]].pattern
SDOT_HISTORY_DAYS = 56
