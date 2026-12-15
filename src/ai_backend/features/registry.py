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

SOURCES = {
    key: Source(**{**values, "keys": tuple(values.get("keys", ()))})
    for key, values in _registry["sources"].items()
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

STATION_SNAPSHOTS = SOURCES["stations"].pattern
WEATHER_FILES = SOURCES["weather"].pattern
PRECIPITATION_FILES = SOURCES["precipitation"].pattern
HOLIDAY_FILES = SOURCES["holidays"].pattern
RENTAL_COUNTS = PurePosixPath(SOURCES["rentals"].pattern).parent.as_posix()
INVENTORY_COUNTS = PurePosixPath(SOURCES["inventory"].pattern).parent.as_posix()
TARGET_EVIDENCE_FILES = (
    "processed/bike/seoul/features/station_operation_intervals.parquet",
    "processed/bike/seoul/features/rental_collection_intervals.parquet",
)
NEARBY_TRANSIT = PurePosixPath(SOURCES["nearby_transit"].pattern).parent.as_posix()
STATION_EVENTS = PurePosixPath(SOURCES["event_schedule"].pattern).parents[1].as_posix()
SDOT_FEATURE_FILE = SOURCES[FEATURE_SOURCES["population_sdot"][0]].pattern
SDOT_HISTORY_DAYS = 56
