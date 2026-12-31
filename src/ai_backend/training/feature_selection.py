"""월별 학습셋은 유지하면서 실험별 입력 묶음을 실제 모델 열로 변환한다."""

from ai_backend.features.custom_features import CUSTOM_KEY
from ai_backend.features.regions import DAEJEON, SEOUL, artifact_region, training_region
from ai_backend.features.registry import (
    DAEJEON_LABELS,
    FEATURE_LABELS,
    GROUP_OUTPUT_COLUMNS,
)

SEOUL_WEATHER = {
    "weather_temperature": {"weather": ("temperature_c",)},
    "weather_precipitation": {
        "weather": ("precipitation_1h_mm",),
        "precipitation": ("precipitation_type",),
    },
    "weather_humidity": {"weather": ("relative_humidity_pct",)},
    "weather_wind": {"weather": ("wind_speed_ms",)},
}
SEOUL_TRAINING_LABELS = FEATURE_LABELS | {
    "weather_temperature": "기온",
    "weather_precipitation": "강수량 및 강수형태",
    "weather_humidity": "습도",
    "weather_wind": "풍속",
}
WEATHER_DATA_GROUPS = {"weather", "precipitation"}
GRID_COLUMNS = {"nx", "ny"}


def seoul_weather_selected(groups: tuple[str, ...]) -> bool:
    return bool((WEATHER_DATA_GROUPS | {"pressure"} | SEOUL_WEATHER.keys()).intersection(groups))


def training_groups(
    selected: tuple[str, ...] | list[str] | None,
    region: str,
    available: tuple[str, ...] | list[str] | None = None,
) -> tuple[str, ...] | None:
    """생략은 기존 전체 열, 명시한 빈 목록은 대여소·요일·시간대 기본 열만 뜻한다."""
    if selected is None:
        return None
    if not isinstance(selected, (tuple, list)) or not all(
        isinstance(key, str) and key for key in selected
    ):
        raise ValueError("학습 피처는 묶음 ID 목록으로 지정하세요.")
    if len(set(selected)) != len(selected):
        raise ValueError("학습 피처 묶음이 중복되었습니다.")
    labels = DAEJEON_LABELS if training_region(region) == DAEJEON else SEOUL_TRAINING_LABELS
    for key in selected:
        if key not in labels and not (region == SEOUL and CUSTOM_KEY.fullmatch(key)):
            raise ValueError(f"{region}에서 지원하지 않는 학습 피처입니다. {key}")
        if available is not None and key not in available:
            raise ValueError(f"학습셋에 포함되지 않은 피처입니다. {key}")
    # 체크 순서가 달라도 같은 실험 조건으로 저장한다. 열 순서는 Parquet을 따른다.
    return tuple(sorted(selected))


def training_columns(
    columns: tuple[str, ...],
    manifest: dict,
    groups: tuple[str, ...],
    month: str,
    *,
    keep_legacy_grid: bool = False,
) -> tuple[str, ...]:
    """검증된 학습 가능 열 중 필수 열과 선택한 묶음만 보존한다."""
    available = manifest.get("feature_groups")
    missing = manifest.get("missing_optional_groups", [])
    if not all(
        isinstance(keys, list) and all(isinstance(k, str) for k in keys)
        for keys in (available, missing)
    ):
        raise ValueError(f"{month} 학습셋의 피처 묶음 기록을 확인하세요.")
    # station_no는 대전 장소 ID 사용 시 이미 모델 입력에서 제외되어 있다.
    keep = set(GROUP_OUTPUT_COLUMNS["stations"]) | {"model_station_id"}
    seoul = artifact_region(manifest) == SEOUL
    if seoul and not keep_legacy_grid and not seoul_weather_selected(groups):
        keep.difference_update(GRID_COLUMNS)
    for key in groups:
        weather = SEOUL_WEATHER.get(key, {}) if seoul else {}
        required = set(weather) if weather else {key}
        if required.difference(available) or (
            not manifest.get("unified_schema") and required.intersection(missing)
        ):
            raise ValueError(f"{month} 학습셋에서 사용할 수 없는 피처입니다. {key}")
        if CUSTOM_KEY.fullmatch(key):
            # 현재 Drive 설정이 바뀌어도 생성 당시 묶음에 속한 열만 허용한다.
            recipes = manifest.get("custom_features")
            recipe = recipes.get(key) if isinstance(recipes, dict) else None
            names = recipe.get("output_columns") if isinstance(recipe, dict) else None
            if (
                not isinstance(names, list)
                or not names
                or not all(
                    isinstance(name, str) and name.startswith(f"{key}_{i}_")
                    for i, name in enumerate(names, 1)
                )
            ):
                raise ValueError(f"{month} 사용자 피처 열 기록을 확인하세요. {key}")
        elif weather:
            names = tuple(name for fields in weather.values() for name in fields)
        else:
            names = GROUP_OUTPUT_COLUMNS[key]
        if absent := set(names).difference(columns):
            raise ValueError(
                f"{month} 피처 열 누락 · {key} · {', '.join(sorted(absent))}"
            )
        keep.update(names)
    return tuple(name for name in columns if name in keep)
