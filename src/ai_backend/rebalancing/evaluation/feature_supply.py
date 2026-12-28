"""지역별 모델 C 열을 월별 조회·외부 자료·모의 실적 공급원에 연결한다."""

import re
from functools import cache
from types import MappingProxyType

from ai_backend.features.custom_features import CUSTOM_KEY, CustomFeature
from ai_backend.features.registry import GROUP_OUTPUT_COLUMNS, RL_SUPPLY

from ..regions import DAEJEON
from .dynamic_features import dynamic_columns
from .periods import InsufficientInput


@cache
def column_sources(region):
    # 기준 시각과 기준판 식별자, 정답 열은 모델 입력에 포함하지 않는다.
    sources = dict.fromkeys(
        set(GROUP_OUTPUT_COLUMNS["stations"]) - {"prediction_at_kst", "snapshot_month"},
        "static",
    )
    if region == DAEJEON:
        sources["model_station_id"] = "static"
    dynamic = dynamic_columns(region)
    for group, role in RL_SUPPLY[region].items():
        for column in GROUP_OUTPUT_COLUMNS[group]:
            if role not in {"static", "dynamic", "external"} or (
                (column in dynamic) != (role == "dynamic")
                or sources.setdefault(column, role) != role
            ):
                raise ValueError(
                    f"{region} {column} 피처 공급 방식과 모의 계산기를 확인하세요."
                )
    return MappingProxyType(sources)


# 열 이름은 후보 판정에만 쓴다. 실제로는 해당 월에 봉인한 정의와 대조한다.
_CUSTOM_OUTPUT = re.compile(rf"({CUSTOM_KEY.pattern})_[1-9][0-9]*_\w{{1,36}}")


def custom_group(column):
    match = _CUSTOM_OUTPUT.fullmatch(column)
    return match[1] if match else None


def unsupported_columns(region, columns):
    return {
        col
        for col in set(columns).difference(column_sources(region))
        if not custom_group(col)
    }


def validate_supply(manifest, region, columns):
    """모델이 선택한 열만 검사한다. Drive의 현재 설정으로 과거 정의를 바꾸지 않는다."""
    selected = set(columns)
    missing = set(manifest.get("missing_optional_groups", ()))
    for key, role in RL_SUPPLY[region].items():
        if (
            role != "dynamic"
            and key in missing
            and selected.intersection(GROUP_OUTPUT_COLUMNS[key])
        ):
            raise InsufficientInput(f"{manifest['month']} 선택 피처 자료 없음 · {key}")
    custom = {key for name in selected if (key := custom_group(name))}
    for key in sorted(custom):
        try:
            data = dict(manifest["custom_features"][key])
            outputs = data.pop("output_columns")
            recipe = CustomFeature(**data)
        except (TypeError, ValueError, KeyError) as exc:
            raise InsufficientInput(f"사용자 피처 정의를 확인하세요. {key}") from exc
        if (
            recipe.key != key
            or recipe.region != region
            or list(recipe.output_columns) != outputs
            or any(col not in outputs for col in selected if custom_group(col) == key)
        ):
            raise ValueError(f"사용자 피처 판본·지역·출력 열 불일치 · {key}")
        if key in missing or not recipe.rl_external:
            raise InsufficientInput(
                f"사용자 피처의 외부 자료 등록과 월별 입력을 확인하세요. {key}"
            )
