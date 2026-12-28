"""지역별 모델 C 열을 월별 조회·외부 자료·모의 실적 공급원에 연결한다."""

from functools import cache
from types import MappingProxyType

from ai_backend.features.registry import GROUP_OUTPUT_COLUMNS, RL_SUPPLY

from ..regions import DAEJEON
from .dynamic_features import dynamic_columns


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


def unsupported_columns(region, columns):
    return set(columns).difference(column_sources(region))
