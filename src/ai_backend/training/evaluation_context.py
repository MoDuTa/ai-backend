"""Identify the data and scoring rules behind a Model C comparison."""

from collections.abc import Iterable

from mlflow.entities import DatasetInput

from ai_backend.features.dataset_catalog import MONTH_PATTERN
from ai_backend.training.run_history import dataset_reference

# Update this when target row filtering, clipping, or aggregation semantics change.
# v2는 선택한 기간에 끝나는 정답만 구간별로 평가한다.
FLOW_SCORING_VERSION = "model-c-flow-v2"


def comparison_context(
    *,
    region: str | None,
    profile: str,
    target_basis: str | None,
    evaluation_kind: str,
    inputs: Iterable[DatasetInput],
) -> dict:
    return comparison_context_from_references(
        region=region,
        profile=profile,
        target_basis=target_basis,
        evaluation_kind=evaluation_kind,
        references=(dataset_reference(item) for item in inputs),
    )


def comparison_context_from_references(
    *,
    region: str | None,
    profile: str,
    target_basis: str | None,
    evaluation_kind: str,
    references: Iterable[dict],
) -> dict:
    purpose = "test" if evaluation_kind == "independent_test" else "validation"
    datasets = {}
    for ref in references:
        if ref["context"] != purpose:
            continue
        source_profile, separator, month = ref["name"].rpartition("/")
        if (
            source_profile != profile
            or not separator
            or not MONTH_PATTERN.fullmatch(month)
            or month in datasets
        ):
            raise ValueError("평가 월과 피처 조합별로 고유한 데이터 버전이 필요합니다.")
        datasets[month] = ref["sha256"]
    return {
        "region": region,
        "profile": profile,
        "target_basis": target_basis,
        "evaluation_kind": evaluation_kind,
        "scoring_version": FLOW_SCORING_VERSION,
        "datasets": datasets,
    }
