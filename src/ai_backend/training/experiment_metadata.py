"""워크플로우와 Optuna, MLflow, 공유 파일이 사용하는 이식 가능한 실험 정보."""

import json
import re

from ai_backend.training.feature_selection import training_groups


def experiment_metadata(experiment: dict | None) -> dict:
    """실행 경로나 전체 요청을 복사하지 않고 두 식별자만 보관한다."""
    if experiment is None:
        return {}
    if (
        not isinstance(experiment, dict)
        or set(experiment) != {"experiment_id", "group_id"}
        or not all(
            isinstance(value, str)
            and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", value)
            for value in experiment.values()
        )
    ):
        raise ValueError("워크플로우 실험 ID와 그룹 ID를 확인하세요.")
    return {"workflow_experiment": dict(experiment)}


def _selected_groups(metadata: dict) -> tuple[str, ...]:
    groups = training_groups(
        metadata["training_features"], metadata.get("region", "seoul")
    )
    if groups is None or list(groups) != metadata["training_features"]:
        raise ValueError("학습 피처 묶음 기록이 올바르지 않습니다.")
    return groups


def experiment_tags(metadata: dict) -> dict[str, str]:
    record = experiment_metadata(metadata.get("workflow_experiment"))
    tags = {f"moduta.{k}": v for k, v in record.get("workflow_experiment", {}).items()}
    if "training_features" in metadata:
        groups = _selected_groups(metadata)
        value = json.dumps(groups, ensure_ascii=False, separators=(",", ":"))
        # 긴 사용자 피처 목록은 원본 manifest와 Study 설정에서 조회한다.
        tags["moduta.training_features"] = (
            value if len(value) <= 4000 else f"selected:{len(groups)}"
        )
    elif record:
        tags["moduta.training_features"] = "all"
    return tags


def study_inputs(report: dict) -> dict:
    """전체 열을 사용했던 기존 Study의 공유 체크섬을 그대로 유지한다."""
    from ai_backend.features.target_bundle import policy_for
    from ai_backend.training.seoul_weight import saved_weight, weight_metadata

    result = experiment_metadata(report.get("workflow_experiment"))
    result.update(weight_metadata(saved_weight(report)))
    if policy_for(report):
        result.update({k: report[k] for k in ("selected_policy", "target_policy",
            "target_policy_version", "zero_rule", "estimated_weight") if k in report})
    if "training_features" in report:
        groups = _selected_groups(report)
        columns = report.get("feature_columns")
        if (
            not isinstance(columns, list)
            or not columns
            or not all(isinstance(c, str) and c for c in columns)
            or len(columns) != len(set(columns))
        ):
            raise ValueError("Study의 학습 피처 열 기록이 올바르지 않습니다.")
        result.update(training_features=list(groups), feature_columns=list(columns))
    return result
