"""Describe the training inputs that must match to attribute a holdout gain to tuning."""

import re

from ai_backend.features.dataset_catalog import MONTH_PATTERN
from ai_backend.training.model_c_data import TARGET_BASIS_LABELS
from ai_backend.training.prediction_horizons import PredictionHorizon
from ai_backend.training.seoul_weight import saved_weight, weight_metadata
from ai_backend.training.training_settings import MODEL_ALGORITHMS


def has_trial_reference(origin: object) -> bool:
    return (
        isinstance(origin, dict)
        and isinstance(origin.get("study_id"), str)
        and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", origin["study_id"])
        is not None
        and isinstance(origin.get("study_uuid"), str)
        and re.fullmatch(r"[a-f0-9]{32}", origin["study_uuid"]) is not None
        and type(origin.get("trial_number")) is int
        and origin["trial_number"] >= 0
    )


def comparison_model(manifest: dict) -> dict | None:
    """Capture the evaluated model's source and versioned training split in its report."""
    algorithm = manifest.get("algorithm")
    settings = manifest.get("training_settings")
    if (
        algorithm not in MODEL_ALGORITHMS
        or not isinstance(settings, dict)
        or not settings
    ):
        return None
    origin = manifest.get("tuning_origin")
    if origin is None:
        # Defaults such as thread count depend on the PC that trained the model.
        if manifest.get("tuning_validation_months") or settings != manifest.get(
            "default_training_settings"
        ):
            return None
        role = "default"
    elif has_trial_reference(origin):
        role = "tuned"
    else:
        return None

    profile = manifest.get("profile")
    training = manifest.get("training_months")
    validation = manifest.get("validation_months")
    if not all(
        isinstance(months, list)
        and months
        and all(isinstance(m, str) and MONTH_PATTERN.fullmatch(m) for m in months)
        and len(months) == len(set(months))
        for months in (training, validation)
    ) or max(training) >= min(validation):
        return None

    expected = {
        (kind, f"{profile}/{month}")
        for kind, months in (("training", training), ("validation", validation))
        for month in months
    }
    references = manifest.get("datasets")
    if not isinstance(references, list) or len(references) != len(expected):
        return None
    datasets = {"training": {}, "validation": {}}
    for item in references:
        if not isinstance(item, dict):
            return None
        kind, name, digest = item.get("context"), item.get("name"), item.get("sha256")
        if (
            not isinstance(kind, str)
            or not isinstance(name, str)
            or (kind, name) not in expected
        ):
            return None
        if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
            return None
        expected.remove((kind, name))
        datasets[kind][name] = digest
    version = manifest.get(f"{algorithm}_version")
    horizon = PredictionHorizon(manifest.get("max_minutes", 60))
    rows = manifest.get("training_rows")
    columns = manifest.get("feature_columns")
    if (
        not isinstance(version, str)
        or not version
        or manifest.get("target_basis") not in TARGET_BASIS_LABELS
        or not isinstance(columns, list)
        or not columns
        or not isinstance(rows, dict)
        or any(type(rows.get(t)) is not int or rows[t] < 1 for t in horizon.targets)
    ):
        return None
    result = {
        "role": role,
        "conditions": {
            "algorithm": algorithm,
            "library_version": version,
            "region": manifest.get("region"),
            "profile": profile,
            "target_basis": manifest["target_basis"],
            **weight_metadata(saved_weight(manifest)),
            "feature_columns": columns,
            "training_rows": rows,
            "datasets": datasets,
        },
    }
    if role == "tuned":
        result["study_id"] = origin["study_id"]
        result["study_uuid"] = origin["study_uuid"]
        result["trial_number"] = origin["trial_number"]
    return result
