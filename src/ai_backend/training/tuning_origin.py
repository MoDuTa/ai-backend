"""Portable provenance for a final four-model refit from one ranked Optuna trial."""

import json
import re
from copy import deepcopy
from hashlib import sha256
from math import isfinite

from ai_backend.features import local_data
from ai_backend.training.experiment_metadata import study_inputs
from ai_backend.training.lightgbm_early_stopping import trial_rounds
from ai_backend.training.model_c_data import parse_months
from ai_backend.training.model_c_metrics import target_average
from ai_backend.training.prediction_horizons import PredictionHorizon
from ai_backend.training.tuning_options import saved_tuning_options

# These are the same Study and Trial identifiers used for the tuning runs in MLflow.
STUDY_ID = "moduta.study_id"
STUDY_UUID = "moduta.study_uuid"
TRIAL_NUMBER = "moduta.trial_number"


def tuning_validation_periods(months: list, origin: dict | None) -> tuple[str, ...]:
    """Preserve every recorded month that informed the choice of settings."""
    recorded = parse_months(months)
    if isinstance(origin, dict):
        # Older exact refits recorded the Study's months inside tuning_origin.
        study_months = parse_months(origin.get("validation_months", []))
        return tuple(sorted(set(recorded).union(study_months)))
    return recorded


def trial_origin(report: dict, number: int) -> dict:
    """Capture the exact ranked candidate, including the data and settings it evaluated."""
    try:
        if type(number) is not int or number < 0:
            raise ValueError
        [trial] = [t for t in report["trials"] if t["number"] == number]
        [rank] = [row for row in report["ranking"] if row["trial"] == number]
        metric = report["selection_metric"]
        score = rank["score"]
        if (
            trial["state"] != "COMPLETE"
            or type(score) not in (int, float)
            or not isfinite(score)
            or score != trial["score"]
            or score
            != target_average(
                trial["validation"]["overall"],
                metric,
                PredictionHorizon(report.get("max_minutes", 60)),
            )
            or not re.fullmatch(r"[a-f0-9]{32}", report["study_uuid"])
        ):
            raise ValueError
        origin = {
            key: deepcopy(report[key])
            for key in (
                "study_id",
                "study_uuid",
                "region",
                "profile",
                "algorithm",
                "selection_metric",
                "scoring_version",
                "target_basis",
                "training_months",
                "validation_months",
                "datasets",
            )
        }
        origin.update(study_inputs(report))
        options = saved_tuning_options(report)
        origin.update(trial_rounds(
            trial, PredictionHorizon(report.get("max_minutes", 60)).targets,
            options.early_stopping is not None,
        ))
        if options.monitor:
            origin["monitor_metadata"] = deepcopy(report["monitor_metadata"])
        if options.version == 2:
            origin["tuning_options"] = options.to_dict()
        # Complete snapshots validate all trials when computing their digest below.
        if report.get("status") != "COMPLETE" and (
            options.version == 2 or "search_space" in report
        ):
            space = options.space(report["algorithm"], report["search_space"])
            space.validate_trial(trial.get("params"), trial["training_settings"])
        if "max_minutes" in report:
            origin["max_minutes"] = report["max_minutes"]
        if "target_boundaries" in report:
            origin["target_boundaries"] = deepcopy(report["target_boundaries"])
        origin.update(
            trial_number=number,
            score=score,
            training_settings=deepcopy(trial["training_settings"]),
        )
    except (KeyError, ValueError, TypeError, OverflowError) as exc:
        raise ValueError(
            "원본 Study에서 검증이 완료된 추천 Trial을 확인할 수 없습니다."
        ) from exc
    if report.get("local_only") or local_data.local_profile(report.get("profile", "")):
        origin["local_only"] = True
    if report.get("status") == "COMPLETE":
        # Local and shared copies of the same finished snapshot use the same digest.
        from ai_backend.training.study_sharing import study_snapshot_digest

        origin["share_digest"] = study_snapshot_digest(report)
        if report.get("share_digest", origin["share_digest"]) != origin["share_digest"]:
            raise ValueError("원본 Study의 공유 체크섬이 일치하지 않습니다.")
    return origin


def refit_digest(payload: dict) -> str:
    """Detect edits to a clipboard recommendation, including features and target policy."""
    return sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def origin_tags(origin: dict) -> dict[str, str]:
    tags = {
        STUDY_ID: origin["study_id"],
        STUDY_UUID: origin["study_uuid"],
        TRIAL_NUMBER: str(origin["trial_number"]),
    }
    if "share_digest" in origin:
        tags["moduta.study_snapshot_sha256"] = origin["share_digest"]
    return tags
