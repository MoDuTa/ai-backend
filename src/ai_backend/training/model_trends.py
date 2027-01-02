"""Project saved training validations onto a timeline, without reopening any artifacts."""

import json
import math
import re
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256

from ai_backend.features.regions import DAEJEON, SEOUL
from ai_backend.training import daejeon_policy
from ai_backend.training.build_targets import (
    CONFIRMED_TARGET_BASIS,
    ESTIMATED_TARGET_BASIS,
    RECORDED_TARGET_BASIS,
)
from ai_backend.training.evaluation_context import FLOW_SCORING_VERSION
from ai_backend.training.model_catalog import ModelRun


@dataclass(frozen=True)
class Point:
    model: ModelRun
    created: datetime
    score: float
    samples: int
    policy: str
    cohort: str | None
    baseline: float | None


def improvement(score: float, reference: float | None) -> float | None:
    if not reference:
        return None
    return (reference - score) / reference * 100


def _policy(model: ModelRun, basis: str | None) -> str | None:
    if model.region == DAEJEON:
        return next((k for k, v in daejeon_policy.BASES.items() if v == basis), None)
    if basis == ESTIMATED_TARGET_BASIS:
        return f"T02 × {model.manifest.get('estimated_weight', 1.0):.1f}"
    if basis == RECORDED_TARGET_BASIS:
        return "T01 기록"
    if basis == CONFIRMED_TARGET_BASIS:
        return "T01 확인"
    return None


def _pair(row: dict, key: str) -> tuple[dict, dict]:
    if key.startswith("inventory_"):
        return row.get("model_c", {}), row.get("persistence", {})
    methods = row.get(key, {}).get("methods", {})
    return methods.get("model", {}), methods.get("historical_mean", {})


def _valid(value: object) -> bool:
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def _cohort(model, report, policy, key, comparison, metric, samples, paired):
    # saved_report has already checked comparison_context against the on-disk manifest.
    context = report.get("comparison_context") or {}
    datasets = context.get("datasets", {})
    monthly = report.get("monthly", {})
    if (
        not policy
        or report.get("selection_unavailable_reason")
        or report.get("period_issue")
        or context.get("scoring_version") != FLOW_SCORING_VERSION
        or context.get("evaluation_kind") != "training_validation"
        or context.get("region") != model.region
        or context.get("profile") != model.profile
        or context.get("target_basis") != report.get("target_basis")
        or not monthly
        or not isinstance(datasets, dict)
        or monthly.keys() != datasets.keys()
        or set(model.validation_months) != monthly.keys()
        or any(not re.fullmatch("[0-9a-f]{64}", str(v)) for v in datasets.values())
    ):
        return None
    # Inventory is external to the feature files. Require complete monthly
    # stock coverage metadata and the same persistence benchmark as well.
    stock = key.startswith("inventory_")
    demand_inputs = None
    if paired and not stock:
        version, inputs = comparison.get("version"), comparison.get("inputs")
        # read_report retains these fields only when every month's provenance is valid.
        if not version or not inputs:
            return None
        demand_inputs = [version, inputs]
    counts = []
    if paired or stock:
        if (
            comparison.get("failures")
            or comparison.get("notes")
            or comparison.get("monthly", {}).keys() != monthly.keys()
        ):
            return None
        _, rule = _pair(comparison["overall"], key)
        if not _valid(rule.get(metric)):
            return None
        # Parallel aggregation can differ in the last floating-point digits.
        # Only the grouping key is rounded, never the score or the improvement.
        counts.append(round(rule[metric], 10))
    if stock:
        overall = comparison["overall"]
        if (
            overall.get("observed_samples")
            != report["overall"].get(key, {}).get("samples")
            or overall.get("candidate_samples") is None
            or any(
                row.get("candidate_samples") is None
                for row in comparison["monthly"].values()
            )
            or sum(row["candidate_samples"] for row in comparison["monthly"].values())
            != overall["candidate_samples"]
        ):
            return None
    total = 0
    for month in sorted(monthly):
        raw = monthly[month].get(key, {})
        count = raw.get("samples")
        signature = [count, raw.get("candidate_samples")]
        if paired or stock:
            row = comparison.get("monthly", {}).get(month, {})
            prediction, rule = _pair(row, key)
            n = prediction.get("samples")
            if not n or n != rule.get("samples") or not _valid(rule.get(metric)):
                return None
            if stock:
                basis = row.get("sample_basis") or {}
                version = basis.get("version")
                digest = basis.get("common_sha256" if paired else "observed_sha256")
                if row.get("observed_samples") != count or not version or not digest:
                    return None
                signature.extend(
                    [
                        row.get("candidate_samples"),
                        row["observed_samples"],
                        version,
                        digest,
                    ]
                )
            signature.extend([n, round(rule[metric], 10)])
            if paired:
                count = n
        if not isinstance(count, int):
            return None
        counts.append(signature)
        total += count
    if total != samples:
        return None
    conditions = [context, policy, model.horizon.max_minutes, paired, counts]
    if demand_inputs is not None:
        conditions.append(demand_inputs)
    return sha256(json.dumps(conditions, sort_keys=True).encode()).hexdigest()


def timeline(
    records: list[tuple[ModelRun, dict]],
    region: str,
    flow: str,
    minutes: int,
    metric: str,
    *,
    paired: bool = False,
) -> list[Point]:
    """Use cumulative scores directly. Paired baselines have their own denominator."""
    stock = flow == "inventory"
    if stock and (region != SEOUL or minutes not in (60, 120)):
        return []
    key = f"inventory_{minutes}" if stock else f"{flow}_0_{minutes}"
    comparison_key = (
        ("inventory_comparison_120" if minutes == 120 else "inventory_comparison")
        if stock
        else "demand_comparison"
    )
    points = []
    for model, report in records:
        if (
            not model.created
            or model.region != region
            or report.get("region", region) != region
            or report.get("evaluation_kind", "training_validation")
            != "training_validation"
            or model.horizon.max_minutes < minutes
            or report.get("max_minutes", 60) != model.horizon.max_minutes
        ):
            continue
        comparison = report.get(comparison_key, {})
        baseline = None
        if paired:
            scores, rule = _pair(comparison.get("overall", {}), key)
            baseline = rule.get(metric)
            if not _valid(baseline) or rule.get("samples") != scores.get("samples"):
                continue
        else:
            scores = report.get("overall", {}).get(key, {})
        samples, score = scores.get("samples"), scores.get(metric)
        if not samples or not _valid(score):
            continue
        policy = _policy(model, report.get("target_basis"))
        cohort = _cohort(
            model, report, policy, key, comparison, metric, samples, paired
        )
        points.append(
            Point(
                model,
                model.created.replace(tzinfo=None),
                score,
                samples,
                policy or "정책 미확인",
                cohort,
                baseline,
            )
        )
    return sorted(points, key=lambda p: (p.created, p.model.version, p.model.folder))
