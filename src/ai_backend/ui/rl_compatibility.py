"""지도학습 화면과 강화학습 목록에서 같은 지역·예측 시간·입력 열을 대조한다."""

from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta

from ai_backend.features.custom_features import CUSTOM_KEY
from ai_backend.features.regions import SEOUL
from ai_backend.features.registry import RL_SUPPLY
from ai_backend.rebalancing.evaluation.feature_supply import (
    column_sources,
    unsupported_columns,
)
from ai_backend.training.feature_selection import SEOUL_WEATHER


def supply_summary(roles, unit):
    counts = Counter(roles)
    return " · ".join(
        f"{label} {counts[key]}{unit}"
        for key, label in (
            ("static", "월별 고정"),
            ("dynamic", "모의 실적"),
            ("external", "외부 자료"),
        )
        if counts[key]
    )


@dataclass(frozen=True)
class Compatibility:
    minutes: int
    unsupported: tuple[str, ...]
    summary: str = ""

    @property
    def compatible(self):
        return self.minutes == 120 and not self.unsupported

    @property
    def label(self):
        return "강화학습 후보" if self.compatible else "강화학습 미지원"

    def describe(self, *, groups=False):
        if self.compatible:
            return f"{self.label} · {self.summary or '월별 입력 확인 필요'}"
        reasons = []
        if self.minutes != 120:
            reasons.append(f"{self.minutes}분 선택 · 120분 필요")
        if self.unsupported:
            kind = "피처" if groups else "입력 열"
            reasons.append(f"미지원 {kind} · " + ", ".join(self.unsupported))
        return (
            ("강화학습 연계 불가" if groups else self.label)
            + " · "
            + " / ".join(reasons)
        )


def supply_role(region, key):
    roles = RL_SUPPLY[region]
    if region == SEOUL and key in SEOUL_WEATHER:
        # 강수량·강수형태처럼 원본 묶음이 여러 개면 모두 같은 공급 방식을 지원해야 한다.
        sources = {roles.get(source) for source in SEOUL_WEATHER[key]}
        return sources.pop() if len(sources) == 1 else None
    return roles.get(key)


def incompatible(region, groups):
    return tuple(
        key
        for key in groups
        if supply_role(region, key) is None and not CUSTOM_KEY.fullmatch(key)
    )


def preview(region, minutes, groups, last_month, labels):
    if groups is None and minutes == 120:
        return "강화학습 연계 미확인 · 모델 저장 후 실제 입력 열을 확인하세요."
    blocked = incompatible(region, groups or ())
    check = Compatibility(minutes, tuple(labels.get(k, k) for k in blocked))
    if not check.compatible:
        return check.describe(groups=True)
    first = next_month([last_month])
    period = f"기간상 첫 후보 {first}" if first else "사용 월 확인 필요"
    summary = supply_summary(
        (supply_role(region, k) or "external" for k in groups), "묶음"
    )
    note = (
        " · 사용자 외부 자료 등록 확인 필요"
        if any(CUSTOM_KEY.fullmatch(k) for k in groups)
        else ""
    )
    return f"강화학습 후보 · {summary or '필수 입력만'} · {period} · 실행 전 월별 자료 확인{note}"


def saved_model(item):
    # V3 학습셋에는 선택하지 않은 열도 남는다. 실제 학습에 사용한 열만 검사한다.
    unsupported = unsupported_columns(item.region, item.columns)
    sources = column_sources(item.region)
    summary = supply_summary(
        (sources.get(col, "external") for col in item.columns), "열"
    )
    if any(col.startswith("custom_") for col in item.columns):
        summary += " · 사용자 외부 자료 등록 확인 필요"
    return Compatibility(item.horizon.max_minutes, tuple(sorted(unsupported)), summary)


def next_month(months):
    """기간상 가장 이른 후보만 계산한다. 실제 자료와 판본은 실행 시 확인한다."""
    if not months:
        return None
    try:
        last = max(date.fromisoformat(m + "-01") for m in months)
        return (last.replace(day=28) + timedelta(days=4)).isoformat()[:7]
    except (ValueError, TypeError, OverflowError):
        return None


def model_period(item):
    try:
        months = (
            *item.training_months,
            *item.validation_months,
            *item.tuning_validation_months,
            *item.manifest.get("refit_months", ()),
            *item.manifest.get("feature_selection_months", ()),
        )
    except (KeyError, TypeError, ValueError):
        return None
    if not item.training_months or not (
        item.validation_months or item.tuning_validation_months
    ):
        return None
    return next_month(months)


def excluded_models(models_dir, drive, region):
    """사용자가 사유를 요청했을 때만 조회한다. 손상된 파일은 미지원과 구분한다."""
    from ai_backend.training.model_catalog import list_model_runs, model_labels

    rows, unreadable = list_model_runs(models_dir, drive, region=region)
    labels = model_labels(rows)
    reasons = [
        (labels[item.identity], check.describe())
        for item in rows
        if not (check := saved_model(item)).compatible
    ]
    return reasons, unreadable
