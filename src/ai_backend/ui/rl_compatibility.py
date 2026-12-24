"""지도학습 화면과 강화학습 목록에서 같은 지역·예측 시간·입력 열을 대조한다."""

from dataclasses import dataclass
from datetime import date, timedelta

from ai_backend.features.registry import GROUP_OUTPUT_COLUMNS


def predictor_columns(region):
    # 고정 예측기와 동적 추론을 지원하는 판본에 각각 등록된 열을 사용한다.
    from ai_backend.rebalancing.evaluation import supervised

    columns = getattr(supervised, "supported_columns", supervised.fixed_columns)
    return columns(region)


@dataclass(frozen=True)
class Compatibility:
    minutes: int
    unsupported: tuple[str, ...]

    @property
    def compatible(self):
        return self.minutes == 120 and not self.unsupported

    @property
    def label(self):
        return "강화학습 호환" if self.compatible else "강화학습 미지원"

    def describe(self, *, groups=False):
        reasons = []
        if self.minutes != 120:
            reasons.append(f"{self.minutes}분 선택 · 120분 필요")
        if self.unsupported:
            kind = "피처" if groups else "입력 열"
            reasons.append(f"미지원 {kind} · " + ", ".join(self.unsupported))
        return ("강화학습 연계 불가" if groups and reasons else self.label) + (
            " · " + " / ".join(reasons) if reasons else " · 120분 및 입력 피처 기준"
        )


def incompatible(region, groups):
    """기본 식별자·시각과 정답은 선택 묶음에 포함되지 않는다.

    사용자 정의 열은 묶음 ID로 시작하며 예측기에 등록되어 있지 않다.
    """
    allowed = predictor_columns(region)
    return tuple(
        key
        for key in groups
        if not GROUP_OUTPUT_COLUMNS.get(key)
        or not set(GROUP_OUTPUT_COLUMNS[key]).issubset(allowed)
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
    return f"강화학습 피처 호환 · {period} · 월별 입력과 운영 API 별도 확인"


def saved_model(item):
    # V3 학습셋에는 선택하지 않은 열도 남는다. 실제 학습에 사용한 열만 검사한다.
    unsupported = set(item.columns) - predictor_columns(item.region)
    return Compatibility(item.horizon.max_minutes, tuple(sorted(unsupported)))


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
