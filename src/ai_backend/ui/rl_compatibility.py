"""학습 시작 전 정책 시뮬레이션의 입력 제약을 안내한다."""

from ai_backend.features.registry import GROUP_OUTPUT_COLUMNS


def incompatible(region, groups):
    # 모델 후보를 실제로 거르는 규칙을 그대로 사용한다. 사용자 정의 열은 고정 허용 목록 밖이다.
    from ai_backend.rebalancing.evaluation.supervised import fixed_columns

    allowed = fixed_columns(region)
    return tuple(
        key for key in groups
        if not GROUP_OUTPUT_COLUMNS.get(key)
        or set(GROUP_OUTPUT_COLUMNS[key]) - allowed
    )


def preview(region, minutes, groups, last_month, labels):
    if minutes != 120:
        return "강화학습 연계 불가 · 최대 예측 시간 120분이 필요합니다."
    if groups is None:
        return "강화학습 연계 미확인 · 모델 저장 후 실제 입력 열을 확인하세요."
    blocked = incompatible(region, groups)
    if blocked:
        return "강화학습 연계 불가 · 제외할 피처 " + ", ".join(
            labels.get(k, k) for k in blocked
        )
    year, month = map(int, last_month.split("-"))
    start = f"{year + (month == 12):04d}-{month % 12 + 1:02d}"
    return f"강화학습 피처 호환 · 정책 학습은 {start}부터 · 해당 월 입력 별도 확인"
