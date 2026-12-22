"""모델 C의 예측을 쓰는 정책 학습·검증·최종 시험의 월 경계."""

from datetime import date


def check_model_period(model, first_day: date, purpose: str, *, independent=False):
    training = model.get("training_months") or ()
    selected = set(model.get("validation_months") or ()).union(
        model.get("tuning_months") or ()
    )
    if not training or (independent and not selected):
        raise ValueError(
            f"{purpose}에는 모델 C 학습 및 검증·튜닝 월 기록이 필요합니다."
        )
    months = set(training) | selected
    for month in months:
        if date.fromisoformat(f"{month}-01").isoformat()[:7] != month:
            raise ValueError("모델 C 월 기록은 YYYY-MM 형식이어야 합니다.")
    if first_day.isoformat()[:7] <= max(months):
        raise ValueError(
            f"{purpose}은 모델 C 학습·검증·튜닝에 이미 사용한 마지막 월({max(months)}) 이후여야 합니다."
        )
