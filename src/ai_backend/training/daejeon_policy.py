"""대전 모델 C 정답 정책. A는 기존 기록 기반 학습셋과 호환한다."""

from ai_backend.training.build_targets import RECORDED_TARGET_BASIS

ESTIMATED = "daejeon_v4_zero_v1"
WEIGHTED = "daejeon_v4_zero_weight_0.5_v1"
BASES = {"A": RECORDED_TARGET_BASIS, "B": ESTIMATED, "C": WEIGHTED}
LABELS = {
    ESTIMATED: "대전 B · 기록과 V4 추정 0건 포함",
    WEIGHTED: "대전 C · V4 추정 0건 포함 구간의 학습 가중치 0.5",
}
WEIGHT = 0.5
HALVES = ("0_30", "30_60")
TARGET_WINDOWS = (*HALVES, "60_120")
LONG_TARGETS = ("target_rental_60_120", "target_return_60_120")
ZERO_RULE = "daejeon_v4_month_end_v1"
TITLES = {
    "A": "A · 기록만 사용",
    "B": "B · 추정 0건 포함",
    "C": f"C · 추정 구간 학습 가중치 {WEIGHT}",
}


def metadata(basis: str) -> dict:
    """검증한 기준에서 실행·모델·평가에 보존할 정책 설정을 복원한다."""
    for policy, value in BASES.items():
        if basis == value:
            result = {"target_policy": policy, "target_policy_version": "v1"}
            if policy != "A":
                result.update(
                    zero_rule=ZERO_RULE,
                    estimated_weight=WEIGHT if policy == "C" else 1.0,
                )
            return result
    raise ValueError("대전은 기록 기반 A 또는 V4 기반 B·C 정답이 필요합니다.")


def label(basis: str | None) -> str:
    if basis not in BASES.values():
        return "정답 정책 미기록"
    policy = metadata(basis)["target_policy"]
    rule = "" if policy == "A" else " · V4"
    return f"{TITLES[policy]}{rule} · v1"
