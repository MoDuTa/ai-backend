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
