"""전체 코드 해시만 남은 체크포인트는 확인한 이전 판본과 학습 코드 조합만 허용한다."""

import re

# 이 파일은 검증용 대응표를 포함하므로 자기 참조를 피하려고 학습 해시에서 제외한다.
# 배포 전 두 기준 커밋의 학습 동작과 회귀 검증을 대조한 뒤 대상 해시를 고정한다.
LEGACY_TRAINING_HASHES: dict[str, str] = {}


def normalize_resume_code(previous, current):
    """전체 해시는 기록에 보존한다. 비교용 사본에서만 평가 코드 차이를 허용한다."""
    old = previous.get("code_sha256")
    new = current.get("code_sha256")
    expected = current.get("training_sha256")
    if not all(
        isinstance(h, str) and re.fullmatch("[a-f0-9]{64}", h)
        for h in (old, new, expected)
    ):
        raise ValueError("학습을 재개할 코드 해시 근거가 없습니다.")
    if "training_sha256" not in previous:
        if old == new or LEGACY_TRAINING_HASHES.get(old) == expected:
            previous["training_sha256"] = expected
        else:
            raise ValueError(
                "재개 조건이 다릅니다: code_sha256 · 학습 코드 호환 근거가 없는 구판입니다."
            )
    if previous["training_sha256"] != expected:
        raise ValueError(
            "재개 조건이 다릅니다: training_sha256 · 학습 코드가 변경되었습니다."
        )
    previous["code_sha256"] = new
