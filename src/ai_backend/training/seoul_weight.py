"""서울 T02의 학습 전용 표본 가중치. 대전 A·B·C 정책과 별도로 관리한다."""

from ai_backend.training.build_targets import ESTIMATED_TARGET_BASIS

WEIGHTS = tuple(i / 10 for i in range(1, 11))


def checked_weight(value: object, *, estimated: bool) -> float:
    if type(value) not in (int, float) or value not in WEIGHTS:
        raise ValueError("서울 추정 0건 가중치는 0.1~1.0에서 0.1 단위로 선택하세요.")
    if not estimated and value != 1:
        raise ValueError("추정 0건 가중치는 서울 T02 학습에서만 변경할 수 있습니다.")
    return float(value)


def saved_weight(info: dict) -> float:
    """이전 서울 실행은 동일 가중치였다. 대전의 estimated_weight는 별도 정책이다."""
    if info.get("region") == "daejeon":
        return 1.0
    return checked_weight(
        info.get("estimated_weight", 1.0),
        estimated=info.get("target_basis") == ESTIMATED_TARGET_BASIS,
    )


def weight_metadata(weight: float) -> dict:
    # 기본값은 기존 모델·Study의 재개 키 및 공유 체크섬을 유지한다.
    return {"estimated_weight": weight} if weight != 1.0 else {}


def weight_label(info: dict) -> str:
    if info.get("target_basis") != ESTIMATED_TARGET_BASIS:
        return ""
    return f" · 추정 0건 학습 가중치 {saved_weight(info):.1f}"
