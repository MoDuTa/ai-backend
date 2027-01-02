"""대전 운영일의 계절별 대여 가능 시각."""

from datetime import datetime, timedelta


def rental_allowed(at: datetime) -> bool:
    """대여 요청·제안의 달력이다. 반납과 운영일의 판단 횟수는 줄이지 않는다."""
    if at.utcoffset() != timedelta(hours=9):
        raise ValueError("타슈 영업 달력은 KST 기준입니다.")
    return not (at.month in (12, 1, 2) and at.hour < 5)
