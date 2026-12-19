"""타슈 정답 생성과 학습이 공유하는 월별 분할 기준. 종료일은 포함하지 않는다."""

from datetime import date

SPLIT_END = {
    "train": date(2025, 7, 1),
    "validation": date(2026, 1, 1),
    "test": date(2026, 7, 1),
    "reserve": date.max,
}


def split(month: str) -> str:
    first = date.fromisoformat(f"{month}-01")
    return next(name for name, end in SPLIT_END.items() if first < end)


def check_training_periods(
    training: tuple[str, ...], validation: tuple[str, ...]
) -> None:
    for month in training:
        if split(month) != "train":
            raise ValueError(
                f"대전 학습은 2025-06까지의 월만 사용할 수 있습니다. {month}"
            )
    for month in validation:
        if split(month) != "validation":
            raise ValueError(
                f"대전 검증·튜닝은 2025-07부터 2025-12까지만 사용할 수 있습니다. {month}"
            )
