"""LightGBM 타깃 하나의 종료 판정과 완료된 학습 묶음의 반복 기록."""

from dataclasses import dataclass
from math import inf, isfinite


@dataclass(frozen=True)
class EarlyStoppingSpec:
    min_rounds: int = 50
    patience: int = 30
    min_delta: float = 0.0

    def __post_init__(self):
        if any(type(n) is not int or n < 1 for n in (self.min_rounds, self.patience)):
            raise ValueError("최소 반복 수와 연속 미개선 횟수는 양의 정수여야 합니다.")
        if (
            type(self.min_delta) not in (int, float)
            or not isfinite(self.min_delta)
            or self.min_delta < 0
        ):
            raise ValueError("최소 개선 폭은 0 이상의 유한한 값이어야 합니다.")


@dataclass
class EarlyStopping:
    """타깃마다 새로 만든다. 최소 반복 전의 개선과 미개선도 모두 센다."""

    spec: EarlyStoppingSpec
    executed: int = 0
    best_round: int = 0
    best_score: float = inf

    def observe(self, iteration: int, score: float) -> bool:
        if iteration != self.executed + 1 or not isfinite(score) or score < 0:
            raise ValueError("검증 반복 순서 또는 중간 점수가 올바르지 않습니다.")
        self.executed = iteration
        if score < self.best_score - self.spec.min_delta:
            self.best_score = score
            self.best_round = iteration
        return (
            iteration >= self.spec.min_rounds
            and iteration - self.best_round >= self.spec.patience
        )


@dataclass(frozen=True)
class RoundSummary:
    """전체 타깃의 학습이 끝난 경우에만 전달한다. 전체 검증 성공 여부는 별도다."""

    executed_rounds_by_target: dict[str, int]
    best_rounds_by_target: dict[str, int]

    def validate(self, targets: tuple[str, ...], rounds: int) -> None:
        executed, best = self.executed_rounds_by_target, self.best_rounds_by_target
        if (
            not isinstance(executed, dict)
            or not isinstance(best, dict)
            or type(rounds) is not int
            or executed.keys() != set(targets)
            or best.keys() != set(targets)
        ):
            raise ValueError("반복 기록과 학습 타깃이 다릅니다.")
        for target in targets:
            if (
                type(best[target]) is not int
                or type(executed[target]) is not int
                or not 1 <= best[target] <= executed[target] <= rounds
            ):
                raise ValueError(f"{target} 최적 반복 수와 실행 횟수를 확인하세요.")


ROUND_FIELDS = ("executed_rounds_by_target", "best_rounds_by_target")


def trial_rounds(record: dict, targets: tuple[str, ...], enabled: bool) -> dict:
    """Only a completed candidate can supply refit rounds."""
    if not enabled:
        if any(k in record for k in ROUND_FIELDS):
            raise ValueError("조기 종료를 사용하지 않은 Trial에 반복 기록이 있습니다.")
        return {}
    summary = RoundSummary(*(record.get(k) for k in ROUND_FIELDS))
    summary.validate(targets, record["training_settings"].get("rounds"))
    return {k: dict(record[k]) for k in ROUND_FIELDS}
