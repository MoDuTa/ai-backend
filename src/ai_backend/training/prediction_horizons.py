"""모델 C에서 예측할 마지막 시각과 구간별 대여·반납 모델의 순서를 정의한다."""

from dataclasses import dataclass

from ai_backend.core.paths import SEOUL, RegionPaths

# 기준 시각부터의 분 단위 오프셋. 각 구간은 시작을 포함하고 끝은 제외한다.
PREDICTION_INTERVALS = ((0, 30), (30, 60), (60, 120))
SUPPORTED_HORIZONS = tuple(end for _, end in PREDICTION_INTERVALS)
_DIRECTIONS = (("rental", "대여"), ("return", "반납"))


@dataclass(frozen=True)
class PredictionHorizon:
    """예측 구간별로 대여와 반납을 각각 학습한다."""

    max_minutes: int = 60

    def __post_init__(self) -> None:
        if (
            type(self.max_minutes) is not int
            or self.max_minutes not in SUPPORTED_HORIZONS
        ):
            raise ValueError(
                f"최대 예측 시간은 {SUPPORTED_HORIZONS} 중 하나여야 합니다(분)."
            )

    @property
    def storage_key(self) -> str:
        # 기존 8개 모델용 120분 데이터가 6개 모델용으로 선택되지 않도록 분리한다.
        return "120m-v2" if self.max_minutes == 120 else f"{self.max_minutes}m"

    @property
    def dataset_folder(self) -> str | None:
        return None if self.max_minutes == 60 else f"horizon-{self.storage_key}"

    @property
    def model_parts(self) -> tuple[str, ...]:
        """구버전 카탈로그가 확장 모델을 기본 4개 모델로 오인하지 않도록 분리한다."""
        return ("models", self.dataset_folder) if self.dataset_folder else ("models",)

    def model_root(self, drive, region=SEOUL):
        return self.dataset_root(RegionPaths(drive, region).models)

    def dataset_root(self, root):
        """기본 학습셋은 기존 폴더를 유지하고 확장 학습셋만 별도로 둔다."""
        return root / self.dataset_folder if self.dataset_folder else root

    @property
    def intervals(self) -> tuple[tuple[int, int], ...]:
        return tuple(
            pair for pair in PREDICTION_INTERVALS if pair[1] <= self.max_minutes
        )

    @property
    def model_labels(self) -> dict[str, str]:
        return {
            f"{direction}_{start}_{end}": f"{start}~{end}분 {label}"
            for start, end in self.intervals
            for direction, label in _DIRECTIONS
        }

    @property
    def targets(self) -> tuple[str, ...]:
        return tuple(self.model_labels)

    @property
    def target_end_minutes(self) -> dict[str, int]:
        """정답 열별로 예측 시각에서 해당 구간 끝까지의 시간을 분으로 나타낸다."""
        return {
            f"target_{direction}_{start}_{end}": end
            for start, end in self.intervals
            for direction, _ in _DIRECTIONS
        }

    @property
    def target_columns(self) -> tuple[str, ...]:
        return tuple(self.target_end_minutes)

    @property
    def next_month_minutes(self) -> int:
        """월말 23:50부터 마지막 구간 끝까지 필요한 다음 달의 분 수."""
        return self.max_minutes - 10

    @property
    def flow_metrics(self):
        return (
            *self.targets,
            *(
                f"{direction}_0_{end}"
                for _, end in self.intervals[1:]
                for direction in ("rental", "return")
            ),
        )

    @property
    def inventory_minutes(self):
        return tuple(end for _, end in self.intervals if end % 60 == 0)

    @property
    def metric_keys(self):
        return (
            *self.flow_metrics,
            *(f"inventory_{minutes}" for minutes in self.inventory_minutes),
        )

    @property
    def mean_metric(self) -> str:
        """기존 60분 MLflow 지표명은 유지하고 다른 구성은 실제 모델 수를 표시한다."""
        return {2: "two_target_mean", 4: "four_target_mean", 6: "six_target_mean"}[
            self.model_count
        ]

    @property
    def model_count(self) -> int:
        return len(self.targets)


# 기존 월별 학습셋과 모델은 최대 60분을 기준으로 저장되어 있다.
DEFAULT_HORIZON = PredictionHorizon()
