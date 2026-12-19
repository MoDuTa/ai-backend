"""학습 탭, CLI와 Prefect에서 같은 지역의 입력과 Study를 선택한다."""

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from ai_backend.features.daejeon_periods import check_training_periods
from ai_backend.features.dataset_catalog import output_profiles
from ai_backend.features.regions import DAEJEON, SEOUL, artifact_region, training_region
from ai_backend.training.model_c_data import validation_months
from ai_backend.training.model_c_preparation import model_dataset_dir
from ai_backend.training.study_sharing import read_shared_study
from ai_backend.training.tuning_storage import load_local_study

if TYPE_CHECKING:
    from ai_backend.training.train_model_c import Selection


@dataclass(frozen=True)
class TuningContext:
    """지역은 탐색 중 바뀌지 않는다. 기존 서울 요청은 지역 생략을 허용한다."""

    region: str = SEOUL

    def __post_init__(self):
        training_region(self.region)

    def inputs(self, root: Path, selection: "Selection"):
        training = tuple(sorted(set(selection.training)))
        root = model_dataset_dir(root, self.region, None, None)
        sources = output_profiles(root, region=self.region).get(selection.profile, {})
        validation = validation_months(
            training, selection.validation_start, selection.validation_end, set(sources)
        )
        if self.region == DAEJEON:
            check_training_periods(training, validation)
        return root, sources, training, validation

    def check(self, report: dict) -> None:
        if artifact_region(report) != self.region:
            raise ValueError("선택한 지역과 Study의 지역이 다릅니다.")
        if self.region == DAEJEON:
            check_training_periods(
                tuple(report["training_months"]), tuple(report["validation_months"])
            )

    def local(self, storage: Path, name: str):
        return load_local_study(storage, name, region=self.region)

    def shared(self, drive: Path, uuid: str, digest: str) -> dict:
        report = read_shared_study(drive, uuid, digest, region=self.region)
        self.check(report)
        return report
