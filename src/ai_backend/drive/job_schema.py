"""Drive에 보관할 학습 요청과 단일 작업의 상태 전이 규칙."""

from datetime import UTC, datetime
from itertools import pairwise
from pathlib import PurePosixPath
from typing import Annotated, Literal

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

from ai_backend.training.training_settings import MODEL_ALGORITHMS, validate_run_title

from .auth import DriveError
from .client import Conflict

MONTH_PATTERN = r"^20[0-9]{2}-(0[1-9]|1[0-2])$"
PROFILE_PATTERN = r"^features-[a-z0-9_]+(-[a-z0-9_]+)*$"
Month = Annotated[str, Field(pattern=MONTH_PATTERN)]
Worker = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,62}$")]
JobId = Annotated[str, Field(pattern=r"^job-[a-zA-Z0-9_-]{10,128}$")]
State = Literal["queued", "running", "succeeded", "failed", "cancelled"]
TERMINAL = {"succeeded", "failed", "cancelled"}
_STORED = object()


def consecutive(months):
    """로컬 학습기는 검증 시작 월부터 종료 월까지를 모두 사용한다."""
    numbers = [int(month[:4]) * 12 + int(month[5:]) for month in months]
    return all(b == a + 1 for a, b in pairwise(numbers))


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    @classmethod
    def read_saved(cls, raw: bytes):
        """폴더·체크섬 확인을 마친 기존 v1 기록은 저장 당시의 규칙으로 읽는다."""
        return cls.model_validate_json(raw, context=_STORED)


class TrialReference(Record):
    """웹은 식별자만 전달하고 실제 설정과 학습셋 버전은 Worker가 공유본에서 검증한다."""

    study_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,95}$")
    study_uuid: str = Field(pattern=r"^[a-f0-9]{32}$")
    share_digest: str = Field(pattern=r"^[a-f0-9]{64}$")
    trial_number: int = Field(ge=0)

    def matches(self, origin: dict | None) -> bool:
        return isinstance(origin, dict) and all(
            origin.get(key) == value for key, value in self.model_dump().items()
        )


class Training(Record):
    """실행 명령과 PC별 경로는 받지 않고 공용 학습셋 식별자만 전달한다."""

    region: Literal["seoul"] = "seoul"
    algorithm: str
    profile: str = Field(pattern=PROFILE_PATTERN, max_length=255)
    training_months: tuple[Month, ...] = Field(min_length=1)
    validation_months: tuple[Month, ...] = Field(min_length=1)
    title: str = ""
    tuning_months: tuple[Month, ...] = Field(default=(), max_length=120)
    description: str = Field(default="", max_length=500, pattern=r"^[^\x00]*$")
    metric: Literal["mae", "rmse", "mse"] = "mae"
    settings: dict[str, int | float | str | bool | None] | None = None

    # 일반 학습과 기존 요청은 직렬화 형식을 유지한다.
    tuning_reference: TrialReference | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @field_validator("settings")
    @classmethod
    def validate_settings(cls, value, info):
        from ai_backend.training.training_settings import resolve_training_settings

        if value is not None and "algorithm" in info.data:
            return resolve_training_settings(info.data["algorithm"], value)
        return value

    @field_validator("title")
    @classmethod
    def check_title(cls, value, info: ValidationInfo):
        if info.context is _STORED:
            if len(value) > 120:
                raise ValueError("기존 제목의 길이 제한을 초과했습니다.")
            return value
        return validate_run_title(value)

    @field_validator("algorithm")
    @classmethod
    def supported(cls, value):
        if value not in MODEL_ALGORITHMS:
            raise ValueError("지원하지 않는 학습 알고리즘입니다.")
        return value

    @model_validator(mode="after")
    def periods(self, info: ValidationInfo):
        for months in (self.training_months, self.validation_months):
            if tuple(sorted(set(months))) != months:
                raise ValueError("월은 중복 없이 시간순으로 입력하세요.")
        if self.training_months[-1] >= self.validation_months[0]:
            raise ValueError("검증 기간은 모든 학습 월보다 뒤여야 합니다.")
        if self.tuning_reference and (
            self.settings is None or self.tuning_months != self.validation_months
        ):
            raise ValueError("추천 Trial 재학습에는 원본 설정과 검증 월이 필요합니다.")
        if info.context is not _STORED:
            self._check_validation_months()
        return self

    def _check_validation_months(self):
        if not consecutive(self.validation_months):
            raise ValueError("검증 월은 중간에 빠진 달 없이 선택하세요.")

    def check_submission(self):
        """과거 기록이나 복사된 설정을 다시 제출·실행할 때도 현재 기준을 적용한다."""
        validate_run_title(self.title)
        self._check_validation_months()


class Preview(Record):
    action: Literal["preview"] = "preview"
    region: Literal["seoul", "daejeon"] = "seoul"
    file: str = Field(min_length=1, max_length=512)

    @field_validator("file")
    @classmethod
    def valid_file(cls, value, info):
        from ai_backend.features.drive_catalog import safe_pattern

        region = info.data.get("region")
        if not region or any(c in value for c in "*?{}[]"):
            raise ValueError("지역과 파일 경로를 확인하세요.")
        if info.context is not _STORED and PurePosixPath(value).as_posix() != value:
            raise ValueError("Drive의 정규 상대 경로를 사용하세요.")
        safe_pattern(value, region)
        if value.startswith("regions/") and not value.startswith(
            (f"regions/{region}/raw/", f"regions/{region}/processed/")
        ):
            raise ValueError("지역별 원본 또는 정제 자료를 선택하세요.")
        if not value.lower().endswith(
            (".parquet", ".csv", ".csv.gz", ".zip", ".xlsx", ".json", ".json.gz")
        ):
            raise ValueError("지원하는 표를 선택하세요.")
        return value


FeatureId = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,95}$")]
Column = Annotated[str, Field(min_length=1, max_length=120)]


class Build(Record):
    action: Literal["build"] = "build"
    region: Literal["seoul"] = "seoul"
    months: tuple[Month, ...] = Field(min_length=1, max_length=120)
    features: tuple[FeatureId, ...] = Field(max_length=80)

    @model_validator(mode="after")
    def unique(self):
        if tuple(sorted(set(self.months))) != self.months or len(
            set(self.features)
        ) != len(self.features):
            raise ValueError("월과 피처의 중복 및 순서를 확인하세요.")
        return self


class Register(Record):
    action: Literal["register"] = "register"
    region: Literal["seoul", "daejeon"]
    label: Column
    files: tuple[Annotated[str, Field(max_length=512)], ...] = Field(
        min_length=1, max_length=120
    )
    scope: Literal["station", "grid", "common"]
    keys: tuple[Column, ...] = Field(max_length=2)
    available_column: Column
    values: tuple[Column, ...] = Field(min_length=1, max_length=50)
    max_age_minutes: int = Field(ge=1, le=525600)

    @model_validator(mode="after")
    def check_files(self, info: ValidationInfo):
        if len(self.keys) != {"station": 1, "grid": 2, "common": 0}[self.scope]:
            raise ValueError("결합 대상에 맞게 키 열을 지정하세요.")
        for name in self.files:
            Preview.model_validate(
                {"region": self.region, "file": name}, context=info.context
            )
            if not name.lower().endswith((".csv", ".csv.gz", ".parquet")):
                raise ValueError("CSV 또는 Parquet 표를 선택하세요.")
        if info.context is not _STORED:
            from ai_backend.features.feature_definition import FeatureDefinition

            FeatureDefinition(**self.model_dump(exclude={"action"}))
        return self


class Tune(Record):
    action: Literal["tune"] = "tune"
    training: Training
    trials: int = Field(ge=1, le=500)
    space: dict

    @model_validator(mode="after")
    def valid_space(self):
        from ai_backend.training.tuning_space import tuning_space_from_config

        if self.training.settings is not None or self.training.tuning_months:
            raise ValueError("탐색은 학습 설정과 분리합니다.")
        try:
            tuning_space_from_config(self.training.algorithm, self.space)
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("탐색 범위 형식을 확인하세요.") from exc
        return self


MODEL_PATTERN = r"run-[0-9]{8}-[0-9]{6}-[a-f0-9]{8}"


class Evaluate(Record):
    action: Literal["evaluate"] = "evaluate"
    algorithm: str
    run_id: str = Field(pattern=f"^{MODEL_PATTERN}$")
    months: tuple[Month, ...] = Field(min_length=1, max_length=120)
    kind: Literal["independent_test", "revalidation"]

    @model_validator(mode="after")
    def selection(self):
        if self.algorithm not in MODEL_ALGORITHMS or not consecutive(self.months):
            raise ValueError("알고리즘과 연속된 평가 월을 확인하세요.")
        return self


class Pipeline(Record):
    action: Literal["workflow"] = "workflow"
    training_months: tuple[Month, ...] = Field(min_length=1, max_length=120)
    validation_months: tuple[Month, ...] = Field(min_length=1, max_length=120)
    algorithm: str
    features: tuple[FeatureId, ...] = Field(max_length=80)
    prepare_missing: bool = False
    settings: dict | None = None
    metric: Literal["mae", "rmse", "mse"] = "mae"
    trials: int | None = None
    space: dict | None = None

    @model_validator(mode="after")
    def check_configuration(self):
        spec = Training(
            profile="features-base",
            algorithm=self.algorithm,
            settings=self.settings,
            training_months=self.training_months,
            validation_months=self.validation_months,
        )
        if self.trials is not None or self.space is not None:
            Tune(training=spec, trials=self.trials, space=self.space)
        if len(self.features) != len(set(self.features)):
            raise ValueError("피처 중복을 확인하세요.")
        return self


class Resume(Record):
    action: Literal["resume"] = "resume"
    job_id: JobId


Day = Annotated[str, Field(pattern=r"^20[0-9]{2}-[0-9]{2}-[0-9]{2}$")]


class Policy(Record):
    action: Literal["policy"] = "policy"
    start: Day
    end: Day
    reward: int = Field(gt=0, le=1000000)
    acceptance: float = Field(ge=0, le=1)
    radius: int = Field(gt=0, le=10000)
    limit: int = Field(ge=0, le=1000000)
    budget: int = Field(ge=0, le=1000000000)

    @model_validator(mode="after")
    def check_days(self):
        from datetime import date

        if (
            not 0
            <= (date.fromisoformat(self.end) - date.fromisoformat(self.start)).days
            < 31
        ):
            raise ValueError("비교 기간을 1~31일로 선택하세요.")
        return self


class Replay(Record):
    action: Literal["replay"] = "replay"
    day: Day
    policy: Literal["actual", "baseline", "fixed"] = "actual"
    comparison: JobId | None = None

    @model_validator(mode="after")
    def validate_policy(self):
        from datetime import date

        date.fromisoformat(self.day)
        if (self.policy == "actual") != (self.comparison is None):
            raise ValueError("정책 재생에는 비교 기록이 필요합니다.")
        return self


Operation = Annotated[
    Preview | Build | Register | Tune | Evaluate | Pipeline | Resume | Policy | Replay,
    Field(discriminator="action"),
]
TASK_LABELS = {
    "policy": "마일리지 정책 비교",
    "replay": "서울 하루 재생",
    "workflow": "통합 워크플로우",
    "resume": "워크플로우 재개",
    "evaluate": "저장 모델 평가",
    "tune": "Optuna 자동 튜닝",
    "build": "월별 학습셋 생성",
    "register": "사용자 피처 등록",
    "preview": "한 행 미리보기",
}


class Request(Record):
    version: Literal[1] = 1
    job_id: JobId
    worker_id: Worker
    operator_id: str = Field(min_length=1, max_length=100, pattern=r"^\S+$")
    created_at: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))
    # 연결 확인용 요청은 실행 큐에서 구분한다.
    kind: Literal["train", "probe", "task"] = "train"
    training: Training | None = None
    operation: Operation | None = None

    @model_validator(mode="after")
    def check_kind(self):
        if (self.kind == "task") != (self.operation is not None):
            raise ValueError("요청 유형과 작업 정보가 일치하지 않습니다.")
        if (self.kind == "train") != (self.training is not None):
            raise ValueError("학습 요청에는 학습 설정이 필요합니다.")
        return self


class Status(Record):
    job_id: JobId
    worker_id: Worker
    revision: int = Field(ge=0, le=999999)
    state: State
    progress: int = Field(ge=0, le=100)
    message: str = Field(default="", max_length=300)
    run_id: str | None = Field(
        default=None, pattern=r"^run-[0-9]{8}-[0-9]{6}-[a-f0-9]{8}$"
    )
    result: dict | None = None
    updated_at: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))

    @model_validator(mode="after")
    def valid_status(self):
        if (self.state == "queued") != (self.revision == 0) or (
            not self.revision and self.progress
        ):
            raise ValueError("대기 상태와 기록 차수가 일치하지 않습니다.")
        if (self.state == "succeeded") != (self.progress == 100):
            raise ValueError("완료된 작업만 진행률 100을 사용합니다.")
        if self.result is not None and self.state != "succeeded":
            raise ValueError("완료된 요청만 결과를 저장합니다.")
        if self.run_id and self.state != "succeeded":
            raise ValueError("성공한 작업만 결과 모델을 연결합니다.")
        return self

    def advance(
        self, expected_revision, state, progress, message="", run_id=None, result=None
    ):
        if type(expected_revision) is not int or self.revision != expected_revision:
            raise Conflict("이전 상태가 변경되었습니다. 최신 작업을 다시 조회하세요.")
        if self.state in TERMINAL or state == "queued":
            raise DriveError("종료된 작업을 변경하거나 대기로 되돌릴 수 없습니다.")
        if self.state == "queued" and state == "succeeded":
            raise DriveError("작업을 시작한 뒤 완료할 수 있습니다.")
        updated = Status(
            job_id=self.job_id,
            worker_id=self.worker_id,
            revision=self.revision + 1,
            state=state,
            progress=progress,
            message=message,
            run_id=run_id,
            result=result,
        )
        if updated.progress < self.progress:
            raise DriveError("진행률은 이전 값보다 작을 수 없습니다.")
        return updated
