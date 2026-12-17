"""웹 제출과 로컬 생성에서 공통으로 검사하는 사용자 피처 정의."""

from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from ai_backend.features.regions import REGION_ID, SEOUL
from ai_backend.features.sharing_policy import NOTICE, restricted, restricted_file

SCOPES = {"station": ("station_no",), "grid": ("nx", "ny"), "common": ()}


def source_format(path: Path | PurePosixPath) -> str | None:
    if path.suffix.lower() == ".parquet":
        return "parquet"
    if path.name.lower().endswith((".csv", ".csv.gz")):
        return "csv"
    return None


@dataclass(frozen=True)
class FeatureDefinition:
    label: str
    files: tuple[str, ...]
    scope: str
    keys: tuple[str, ...]
    available_column: str
    values: tuple[str, ...]
    max_age_minutes: int
    region: str = SEOUL

    def __post_init__(self) -> None:
        if not isinstance(self.region, str) or not REGION_ID.fullmatch(self.region):
            raise ValueError("피처 정의의 지역 ID 형식을 확인하세요.")
        if (
            not isinstance(self.label, str)
            or not self.label.strip()
            or len(self.label) > 80
        ):
            raise ValueError("피처 묶음 이름을 1~80자로 입력하세요.")
        if self.scope not in SCOPES or len(self.keys) != len(SCOPES[self.scope]):
            raise ValueError("연결 기준에 맞춰 키 열을 지정하세요.")
        if not all(
            isinstance(name, str) and name and "\x00" not in name
            for name in self.columns
        ):
            raise ValueError("키·시각·수치 열을 선택하세요.")
        if not self.values or len({name.casefold() for name in self.columns}) != len(
            self.columns
        ):
            raise ValueError("키·시각·수치 열은 각각 다른 열로 지정하세요.")
        if (
            type(self.max_age_minutes) is not int
            or not 1 <= self.max_age_minutes <= 2_147_483_647
        ):
            raise ValueError("최대 유지 시간을 분 단위 양의 정수로 입력하세요.")
        if not self.files or not all(isinstance(name, str) for name in self.files):
            raise ValueError("사용할 파일을 선택하세요.")
        if any(restricted_file(PurePosixPath(name)) for name in self.files) or any(
            restricted(name) for name in (self.label, *self.columns)
        ):
            raise ValueError(NOTICE)
        formats = {source_format(PurePosixPath(name)) for name in self.files}
        if (
            len(formats) != 1
            or None in formats
            or len(set(self.files)) != len(self.files)
        ):
            raise ValueError(
                "UTF-8 CSV·CSV.GZ 또는 Parquet 중 같은 형식의 파일을 선택하세요."
            )

    @property
    def columns(self) -> tuple[str, ...]:
        return (*self.keys, self.available_column, *self.values)
