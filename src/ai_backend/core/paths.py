"""Resolve logical areas without moving data or creating directories."""

import re
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

SEOUL = "seoul"
DAEJEON = "daejeon"
REGIONS = Path("regions")
REGION_ID = re.compile(r"[a-z][a-z0-9_]*")


def region_root(root: Path, region: str) -> Path:
    if not REGION_ID.fullmatch(region):
        raise ValueError(f"지역 ID 형식이 올바르지 않습니다. {region}")
    scope = root / REGIONS / region
    if scope.resolve() != root.resolve() / REGIONS / region:
        raise ValueError(f"지역 폴더가 다른 위치를 가리킵니다. {region}")
    return scope


@dataclass(frozen=True)
class RegionPaths:
    """Shared paths for one city. Keep the local dataset layout independent."""

    root: Path
    region: str = SEOUL

    def __post_init__(self):
        if not REGION_ID.fullmatch(self.region):
            raise ValueError(f"지역 ID 형식이 올바르지 않습니다. {self.region}")

    @cached_property
    def area(self) -> Path:
        return region_root(self.root, self.region)

    @property
    def config(self) -> Path:
        return self.area / "config"

    def _directory(self, name: str, legacy: str | None = None) -> Path:
        if self.region != SEOUL:
            return self.area / name
        old = self.root / (legacy or name)
        # 서울 config와 일부 전국 원본은 이전 전에도 존재한다.
        # 기존 저장소가 있으면 유지하고, 새 저장소는 정제 폴더를 기준으로 연다.
        if old.exists():
            return old
        regional = self.area / name
        if regional.is_dir() or (self.area / "processed").is_dir():
            return regional
        return old

    @cached_property
    def raw(self) -> Path:
        return self._directory("raw")

    @cached_property
    def processed(self) -> Path:
        return self._directory("processed")

    @property
    def training_sets(self) -> Path:
        return self._directory("training_sets")

    @property
    def models(self) -> Path:
        return self._directory("models")

    @property
    def evaluation(self) -> Path:
        return self._directory("evaluation", "evaluation/seoul")

    @property
    def tuning_studies(self) -> Path:
        return self._directory("tuning_studies")

    @property
    def calendar(self) -> Path:
        legacy = self.root / "raw/calendar"
        common = self.root / "common/calendar"
        return common if common.is_dir() and not legacy.exists() else legacy
