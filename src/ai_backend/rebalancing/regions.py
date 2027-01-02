"""재배치 전용 지역 등록부. 화면에서 조회할 때 학습·서울 입력 의존성을 로드하지 않는다."""

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from ai_backend.features.regions import DAEJEON, REGION_ID, SEOUL

if TYPE_CHECKING:
    from .adapters.base import CityDay
    from .contracts import DemandPredictor


def validate_run_id(run_id: str) -> None:
    if not isinstance(run_id, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", run_id
    ):
        raise ValueError("실행 ID에는 영문, 숫자, 밑줄과 하이픈을 사용하세요.")


@dataclass(frozen=True)
class RegionalInputs:
    load_day: Callable[[Path, date, Path], "CityDay"]
    load_average: Callable[[Path, date], "DemandPredictor"]
    average_version: str
    # 120분 모델의 학습셋 경로가 확인된 지역에서만 지도학습 평가를 허용한다.
    training_sets: Callable[[Path], Path] | None = None
    load_hourly: Callable[[Path, date], dict[datetime, dict[str, int]]] | None = None

    def for_operating_day(self, split, capacities, *, dj=5):
        from dataclasses import replace
        from functools import partial

        from .adapters.daejeon import load_operating_day
        from .date_split import DAEJEON_CALENDAR

        if split.region != DAEJEON or split.calendar != DAEJEON_CALENDAR:
            raise ValueError("대전 01시 날짜표가 필요합니다.")
        if not capacities:
            raise ValueError("대전 01시 입력에는 전 지점의 선정된 K가 필요합니다.")
        table = _capacity_table(capacities)
        return replace(
            self,
            load_day=partial(load_operating_day, capacities=table, dj=dj),
        )

    def datasets(self, drive: Path) -> Path:
        if self.training_sets is None:
            raise ValueError("이 지역의 모델 C 검증은 지원하지 않습니다.")
        return self.training_sets(drive)


def _capacity_table(values):
    """고정 외부 번호 표와 운영 월별 내부 ID 표를 혼합하지 않는다."""
    import re

    def checked(rows):
        if (
            not isinstance(rows, dict)
            or not rows
            or any(
                not isinstance(key, str)
                or not key.strip()
                or key != key.strip()
                or type(k) is not int
                or k <= 0
                for key, k in rows.items()
            )
        ):
            raise ValueError("대전 K 표에는 지점 ID와 양의 정수만 사용하세요.")
        return dict(rows)

    if isinstance(values, dict) and any(isinstance(v, dict) for v in values.values()):
        if any(
            not isinstance(m, str) or not re.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])", m)
            for m in values
        ):
            raise ValueError("월별 K 표는 운영 월(YYYY-MM)과 내부 ID로 지정하세요.")
        return {m: checked(rows) for m, rows in values.items()}
    return checked(values)


def parse_tashu_capacities(raw: str) -> dict[str, int] | dict[str, dict[str, int]]:
    """보정 CLI와 화면의 선정표에서 중복 지점이나 암묵적인 형 변환을 허용하지 않는다."""
    import json

    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("대전 K 표에 중복 지점이 있습니다.")
        return result

    try:
        values = json.loads(raw or "", object_pairs_hook=unique)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("대전 지점별 K를 JSON 객체로 입력하세요.") from exc
    return _capacity_table(values)


def average_for_split(inputs, split, drive, day):
    """독립형 날짜표만 01시 입력을 선택한다. 기존 지역 기본값은 바꾸지 않는다."""
    if not split.calendar:
        return inputs.load_average(drive, day)
    from .adapters.daejeon_average import OperatingAverage
    from .date_split import DAEJEON_CALENDAR

    if split.region != DAEJEON or split.calendar != DAEJEON_CALENDAR:
        raise ValueError("대전 운영일과 날짜표가 다릅니다.")
    return OperatingAverage(drive, day)


def _seoul_inputs() -> RegionalInputs:
    from ai_backend.features.dataset_catalog import shared_training_dir

    from .adapters.seoul import load_hourly_inventory, load_seoul_day
    from .adapters.seoul_average import AVERAGE_VERSION, load_seoul_average

    return RegionalInputs(
        load_seoul_day,
        load_seoul_average,
        AVERAGE_VERSION,
        training_sets=shared_training_dir,
        load_hourly=load_hourly_inventory,
    )


def _daejeon_inputs() -> RegionalInputs:
    from ai_backend.features.dataset_catalog import shared_training_dir

    from .adapters.daejeon import load_experiment_day
    from .adapters.daejeon_average import AVERAGE_VERSION, load_daejeon_average

    return RegionalInputs(
        load_experiment_day,
        load_daejeon_average,
        AVERAGE_VERSION,
        training_sets=lambda drive: shared_training_dir(drive, DAEJEON),
    )


@dataclass(frozen=True)
class Region:
    id: str
    label: str
    input_version: str
    centers: int
    inputs: Callable[[], RegionalInputs]
    mileage_only: bool = False
    assumptions: str = ""

    def __post_init__(self):
        if not REGION_ID.fullmatch(self.id) or self.centers < 1:
            raise ValueError("재배치 지역 ID와 센터 수를 확인하세요.")

    @property
    def mapping_version(self):
        return f"mock-{self.centers}-v1"

    def directory(self, kind: str) -> Path:
        """서울은 기존 로컬 위치를 보존하고 새 지역은 독립된 루트만 조회한다."""
        if kind not in {
            "runs",
            "cache",
            "replays",
            "experiments",
            "trials",
            "routing",
            "preflight",
        }:
            raise ValueError("지원하지 않는 재배치 저장 유형입니다.")
        root = Path.cwd() / "data"
        if self.id != SEOUL:
            root = root / "regions" / self.id
        path = root / f"rebalancing_{kind}"
        if path.resolve() != path:
            raise ValueError("재배치 자료는 외부로 연결된 폴더에 보관할 수 없습니다.")
        return path

    def run_path(self, run_id: str) -> Path:
        validate_run_id(run_id)
        path = self.directory("runs") / run_id
        if path.resolve() != path:
            raise ValueError("체크포인트 경로에 외부 연결을 사용할 수 없습니다.")
        return path

    def check(self, record: dict) -> None:
        # 지역 열이 없는 이전 형식은 서울에서만 열 수 있다.
        if record.get("region", SEOUL) != self.id:
            raise ValueError("선택한 지역과 저장된 지역이 다릅니다.")


# 보유 데이터 목록에 표시되는 것과 강화학습 지원 여부는 별개다.
TASHU_STOCK = 5
TASHU_RACKS = 10
TASHU_DEPOT = "ST1220"
TASHU_GATE = (36.402205, 127.309734)
TASHU_INPUT_VERSION = "tashu-01h-b-v2-v4-v1"
TASHU_FLEET_VERSION = "tashu-oesam-v1"
TASHU_ASSUMPTIONS = "외삼동 ST1220 · 보유 11대 · 모의 근무표 · 지점별 K · 01시 운영일"
_REGIONS = {
    SEOUL: Region(SEOUL, "서울", "seoul-history-v1", 6, _seoul_inputs),
    DAEJEON: Region(
        DAEJEON,
        "대전",
        f"tashu-v1-mock-{TASHU_STOCK}-of-{TASHU_RACKS}-racks",
        1,
        _daejeon_inputs,
        mileage_only=True,
        assumptions=f"모의 초기값 · 대여소당 자정 재고 {TASHU_STOCK}대 · 거치대 {TASHU_RACKS}개 · 반납 상한 100%",
    ),
}


def supported(region: str) -> bool:
    return region in _REGIONS and _REGIONS[region].id == region


def get_region(region: str) -> Region:
    if not supported(region):
        raise ValueError(f"강화학습·재배치를 지원하지 않는 지역입니다. {region}")
    return _REGIONS[region]
