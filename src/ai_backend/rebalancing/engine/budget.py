"""A04 · 시뮬레이션의 지자체 월 예산표. 운영 배정·승인은 Mileage가 담당한다."""

import json
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from ..contracts.state import _count, _identifier
from .events import _check_time

# 두 지역의 실험 가정이다. 서울의 연간 실측액이나 실서비스의 전국 예산이 아니다.
SIMULATED_ANNUAL_BUDGET = 84_000_000
PLAN_VERSION = "monthly-budget-v1"
KST = timezone(timedelta(hours=9))


def _month_start(month: str) -> datetime:
    if not isinstance(month, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}", month):
        raise ValueError("계획 월은 YYYY-MM으로 지정하세요.")
    return datetime.strptime(month, "%Y-%m").replace(tzinfo=KST)


def _encoded(data: dict) -> bytes:
    return json.dumps(
        data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


@dataclass(frozen=True, slots=True)
class RegionalAllocation:
    region: str
    stations: int
    previously_allocated: bool
    previous_potential: int | None
    # 신규 추정 비중에 1P 미만이 생겨도 배정액을 계산하기 전에는 절사하지 않는다.
    estimated: bool
    weight_numerator: int
    weight_denominator: int
    automatic: int
    adjustment: int

    @property
    def amount(self) -> int:
        return self.automatic + self.adjustment


@dataclass(frozen=True, slots=True)
class BudgetPlan:
    """월초 가용 정보만 고정한 공통 비교용 표. 지급 누계는 정책별 원장에서 관리한다."""

    month: str
    source: str
    as_of: str
    annual_budget: int
    paid_ytd: int
    expired_ytd: int
    national_limit: int
    basis: str
    allocations: tuple[RegionalAllocation, ...]
    version: str = PLAN_VERSION

    def __post_init__(self):
        start = _month_start(self.month)
        known_at = datetime.fromisoformat(self.as_of)
        _check_time(known_at)
        _identifier(self.source)
        if self.version != PLAN_VERSION or known_at > start:
            raise ValueError("월초 자료 시각 또는 예산표 판본이 다릅니다.")
        for points in (
            self.annual_budget,
            self.paid_ytd,
            self.expired_ytd,
            self.national_limit,
        ):
            _count(points)
        if not self.allocations or self.basis not in (
            "stations",
            "stations_and_potential",
        ):
            raise ValueError("대여소 기준판과 배정 방식을 확인하세요.")
        regions = set()
        for row in self.allocations:
            _identifier(row.region)
            if row.region in regions:
                raise ValueError("중복 지자체입니다.")
            regions.add(row.region)
            for n in (row.stations, row.automatic, row.amount, row.weight_numerator):
                _count(n)
            if row.previous_potential is not None:
                _count(row.previous_potential)
            if (
                type(row.weight_denominator) is not int
                or row.weight_denominator <= 0
                or type(row.adjustment) is not int
                or type(row.estimated) is not bool
                or type(row.previously_allocated) is not bool
            ):
                raise ValueError("배정 비중과 수동 조정 입력을 확인하세요.")
        if sum(r.amount for r in self.allocations) > self.national_limit:
            raise ValueError("수동 조정 후 전국 한도를 초과합니다.")

    def amount(self, region: str) -> int | None:
        """0P 배정과 계획에 없는 지역을 구분한다."""
        return next((r.amount for r in self.allocations if r.region == region), None)

    @property
    def digest(self) -> str:
        return sha256(_encoded(asdict(self))).hexdigest()


def allocate_month(
    month: str,
    station_counts: Mapping[str, int],
    *,
    source: str,
    as_of: datetime,
    annual_budget: int = SIMULATED_ANNUAL_BUDGET,
    paid_ytd: int = 0,
    expired_ytd: int = 0,
    previous_allocations: Iterable[str] = (),
    previous_potential: Mapping[str, int] | None = None,
    adjustments: Mapping[str, int] | None = None,
) -> BudgetPlan:
    """EV-PRD-01 월초 대상만 입력한다. source에 기준판과 전월 자료 또는 모의 근거를 명시한다.

    previous_allocations는 전월 자동 배정 대상이다. 달 중간에 수동 조정만 받은
    지역의 일부 기록을 다른 지역의 한 달 실적으로 간주하지 않는다.
    """
    start = _month_start(month)
    _check_time(as_of)
    if as_of > start:
        raise ValueError("월초 이후의 자료는 예산 배정에 사용할 수 없습니다.")
    if annual_budget is None:
        raise ValueError("회계연도 총예산이 미등록입니다.")
    for points in (annual_budget, paid_ytd, expired_ytd):
        _count(points)
    remaining = annual_budget - paid_ytd + expired_ytd
    if expired_ytd > paid_ytd or remaining < 0 or (start.month == 1 and paid_ytd):
        raise ValueError("해당 회계연도의 누적 지급액과 탈퇴 소멸액을 확인하세요.")
    if not station_counts:
        raise ValueError("마일리지 대여소 기준판이 없습니다.")
    for region, stations in station_counts.items():
        _identifier(region)
        _count(stations)
    total_stations = sum(station_counts.values())
    if not total_stations:
        raise ValueError("배정 대상 대여소 수 합계가 0입니다.")
    prior = set()
    for region in previous_allocations:
        _identifier(region)
        prior.add(region)
    potentials = previous_potential or {}
    adjustments = adjustments or {}
    if adjustments.keys() - station_counts.keys():
        raise ValueError("월초 계획 밖의 조정은 별도 원장에 기록하세요.")
    for region, points in potentials.items():
        _identifier(region)
        _count(points)
    known = station_counts.keys() & prior & potentials.keys()
    observed = sum(potentials[r] for r in known)
    base_count = sum(station_counts[r] for r in known)
    weighted = bool(observed and base_count)
    average = Fraction(observed, base_count) if weighted else Fraction(0)
    # H는 중간 절사를 하지 않고 최종 지자체별 배정액에서만 1P 미만을 버린다.
    cap = Fraction(remaining, 13 - start.month)
    rows = []
    for region, stations in sorted(station_counts.items()):
        weight = Fraction(potentials[region]) if region in known else average * stations
        share = Fraction(stations, total_stations)
        if weighted:
            # ΣQ = 기존 합계 + 신규별 추정 합계 = 가중평균 × 전체 대여소 수.
            share = (share + 9 * weight / (average * total_stations)) / 10
        adjustment = adjustments.get(region, 0)
        if type(adjustment) is not int:
            raise ValueError("수동 조정은 정수 P 단위입니다.")
        rows.append(
            RegionalAllocation(
                region,
                stations,
                region in prior,
                potentials.get(region),
                weighted and region not in known,
                weight.numerator,
                weight.denominator,
                int(cap * share),
                adjustment,
            )
        )
    return BudgetPlan(
        month,
        source,
        as_of.isoformat(),
        annual_budget,
        paid_ytd,
        expired_ytd,
        int(cap),
        "stations_and_potential" if weighted else "stations",
        tuple(rows),
    )


def _publish_once(path: Path, data: bytes, *, label: str = "예산표") -> None:
    """계획과 지역 행은 불변이다. 재시도는 같은 파일을 확인하고 누락분만 생성한다."""
    if not path.exists():
        with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
            temp = Path(temporary.name)
        try:
            temp.write_bytes(data)
            try:
                if os.name == "nt":
                    # Windows rename은 기존 파일을 덮어쓰지 않는다.
                    temp.rename(path)
                else:
                    os.link(temp, path)
            except FileExistsError:
                pass
        finally:
            temp.unlink(missing_ok=True)
    if path.read_bytes() != data:
        raise ValueError(f"저장된 {label}와 다른 판본입니다: {path.name}")


def _regional_files(folder: Path, plan: BudgetPlan):
    digest = plan.digest
    for row in plan.allocations:
        # 지자체 ID를 경로로 직접 사용하지 않는다.
        path = folder / (sha256(row.region.encode()).hexdigest() + ".json")
        yield path, _encoded({"plan_sha256": digest, "allocation": asdict(row)})


def save_plan(root: Path, plan: BudgetPlan) -> None:
    """지역 게시 도중 중단되면 같은 계획으로 재시도한다. complete는 마지막에 기록한다."""
    folder = root / plan.month
    folder.mkdir(parents=True, exist_ok=True)
    _publish_once(folder / "plan.json", _encoded(asdict(plan)))
    for path, data in _regional_files(folder, plan):
        _publish_once(path, data)
    _publish_once(folder / "complete.sha256", plan.digest.encode("ascii"))


def _read_month(root: Path, month: str, digest: str) -> BudgetPlan:
    _month_start(month)
    folder = root / month
    raw = (folder / "plan.json").read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("월 예산표 체크섬이 다릅니다.")
    data = json.loads(raw)
    data["allocations"] = tuple(
        RegionalAllocation(**row) for row in data["allocations"]
    )
    plan = BudgetPlan(**data)
    if plan.month != month or plan.digest != digest:
        raise ValueError("월 예산표의 대상 월 또는 판본이 다릅니다.")
    return plan


def resume_plan(root: Path, month: str, *, expected_digest: str) -> BudgetPlan:
    """사전 등록한 해시의 전국 계획만 읽고 저장을 재개한다. 지역별 배분은 다시 계산하지 않는다."""
    plan = _read_month(root, month, expected_digest)
    save_plan(root, plan)
    return plan


def load_plan(
    root: Path, month: str, *, expected_digest: str | None = None
) -> BudgetPlan:
    """전국 계획과 모든 지역의 게시가 끝난 판본만 학습에 전달한다."""
    _month_start(month)
    folder = root / month
    digest = (folder / "complete.sha256").read_text(encoding="ascii")
    if expected_digest is not None and digest != expected_digest:
        raise ValueError("요청한 월 예산표 체크섬이 다릅니다.")
    plan = _read_month(root, month, digest)
    for path, content in _regional_files(folder, plan):
        if path.read_bytes() != content:
            raise ValueError("지자체 월 예산표가 전국 표와 다릅니다.")
    return plan
