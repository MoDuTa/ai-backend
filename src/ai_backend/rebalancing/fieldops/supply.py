"""독립형 정책 실험의 차량·권역 기준판. 실제 서울 관할과 가상 거점을 구분한다."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from datetime import date
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from statistics import mean
from typing import TYPE_CHECKING

from ai_backend.features.regions import DAEJEON, SEOUL

from ..contracts import CenterState
from ..regions import TASHU_DEPOT, TASHU_FLEET_VERSION, TASHU_GATE, TASHU_RACKS
from .routing_settings import CAPACITY, Point
from .shifts import Schedule, Shift, tashu_schedule

if TYPE_CHECKING:
    from ..adapters.base import CityDay


# 2021년 인력표의 순서가 최대잔여법 동점 처리와 홀수 차량 배분 순서다.
SEOUL_CENTERS = (
    "이수",
    "천호",
    "학여울",
    "영남",
    "개화",
    "천왕",
    "상암",
    "훈련원",
    "세종로",
    "중랑",
    "도봉",
)
_REGULAR = (10, 11, 10, 13, 13, 9, 17, 12, 12, 13, 13)
_ALL = (17, 17, 16, 21, 21, 14, 25, 20, 18, 23, 19)


def seoul_fleet_path(root: Path, day: date, purpose: str) -> Path:
    """기존 운영·개발용 담당표와 회고 실험용 판본이 서로를 덮지 않게 한다."""
    default = root / SEOUL / "fleet.json"
    scenario = default.parent / f"historical-{day.year}" / default.name
    if purpose == "main" and scenario.is_file():
        return scenario
    return default


@dataclass(frozen=True, slots=True)
class Supply:
    owned: int
    morning: int
    afternoon: int

    def schedule(self) -> Schedule:
        return Schedule(
            "seoul-seasonal-v1",
            Shift(7, 16, self.morning),
            Shift(13, 22, self.afternoon),
        )


def _allocate(total: int, weights: tuple[int, ...]) -> list[int]:
    denominator = sum(weights)
    values = [divmod(total * n, denominator) for n in weights]
    result = [q for q, _ in values]
    order = sorted(range(len(weights)), key=lambda i: -values[i][1])
    for i in order[: total - sum(result)]:
        result[i] += 1
    return result


STAFFING_PERCENTS = (100, 90, 80, 70)


def staffed_slots(
    day: date, supply_percent: int = 80, *, staffing_percent: int = 100
) -> int:
    """재배치 업무 비중으로 확정한 정수 편성에만 유지율을 한 번 적용한다."""
    if type(supply_percent) is not int or supply_percent not in (60, 80, 100):
        raise ValueError("서울 재배치 업무 비율은 60·80·100% 중 하나입니다.")
    if type(staffing_percent) is not int or staffing_percent not in STAFFING_PERCENTS:
        raise ValueError("편성 유지율은 100·90·80·70% 중 하나입니다.")
    peak = 3 <= day.month <= 11
    baseline = round((143 if peak else 91) * 8 * supply_percent / 900)
    # 65대의 90%는 58.5대이므로 59대로 올린다. 은행가 반올림을 쓰지 않는다.
    return (baseline * staffing_percent + 50) // 100


def _retain_shift(counts: list[int], target: int) -> list[int]:
    """조별 기준에서 한 자리씩 줄여 낮은 편성이 항상 높은 편성의 부분집합이 되게 한다."""
    remaining = counts.copy()
    for _ in range(sum(counts) - target):
        # 반 자리 보정 후 기준 대비 가장 많이 남은 센터부터 줄인다. 동률은 센터 표 순서다.
        index = max(
            (i for i, n in enumerate(remaining) if n),
            key=lambda i: Fraction(2 * remaining[i] - 1, counts[i]),
        )
        remaining[index] -= 1
    return remaining


def seoul_supply(
    day: date, supply_percent: int = 80, *, staffing_percent: int = 100
) -> dict[str, Supply]:
    """서울 배송 137대의 보유량과 해당 일자 조별 가용량을 따로 계산한다."""
    peak = 3 <= day.month <= 11
    active = staffed_slots(day, supply_percent)
    target = staffed_slots(day, supply_percent, staffing_percent=staffing_percent)
    owned = _allocate(137, _ALL)
    assigned = _allocate(active, _ALL if peak else _REGULAR)
    extra_am = False
    result = {}
    for name, count, n in zip(SEOUL_CENTERS, owned, assigned, strict=True):
        if n > count:
            raise ValueError(f"{name}센터 근무 차량 합계가 보유량을 초과했습니다.")
        morning = n // 2
        if n % 2:
            morning += int(extra_am)
            extra_am = not extra_am
        result[name] = Supply(count, morning, n - morning)
    if target < active:
        am = _retain_shift([s.morning for s in result.values()], target // 2)
        pm = _retain_shift([s.afternoon for s in result.values()], target - target // 2)
        result = {
            k: Supply(result[k].owned, a, p)
            for k, a, p in zip(SEOUL_CENTERS, am, pm, strict=True)
        }
    return result


def seoul_roster(at, centers):
    """기본 공급표에서 적용 시각의 근무 대수를 조회한다. 실시간 운행 합계와 구별한다."""
    return {
        key: len(row.schedule().roster(at, [str(i) for i in range(row.owned)]))
        for key, row in seoul_supply(at.date()).items()
        if key in centers
    }


def _digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def verify_tashu_routes(routes, day, *, roster=None, calibration=False):
    """저장된 편성·근무표와 실제 적용된 배차 조건을 함께 대조한다."""
    from .routing_settings import TASHU_DISPATCH, DispatchCadence

    fleet = routes.get("schedule") if isinstance(routes, dict) else None
    if not isinstance(fleet, dict) or not fleet:
        raise ValueError("외삼동 근무표가 없습니다.")
    schedule = tashu_schedule(fleet.get("roster"))
    if (
        fleet.get("region") != DAEJEON
        or fleet.get("day") != day
        or fleet.get("source") != TASHU_FLEET_VERSION
        or fleet.get("version") != TASHU_FLEET_VERSION
        or fleet.get("simulated") is not True
        or (roster is not None and schedule.name != roster)
        or fleet.get("gate") != list(TASHU_GATE)
        or fleet.get("depots_sha256") != _digest(((TASHU_DEPOT, TASHU_GATE),))
        or fleet.get("owned") != {TASHU_DEPOT: 11}
        or fleet.get("schedules") != {TASHU_DEPOT: asdict(schedule)}
        or fleet.get("supply_percent") is not None
        or fleet.get("delay_percent") != 0
        or routes.get("routing") != TASHU_DISPATCH.routing.input_signature()
        or routes.get("cadence", "R1") not in tuple(DispatchCadence)
        or (calibration and routes.get("cadence", "R1") != "R1")
    ):
        raise ValueError("외삼동 모의 차량·근무 편성 또는 배차가 다릅니다.")
    return schedule


def _point(point: Point) -> Point:
    if not isinstance(point, (list, tuple)) or len(point) != 2:
        raise ValueError("위도와 경도 한 쌍이 필요합니다.")
    lat, lon = point
    if (
        any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in point)
        or not 0 < lat <= 90
        or not 0 < lon <= 180
    ):
        raise ValueError("대여소·거점 위도와 경도를 확인하세요.")
    return float(lat), float(lon)


def _locations(data: "CityDay") -> dict[str, Point]:
    # 비운영·폐쇄 지점은 누락 좌표를 허용하되 새 배차 대상에서는 뺀다.
    missing = {
        s.station_no for s in data.initial.stations if s.operating
    } - data.locations.keys()
    if (
        missing
        or not data.locations
        or data.locations.keys() - data.initial.by_station.keys()
    ):
        raise ValueError(
            f"대여소 위치 누락 또는 미등록 지점이 있습니다. 누락 {sorted(missing)}"
        )
    return {k: _point(v) for k, v in data.locations.items()}


def _unique_keys(pairs):
    """json.loads 기본 동작으로 같은 대여소의 두 번째 소속이 채택되지 않게 한다."""
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("차량 기준판의 중복 항목을 확인하세요.")
    return values


@dataclass(frozen=True, slots=True)
class FleetPlan:
    """하루 차량 공급과 권역을 고정한다. 개발용 자동 분할은 승인된 기준판과 구분한다."""

    region: str
    day: date
    valid_from: date
    valid_until: date
    source: str
    simulated: bool
    depots: tuple[tuple[str, Point], ...]
    station_centers: tuple[tuple[str, str], ...]
    locations_hash: str
    supply_percent: int = 80
    delay_percent: int = 0
    daejeon_trucks: int = 1
    staffing_percent: int = 100
    tashu_roster: str | None = None

    def __post_init__(self):
        if (
            not self.valid_from <= self.day <= self.valid_until
            or not isinstance(self.source, str)
            or not self.source.strip()
        ):
            raise ValueError("차량 기준판의 유효 기간과 출처를 확인하세요.")
        if type(self.simulated) is not bool or self.region not in (SEOUL, DAEJEON):
            raise ValueError("차량 기준판의 지역·모의 여부를 확인하세요.")
        if type(self.delay_percent) is not int or self.delay_percent not in (0, 30):
            raise ValueError("실제 차량 이동 지연은 0·30% 중 하나입니다.")
        if self.region == DAEJEON and (
            type(self.staffing_percent) is not int
            or self.staffing_percent != 100
            or type(self.daejeon_trucks) is not int
            or not 1 <= self.daejeon_trucks <= 20
            or self.delay_percent
            or self.supply_percent != 80
            or not self.simulated
        ):
            raise ValueError("대전은 별도 모의 센터와 1~20대 차량을 사용합니다.")
        if self.region == SEOUL and self.delay_percent and self.supply_percent != 80:
            raise ValueError("이동 지연은 기본 차량 공급 80% 조건에서만 비교합니다.")
        if self.region == SEOUL and self.daejeon_trucks != 1:
            raise ValueError("서울에는 대전 차량 설정을 적용할 수 없습니다.")
        if self.region == SEOUL:
            staffed_slots(
                self.day, self.supply_percent, staffing_percent=self.staffing_percent
            )
        if self.tashu_roster is not None:
            tashu_schedule(self.tashu_roster)
            if (
                self.region != DAEJEON
                or self.daejeon_trucks != 11
                or self.depots != ((TASHU_DEPOT, TASHU_GATE),)
                or self.source != TASHU_FLEET_VERSION
            ):
                raise ValueError("대전 외삼동 거점과 보유 차량 수를 확인하세요.")
        expected = set(self.owned)
        groups = dict(self.station_centers)
        if (
            len(groups) != len(self.station_centers)
            or len(self.depots) != len(expected)
            or set(dict(self.depots)) != expected
            or set(groups.values()) != expected
        ):
            raise ValueError(
                "센터 중복·누락, 대여소 중복 소속 또는 미사용 센터가 있습니다."
            )
        for _, point in self.depots:
            _point(point)

    @property
    def owned(self) -> dict[str, int]:
        if self.region == DAEJEON:
            return {TASHU_DEPOT if self.tashu_roster else "mock-1": self.daejeon_trucks}
        return dict(zip(SEOUL_CENTERS, _allocate(137, _ALL), strict=True))

    @property
    def schedules(self) -> dict[str, Schedule]:
        if self.region == DAEJEON:
            if self.tashu_roster:
                return {TASHU_DEPOT: tashu_schedule(self.tashu_roster)}
            return {}  # 기존 대전의 24시간 모의 배차
        return {
            k: v.schedule()
            for k, v in seoul_supply(
                self.day, self.supply_percent, staffing_percent=self.staffing_percent
            ).items()
        }

    @property
    def signature(self) -> dict:
        return {
            "version": TASHU_FLEET_VERSION
            if self.tashu_roster
            else "regional-supply-v1",
            **(
                {"roster": self.tashu_roster, "gate": list(TASHU_GATE)}
                if self.tashu_roster
                else {}
            ),
            # 기존 체크포인트와 기본 편성의 입력 해시를 유지한다.
            **(
                {"staffing_percent": self.staffing_percent}
                if self.staffing_percent != 100
                else {}
            ),
            "region": self.region,
            "day": self.day.isoformat(),
            "valid_from": self.valid_from.isoformat(),
            "valid_until": self.valid_until.isoformat(),
            "source": self.source,
            "simulated": self.simulated,
            "depots_sha256": _digest(self.depots),
            "stations_sha256": self.locations_hash,
            "assignment_sha256": _digest(self.station_centers),
            "supply_percent": self.supply_percent if self.region == SEOUL else None,
            "delay_percent": self.delay_percent,
            "owned": self.owned,
            "schedules": {k: asdict(v) for k, v in self.schedules.items()},
        }

    @classmethod
    def from_manifest(
        cls,
        data: "CityDay",
        path: Path,
        *,
        supply_percent: int = 80,
        delay_percent: int = 0,
        staffing_percent: int = 100,
    ) -> "FleetPlan":
        """서울 권역 JSON에서 당일 유효한 전체 기준판을 선택한다. 구간 양끝 포함."""
        manifest = json.loads(
            path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_keys
        )
        if (
            not isinstance(manifest, dict)
            or manifest.get("region") != SEOUL
            or not isinstance(manifest.get("versions"), list)
        ):
            raise ValueError("서울 차량 기준판에는 region과 versions가 필요합니다.")
        versions = []
        for row in manifest["versions"]:
            if (
                not isinstance(row, dict)
                or set(row)
                != {
                    "valid_from",
                    "valid_until",
                    "source",
                    "simulated",
                    "depots",
                    "station_centers",
                }
                or not isinstance(row["depots"], dict)
                or not isinstance(row["station_centers"], dict)
                or not all(isinstance(v, str) for v in row["station_centers"].values())
                or not isinstance(row["valid_from"], str)
                or not isinstance(row["valid_until"], str)
            ):
                raise ValueError("서울 차량 기준판의 필수 항목과 자료형을 확인하세요.")
            start = date.fromisoformat(row["valid_from"])
            end = date.fromisoformat(row["valid_until"])
            if start > end:
                raise ValueError("차량 기준판의 유효 기간이 역전됐습니다.")
            versions.append({**row, "valid_from": start, "valid_until": end})
        versions.sort(key=lambda v: v["valid_from"])
        if any(b["valid_from"] <= a["valid_until"] for a, b in pairwise(versions)):
            raise ValueError("차량 기준판의 유효 기간이 중첩됐습니다.")
        day = data.initial.at.date()
        for row in versions:
            if row["valid_from"] <= day <= row["valid_until"]:
                return cls.seoul(
                    data,
                    **row,
                    supply_percent=supply_percent,
                    delay_percent=delay_percent,
                    staffing_percent=staffing_percent,
                )
        raise ValueError(f"{day}에 유효한 서울 차량 기준판이 없습니다.")

    @classmethod
    def seoul(
        cls,
        data: "CityDay",
        *,
        depots: Mapping[str, Point],
        station_centers: Mapping[str, str],
        source: str,
        valid_from: date,
        valid_until: date,
        simulated: bool,
        supply_percent: int = 80,
        delay_percent: int = 0,
        staffing_percent: int = 100,
    ) -> "FleetPlan":
        """승인된 모의 또는 실제 담당표를 명시한다. 유효 기간 양끝 날짜를 포함한다."""
        plan = cls(
            SEOUL,
            data.initial.at.date(),
            valid_from,
            valid_until,
            source,
            simulated,
            tuple(sorted((k, _point(v)) for k, v in depots.items())),
            tuple(sorted(station_centers.items())),
            _digest(_locations(data)),
            supply_percent,
            delay_percent,
            staffing_percent=staffing_percent,
        )
        plan._check(data)
        return plan

    @classmethod
    def tashu(cls, data: "CityDay", roster="TRK-02") -> "FleetPlan":
        day = data.initial.at.date()
        plan = cls(
            data.region,
            day,
            day,
            day,
            TASHU_FLEET_VERSION,
            True,
            ((TASHU_DEPOT, TASHU_GATE),),
            tuple(
                sorted(
                    (s.station_no, TASHU_DEPOT)
                    for s in data.initial.stations
                    if s.operating
                )
            ),
            _digest(_locations(data)),
            daejeon_trucks=11,
            tashu_roster=roster,
        )
        plan._check(data)
        return plan

    @classmethod
    def daejeon(cls, data: "CityDay", *, trucks: int = 1) -> "FleetPlan":
        if data.region != DAEJEON:
            raise ValueError("대전 차량 입력은 대전 데이터에만 연결하세요.")
        return cls.synthetic(data, daejeon_trucks=trucks)

    @classmethod
    def synthetic(
        cls,
        data: "CityDay",
        *,
        supply_percent: int = 80,
        delay_percent: int = 0,
        daejeon_trucks: int = 1,
        staffing_percent: int = 100,
    ) -> "FleetPlan":
        """개발·모의 시험용. 경도순 균등 분할과 평균점을 실제 관할로 표시하지 않는다."""
        locations = _locations(data)
        keys = sorted(
            (k for k in locations if data.initial.by_station[k].operating),
            key=lambda k: (locations[k][1], locations[k][0], k),
        )
        names = SEOUL_CENTERS if data.region == SEOUL else ("mock-1",)
        if len(keys) < len(names):
            raise ValueError("센터 수 이상의 운영 대여소가 필요합니다.")
        assignments = {
            k: names[i * len(names) // len(keys)] for i, k in enumerate(keys)
        }
        depots = {}
        for name in names:
            coords = [locations[k] for k, group in assignments.items() if group == name]
            depots[name] = (mean(p[0] for p in coords), mean(p[1] for p in coords))
        day = data.initial.at.date()
        plan = cls(
            data.region,
            day,
            day,
            day,
            "synthetic-longitude-mean-v1",
            True,
            tuple(sorted(depots.items())),
            tuple(sorted(assignments.items())),
            _digest(locations),
            supply_percent,
            delay_percent,
            daejeon_trucks,
            staffing_percent=staffing_percent,
        )
        plan._check(data)
        return plan

    def _check(self, data: "CityDay") -> None:
        if data.region != self.region or data.initial.at.date() != self.day:
            raise ValueError("차량 기준판의 지역·운영일이 다릅니다.")
        if _digest(_locations(data)) != self.locations_hash:
            raise ValueError("차량 기준판의 대여소 위치가 변경됐습니다.")
        zone = dict(self.station_centers)
        active = {s.station_no for s in data.initial.stations if s.operating}
        if active - zone.keys() or zone.keys() - data.locations.keys():
            raise ValueError(
                f"담당표의 대여소 누락·미등록을 확인하세요. 누락 {sorted(active - zone.keys())}"
            )
        if {zone[k] for k in active} != set(self.owned):
            raise ValueError("담당표에 운영 대여소가 없는 센터가 있습니다.")
        if self.region == DAEJEON:
            if self.tashu_roster:
                if set(zone) != active or any(
                    s.capacity <= 0 or s.inventory is None
                    for s in data.initial.stations
                    if s.operating
                ):
                    raise ValueError("외삼동 관할과 대전 지점별 K·재고를 확인하세요.")
                return
            stocks = {s.inventory for s in data.initial.stations if s.operating}
            if (
                len(stocks) != 1
                or not stocks <= {3, 5, 7}
                or any(
                    s.capacity != TASHU_RACKS
                    for s in data.initial.stations
                    if s.operating
                )
            ):
                raise ValueError(
                    "대전 모의 초기값은 거치대 10개·재고 3/5/7대 조건입니다."
                )

    def prepare(self, data: "CityDay") -> "CityDay":
        """빈 차량 기준으로 소속을 부여한다. 기존 적재량과 다른 권역은 덮어쓰지 않는다."""
        self._check(data)
        owned = self.owned
        centers = tuple(
            CenterState(k, n, 0, 0, n * CAPACITY, 0, 0) for k, n in owned.items()
        )
        zone = dict(self.station_centers)
        if data.initial.centers and (
            data.initial.centers != centers
            or any(s.center_id != zone.get(s.station_no) for s in data.initial.stations)
        ):
            raise ValueError("기존 차량·소속이 새 권역 기준판과 다릅니다.")
        opening = data.opening
        if opening is not None:
            if any(
                s.center_id and s.center_id != zone.get(s.station_no)
                for s in opening.stations
            ):
                raise ValueError("첫 관측의 담당 센터가 다릅니다.")
            opening = replace(
                opening,
                stations=tuple(
                    replace(s, center_id=zone.get(s.station_no))
                    for s in opening.stations
                ),
            )
        stations = tuple(
            replace(s, center_id=zone.get(s.station_no)) for s in data.initial.stations
        )
        issues = {k: v for k, v in data.issues.items() if k != "missing_center"}
        return replace(
            data,
            initial=replace(data.initial, stations=stations, centers=centers),
            issues=issues,
            opening=opening,
        )
