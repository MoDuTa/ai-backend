"""타슈의 적용 월 이전 최대 56일 B v2 평균을 관측 마감 월에 맞춰 조회한다."""

import json
import re
from datetime import date, datetime, time, timedelta
from hashlib import sha256
from pathlib import Path

from ai_backend.core.paths import DAEJEON, RegionPaths
from ai_backend.features.daejeon_context import profile_info
from ai_backend.features.data_versions import file_versions
from ai_backend.preprocessing.daejeon_srtm import STATION_META
from ai_backend.preprocessing.tashu_10min import INTERNAL
from ai_backend.simulation.daejeon import IDENTITY, _manifest
from ai_backend.storage.filesystem import FileStore

from ..predictors import NEXT_DAY_SLOTS, SLOTS_PER_DAY, HistoricalAveragePredictor
from .average import average_rows
from .daejeon import KST, rental_allowed

AVERAGE_VERSION = "tashu-b-v2-56d-avg-v1"


def _station_key(value: str) -> str:
    if (
        not isinstance(value, str)
        or not re.fullmatch(r"ST[0-9]+", value)
        or value in INTERNAL
    ):
        raise ValueError(f"타슈 평균의 대여소 ID 오류: {value}")
    return value


def load_daejeon_average(drive: Path, day: date) -> HistoricalAveragePredictor:
    return _read_profile(drive, day, day.replace(day=1))[0]


def _read_profile(drive, day, month, *, operating=False):
    area = FileStore(RegionPaths(drive, DAEJEON).area)
    path = area.child(
        f"processed/bike/features/rental_profile_b_v2/{month:%Y-%m}.parquet"
    )
    receipt = area.checked(path.with_name("manifest.json"))
    identity = area.child(IDENTITY)
    basis = area.child(STATION_META)
    if operating and not path.exists():
        if (
            receipt.exists()
            and f"{month:%Y-%m}" in _manifest(receipt.parent)["outputs"]
        ):
            raise ValueError("게시된 타슈 B v2 파일 누락")
        return None, {"reason": "missing_profile"}
    files = (path, receipt, identity, basis)
    versions = file_versions(files)
    stations = _manifest(basis.parent)
    info = profile_info((path, receipt), month, stations, (identity,))
    extra = NEXT_DAY_SLOTS + (6 if operating else 0)
    rows = average_rows(path, day, _station_key, next_day_slots=extra, v4=operating)
    if operating:
        rows = _operating_rows(rows, identity, info, day, month)
    predictor = HistoricalAveragePredictor(day, rows, next_day_slots=extra)
    if versions != file_versions(files):
        raise ValueError("타슈 과거 평균을 읽는 동안 입력 판본이 바뀌었습니다.")
    return predictor, info


def _operating_rows(rows, identity, info, day, month):
    import pandas as pd

    from ai_backend.preprocessing.daejeon_rekey import aliases_at, identities

    from ..contracts import Demand

    ids = identities(identity, expected_hash=info["identity_sha256"])
    source = {
        raw: site for site, raw in aliases_at(ids, pd.Period(month, "M") - 1).items()
    }
    target_month = pd.Period(day, "M") - 1
    if target_month not in ids:
        raise ValueError("타슈 운영일 전월 대여소 ID가 없습니다.")
    target = ids[target_month].to_dict()
    # 번호가 같아도 운영일 기준판과 장소가 다르면 수요를 옮기지 않는다.
    starts = {
        d.isoweekday(): datetime.combine(d, time(), KST)
        for d in (day, day + timedelta(days=1))
    }
    allowed = {
        weekday: [
            rental_allowed(at + timedelta(minutes=10 * i)) for i in range(SLOTS_PER_DAY)
        ]
        for weekday, at in starts.items()
    }
    for key, weekday, slot, demand in rows:
        if key not in source:
            raise ValueError("B v2 적용 직전 기준판에 없는 대여소입니다.")
        if source[key] == target.get(key):
            yield (
                key,
                weekday,
                slot,
                demand if allowed[weekday][slot] else Demand(0, demand.returns),
            )


class OperatingAverage:
    """대전 01시 운영일과 자정 준비 구간. 새 달의 파일은 그 달 첫 마감에만 연다."""

    def __init__(self, drive: Path, day: date):
        self.drive = drive
        self.day = day
        self._profiles = {}
        self.evidence = {}
        self.decisions = {}
        self._availability = {}
        self._entries = {}

    def _at_cutoff(self, cutoff):
        month = cutoff.date().replace(day=1)
        key = month.isoformat()[:7]
        if key not in self._availability:
            area = FileStore(RegionPaths(self.drive, DAEJEON).area)
            receipt = area.child(
                "processed/bike/features/rental_profile_b_v2/manifest.json"
            )
            entry = (
                _manifest(receipt.parent)["outputs"].get(key, {})
                if receipt.exists()
                else {}
            )
            # 월 시작까지의 고정 이력을 사용한다. 별도 게시 시각이 있으면 더 늦은 쪽을 따른다.
            boundary = datetime.combine(month, time(), KST)
            published = (
                datetime.fromisoformat(entry["available_at"])
                if "available_at" in entry
                else boundary
            )
            if published.tzinfo is None:
                raise ValueError("타슈 B v2 게시 시각의 시간대가 없습니다.")
            self._availability[key] = max(published, boundary)
            self._entries[key] = entry
            self.evidence[key] = {
                "version": AVERAGE_VERSION,
                "reason": "not_available",
                "available_at": self._availability[key].isoformat(),
            }
        if cutoff <= self._availability[key]:
            return None
        if key not in self._profiles:
            # 입력 부재와 이미 게시된 판본의 손상을 구분한다.
            predictor, info = _read_profile(self.drive, self.day, month, operating=True)
            if any(info.get(k) != v for k, v in self._entries[key].items()):
                raise ValueError("타슈 B v2의 월별 생성 근거가 바뀌었습니다.")
            if predictor is not None and not self._entries[key]:
                raise ValueError("타슈 B v2의 월별 생성 근거가 없습니다.")
            self._profiles[key] = predictor
            self.evidence[key] = dict(
                info,
                version=AVERAGE_VERSION,
                available_at=self._availability[key].isoformat(),
            )
        return self._profiles[key]

    def training_profiles_sha256(self):
        """통계·복구용 게시 근거만 읽는다. 실제 값은 각 마감이 지난 후에만 연다."""
        receipt = FileStore(RegionPaths(self.drive, DAEJEON).area).child(
            "processed/bike/features/rental_profile_b_v2/manifest.json"
        )
        outputs = _manifest(receipt.parent)["outputs"] if receipt.exists() else {}
        keys = {d.strftime("%Y-%m") for d in (self.day, self.day + timedelta(days=1))}
        rows = {k: outputs.get(k) for k in keys}
        if any(
            (rows[k] or {}) != entry for k, entry in self._entries.items() if k in rows
        ):
            raise ValueError("대전 B v2 통계 입력 판본이 바뀌었습니다.")
        return sha256(
            json.dumps(rows, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()

    @property
    def profiles_sha256(self):
        if not self.evidence:
            return None
        return sha256(
            json.dumps([self.day.isoformat(), self.evidence], sort_keys=True).encode()
        ).hexdigest()

    def covered_slots(self, stations):
        # 첫 정책 마감까지 공개된 월만 검산한다. 월초 00:10부터의 5회는 보류한다.
        first = datetime.combine(self.day, time(0, 58), KST)
        current = self._at_cutoff(first)
        if current is None:
            return 0, 0
        stop = SLOTS_PER_DAY + 6
        tomorrow = self.day + timedelta(days=1)
        if tomorrow.day == 1:
            stop -= 5
        return current.covered_range(stations, 6, stop)

    def predict(self, snapshot, *, full_plan):
        at = snapshot.at
        start = (
            (at.date() - self.day).days * SLOTS_PER_DAY + at.hour * 6 + at.minute // 10
        )
        if snapshot.lead_minutes != 2 or not 0 <= start < SLOTS_PER_DAY + 6:
            raise ValueError("대전 01시 운영일과 2분 관측 마감을 확인하세요.")
        cutoff = snapshot.observation_cutoff
        predictor = self._at_cutoff(cutoff)
        forecasts = (
            predictor.forecasts_at(snapshot, start, full_plan=full_plan)
            if predictor
            else {}
        )
        ready = {
            s.station_no
            for s in snapshot.stations
            if s.operating and s.inventory is not None and s.capacity > 0
        }
        key = cutoff.strftime("%Y-%m")
        self.decisions[at.isoformat()] = {
            "cutoff": cutoff.isoformat(),
            "reason": None
            if predictor
            else (
                "missing_profile"
                if cutoff > self._availability[key]
                else "not_available"
            ),
            "available_at": self._availability[key].isoformat(),
            "sha256": self.evidence[key].get("sha256") if predictor else None,
            "version": AVERAGE_VERSION,
            "month": key,
            "missing_60m": sorted(ready - forecasts.keys()),
            "missing_120m": sorted(
                k for k, f in forecasts.items() if full_plan and f.last_60m is None
            ),
        }
        return forecasts
