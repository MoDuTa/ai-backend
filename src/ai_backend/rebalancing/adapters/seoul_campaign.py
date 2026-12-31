"""서울 C0 적용 명단. 지정 파일과 전년 실측 기반 추정을 절대 섞지 않는다."""

import csv
from collections import defaultdict
from datetime import date
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from ai_backend.simulation.seoul import INVENTORY
from ai_backend.storage.inputs import input_path

from ..engine.seoul_campaign import SeoulCampaign, campaign_period
from ..evaluation.day_conditions import _holidays
from .seoul import _basis, _station_key


def read_targets(path: Path, day: date):
    """지정 기간·대여소·방향을 명시한 UTF-8 CSV. 미등록 지점은 일반이다."""
    targets = {"excess": set(), "shortage": set()}
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        if rows.fieldnames != ["valid_from", "valid_until", "station_no", "kind"]:
            raise ValueError("서울 C0 명단의 열 이름과 순서를 확인하세요.")
        for row in rows:
            if None in row or not all(row.values()):
                raise ValueError("서울 C0 명단의 항목 수와 빈 값을 확인하세요.")
            start, end = (
                date.fromisoformat(row["valid_from"]),
                date.fromisoformat(row["valid_until"]),
            )
            key, kind = _station_key(row["station_no"]), row["kind"]
            if start > end or kind not in targets:
                raise ValueError("서울 C0 지정 기간과 구분을 확인하세요.")
            if start <= day <= end:
                if key in targets["excess"] or key in targets["shortage"]:
                    raise ValueError(f"서울 C0 적용 명단 중복: {key}")
                targets[kind].add(key)
    if not all(targets.values()):
        raise ValueError(f"{day}에 유효한 과다·부족 대여소 명단이 필요합니다.")
    return frozenset(targets["excess"]), frozenset(targets["shortage"])


def estimate_targets(drive: Path, period: tuple[date, date]):
    """전년 동기간 평일 출퇴근 정각의 평균 거치율. 기준 미달 후보는 채우지 않는다."""
    first, last = (d.replace(year=d.year - 1) for d in period)
    holidays, complete = _holidays(drive, first.year)
    if not complete:
        raise ValueError("서울 C0 추정에는 전년도 공휴일 자료도 필요합니다.")
    totals = defaultdict(float)
    counts = defaultdict(int)
    hours = pd.date_range(first, last, freq="D")
    eligible = hours[
        (hours.day_of_week < 5) & ~hours.isin(pd.to_datetime(list(holidays)))
    ]
    for month in range(first.month, last.month + 1):
        day = date(first.year, month, 1)
        _, stations = _basis(drive, day)
        capacity = stations.capacity
        capacity = capacity[(capacity > 0) & (capacity % 1 == 0)]
        path = input_path(drive, INVENTORY) / f"{day:%Y-%m}.parquet"
        if not path.is_file():
            raise ValueError(f"서울 C0 전년도 재고 누락: {path.name}")
        rows = pq.read_table(
            path, columns=["observed_at_kst", "station_no", "stock_count"]
        ).to_pandas()
        at = rows.observed_at_kst
        rows = rows.loc[
            at.dt.normalize().isin(eligible)
            & (at.dt.month == month)
            & at.dt.hour.isin([7, 8, 17, 18])
            & at.eq(at.dt.floor("h"))
        ].copy()
        rows["station_no"] = rows.station_no.map(_station_key)
        if rows.duplicated(["observed_at_kst", "station_no"]).any():
            raise ValueError(f"서울 C0 전년도 재고 중복: {path.name}")
        rows = rows.loc[rows.stock_count.ge(0) & rows.station_no.isin(capacity.index)]
        for key, row in (
            rows.groupby("station_no").stock_count.agg(["sum", "count"]).iterrows()
        ):
            totals[key] += row["sum"] / capacity[key]
            counts[key] += row["count"]
    # 공개되지 않은 최소 표본과 동률 처리 방식은 모의 기준으로 명시한다.
    ratios = {
        k: round(v / counts[k], 10)
        for k, v in totals.items()
        if counts[k] >= 2 * len(eligible)
    }
    if not ratios:
        raise ValueError("전년 출퇴근 시간 관측률 50% 이상인 서울 대여소가 없습니다.")
    high = sorted(
        (k for k, v in ratios.items() if v >= 2), key=lambda k: (-ratios[k], int(k))
    )
    low = sorted(
        (k for k, v in ratios.items() if v <= 0.3), key=lambda k: (ratios[k], int(k))
    )
    return frozenset(high[:220]), frozenset(low[:220])


def load_campaign(
    drive, day, holidays, *, path=None, estimate=False, pass_minutes=None
):
    if (path is not None) == estimate:
        raise ValueError(
            "서울 C0는 지정 명단 또는 전년 재고 추정 중 하나를 선택하세요."
        )
    period = campaign_period(day)
    if period is None or day.weekday() >= 5 or day in holidays:
        excess = shortage = frozenset()
        source = "inactive"
    elif estimate:
        excess, shortage = estimate_targets(Path(drive), period)
        source = "estimated-prior-year-peak-v1"
    else:
        excess, shortage = read_targets(Path(path), day)
        source = "supplied-list"
    return SeoulCampaign(day, day in holidays, excess, shortage, source, pass_minutes)
