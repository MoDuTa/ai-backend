"""서울 학습일 정각 거치율과 동일 대여소 단기 이용 진단. 학습 입력은 수정하지 않는다."""

import argparse
import json
from datetime import date, datetime, time, timedelta
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from ai_backend.simulation.seoul import DAY, EPOCH, INVENTORY, daily_trips
from ai_backend.storage.inputs import input_path

from ..adapters.seoul import _basis, _valid_stocks
from ..date_split import load_registered_split
from .holdout import record_usage


def stock_summary(capacity: pd.Series, hourly: pd.DataFrame):
    """기준판에 있는 대여소만 분모에 넣고, 결측과 0대를 구별한다."""
    cap = capacity.where((capacity > 0) & (capacity % 1 == 0))
    stocks = hourly.reindex(columns=cap.index)
    ratios = stocks.div(cap, axis=1).mul(100)
    valid = ratios.stack().dropna()
    if valid.empty:
        raise ValueError("거치대 수와 재고가 모두 유효한 정각 관측이 없습니다.")
    stations = pd.DataFrame(
        {
            "rack_count": cap,
            "valid": ratios.count(),
            "zero": ratios.eq(0).sum(),
            "over_100": ratios.gt(100).sum(),
            "over_150": ratios.gt(150).sum(),
            "at_least_200": ratios.ge(200).sum(),
            "at_least_400": ratios.ge(400).sum(),
            "max_pct": ratios.max(),
        }
    ).rename_axis("station_no")
    return {
        "registered": len(cap),
        "invalid_capacity": int(cap.isna().sum()),
        "missing_midnight": int(stocks.iloc[0].isna().sum()),
        "missing_stocks": int(stocks.isna().sum().sum()),
        "ever_over_100": int((stations.over_100 > 0).sum()),
        **{
            k: int(stations[k].sum())
            for k in (
                "valid",
                "zero",
                "over_100",
                "over_150",
                "at_least_200",
                "at_least_400",
            )
        },
        "p95_pct": round(float(valid.quantile(0.95)), 2),
        "p99_pct": round(float(valid.quantile(0.99)), 2),
        "max_pct": round(float(valid.max()), 2),
    }, stations


def trip_summary(day: date, trips: pd.DataFrame, stations: pd.Index):
    """당일 대여 건을 한 번만 센다. 다음 날 반납도 대여일에 귀속한다."""
    start = (day - EPOCH).days * DAY
    frame = trips[(trips.start >= start) & (trips.start < start + DAY)]
    invalid = (frame.end < frame.start) | (frame.origin <= 0) | (frame.destination <= 0)
    valid = frame[~invalid]
    known = stations.astype(int)
    local = valid[valid.origin.isin(known) & valid.destination.isin(known)]
    seconds = local.end - local.start
    same = local.origin == local.destination
    suspect = same & (seconds < 120)
    return {
        "starts": len(frame),
        "invalid": int(invalid.sum()),
        "unmapped": len(valid) - len(local),
        "local": len(local),
        "same_station": int(same.sum()),
        "same_under_2m": int(suspect.sum()),
        "same_2m_or_longer": int((same & ~suspect).sum()),
        "other_under_2m": int((~same & (seconds < 120)).sum()),
        "under_5m": int((seconds < 300).sum()),
        "without_suspects": len(local) - int(suspect.sum()),
        "suspect_bike_seconds": int(seconds[suspect].sum()),
    }


def measure(drive: Path, cache: Path, day: date):
    load_registered_split("seoul").require_training_days([day])
    months = {}
    basis, points = _basis(drive, day)
    start = datetime.combine(day, time())
    frame = pq.read_table(
        input_path(drive, INVENTORY) / f"{day:%Y-%m}.parquet",
        columns=["station_no", "stock_count", "observed_at_kst"],
        filters=[
            ("observed_at_kst", ">=", start),
            ("observed_at_kst", "<", start + timedelta(days=1)),
        ],
    ).to_pandas()
    by_time = {
        at: _valid_stocks(group, str(at))
        for at, group in frame.groupby("observed_at_kst")
        if at == at.floor("h")
    }
    hourly = pd.DataFrame(
        [by_time.get(start + timedelta(hours=h), {}) for h in range(24)]
    )
    stock, stations = stock_summary(points.capacity, hourly)
    trips = daily_trips(drive, day, cache, months=months)
    return {
        "day": day.isoformat(),
        "basis": basis,
        "stock": stock,
        "trips": trip_summary(day, trips, points.index),
        "missing_trip_months": sorted(k for k, v in months.items() if v is None),
    }, stations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("data/rebalancing_cache"))
    parser.add_argument("--days", type=date.fromisoformat, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    split = load_registered_split("seoul")
    split.require_training_days(args.days)
    args.out.mkdir(parents=True, exist_ok=False)
    record_usage(args.days, "benchmark", "seoul")
    reports = []
    for day in sorted(args.days):
        report, stations = measure(args.drive, args.cache, day)
        stations.to_csv(args.out / f"{day}.csv", encoding="utf-8-sig")
        reports.append(report)
        print(json.dumps(report, ensure_ascii=False), flush=True)
    (args.out / "summary.json").write_text(
        json.dumps(reports, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
