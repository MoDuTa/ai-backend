"""서울 한 달 정각 거치율과 벤치마크 날짜 후보. 개입량은 단순 환산치만 계산한다."""

import argparse
import calendar
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

from ai_backend.features.registry import INVENTORY_COUNTS, RENTAL_COUNTS, WEATHER_FILES
from ai_backend.rebalancing.adapters.seoul import _basis
from ai_backend.rebalancing.evaluation.holdout import record_usage
from ai_backend.storage.inputs import input_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path, required=True)
    parser.add_argument("--month", default="2025-07")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    first = date.fromisoformat(args.month + "-01")
    days = [
        first.replace(day=i + 1)
        for i in range(calendar.monthrange(first.year, first.month)[1])
    ]
    args.out.mkdir(parents=True, exist_ok=False)
    record_usage(days, "benchmark", "seoul")
    # 같은 달에도 공개된 다음 날부터 거치대 수가 바뀔 수 있다.
    versions = {}
    tables = []
    for d in days:
        version, points = _basis(args.drive, d)
        if version not in versions:
            versions[version] = str(d)
        tables.append(points.capacity.rename_axis("id").reset_index().assign(day=d))
    cap = pd.concat(tables, ignore_index=True)
    inventory = input_path(args.drive, INVENTORY_COUNTS)
    rentals = input_path(args.drive, RENTAL_COUNTS)
    con = duckdb.connect(config={"threads": 2, "memory_limit": "360MB"})
    con.register("caps", cap)
    con.execute(
        """CREATE TEMP TABLE stock AS
        SELECT cast(station_no AS BIGINT) id, observed_at_kst t, stock_count s
        FROM read_parquet(?)""",
        [str(inventory / f"{args.month}.parquet")],
    )
    if con.execute(
        "SELECT count(*) FROM (SELECT id,t FROM stock GROUP BY ALL HAVING count(*)>1)"
    ).fetchone()[0]:
        raise ValueError("대여소·시각 중복")
    con.execute("""CREATE TEMP VIEW x AS
        SELECT id,t,s,capacity::integer c,s/capacity r
        FROM stock JOIN caps USING(id)
        WHERE t::DATE=day AND s>=0 AND capacity>0 AND capacity=floor(capacity)""")
    raw = con.execute("SELECT count(*),count(distinct t) FROM stock").fetchone()
    valid = con.execute(
        "SELECT count(*),count(distinct id),countif(s=0) FROM x"
    ).fetchone()
    if not valid[0]:
        raise ValueError("기준판에 연결되는 재고 관측이 없습니다.")
    print(versions, raw, valid)
    pd.DataFrame(
        [{"basis": version, "start": start} for version, start in versions.items()]
    ).to_csv(args.out / "basis.csv", index=False)

    def save(name, sql):
        table = con.execute(sql).fetchdf()
        table.to_csv(args.out / f"{name}.csv", index=False)
        return table

    save(
        "station",
        """SELECT id, count(*) observations, max(r) peak,
        min(t) first_seen, max(t) last_seen, min(c) min_capacity, max(c) max_capacity,
        quantile_cont(s,.9) stock90,quantile_cont(s,.95) stock95,quantile_cont(s,.99) stock99,
        quantile_cont(r,.9) p90,quantile_cont(r,.95) p95,quantile_cont(r,.99) p99
        FROM x GROUP BY id ORDER BY id""",
    )
    summary = []
    for k in (100, 150, 200, 250, 300):
        flag = f"(100*s>={k}*c)"
        table = save(
            f"snapshot{k}",
            f"""SELECT t,count(*) n,countif({flag}) targets,
            countif(s>0 AND NOT {flag}) ordinary,
            sum(if({flag},greatest(s-c,0),0)) to_racks FROM x GROUP BY t ORDER BY t""",
        )
        summary.append(
            [
                k,
                table.targets.sum(),
                table.targets.sum() / table.n.sum(),
                table.targets.mean(),
                table.targets.max(),
                table.ordinary.sum() / table.n.sum(),
                table.to_racks.mean(),
            ]
        )
    frame = pd.DataFrame(
        summary,
        columns=[
            "threshold",
            "hits",
            "fraction",
            "mean",
            "max",
            "ordinary",
            "to_racks",
        ],
    )
    print(frame.to_string(index=False))
    frame.to_csv(args.out / "threshold.csv", index=False)
    for name, group in [
        ("hour", "hour(t)"),
        ("weekday", "isodow(t)"),
        ("racks", "case when c<=10 then 10 when c<=20 then 20 else 21 end"),
    ]:
        extra = ",".join(
            f"avg((100*s>={k}*c)::int) ge{k}" for k in (100, 150, 200, 250, 300)
        )
        save(
            name, f"SELECT {group} bin,count(*) n,{extra} FROM x GROUP BY 1 ORDER BY 1"
        )
    usage = con.execute(
        """SELECT bucket_start_kst::DATE AS day, sum(rental_count) rides
        FROM read_parquet(?) GROUP BY 1 ORDER BY 1""",
        [str(rentals / f"{args.month}.parquet")],
    ).fetchdf()
    con.close()
    weather = input_path(args.drive, WEATHER_FILES.format(year=first.year))
    rain = pd.read_csv(weather, usecols=["observed_at_kst", "precipitation_1h_mm"])
    rain["day"] = pd.to_datetime(rain.observed_at_kst.str[:10])
    daily = rain.groupby("day").precipitation_1h_mm.agg(["count", "sum"])
    usage.join(daily, on="day").to_csv(args.out / "days.csv", index=False)


if __name__ == "__main__":
    main()
