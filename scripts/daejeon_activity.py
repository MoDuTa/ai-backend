"""타슈 학습 기간의 활동일, 시간대별 거래 빈도와 무기록 구간을 살펴본다."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pandas as pd

from ai_backend.features.data_versions import checksum
from ai_backend.preprocessing.daejeon_recent_usage import validate_month
from ai_backend.scratch import scratch_root

START = pd.Timestamp("2022-08-01")
END = pd.Timestamp("2025-07-01")
SLOTS = 144
DAYS = (END - START).days


def read_activity(folder):
    """거래 공백에 걸친 날짜 전체를 빼서 일별·시간별 분모를 일치시킨다."""
    info = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if info["region"] != "daejeon":
        raise ValueError("대전 타슈 집계가 필요합니다.")
    dates = pd.date_range(START, END, inclusive="left")
    bad = np.zeros(DAYS, dtype=bool)
    for lo, hi in info["citywide_no_rentals_12h_kst_half_open"]:
        bad |= (dates < pd.Timestamp(hi)) & (
            dates + pd.Timedelta(days=1) > pd.Timestamp(lo)
        )
    parts, hashes = [], {}
    with duckdb.connect(config={"threads": 3, "memory_limit": "1GB"}) as db:
        for date in dates[dates.day == 1]:
            month = date.strftime("%Y-%m")
            meta = info["outputs"][month]
            path = folder / f"{month}.parquet"
            # 검증과 분석 사이에 Drive 동기화가 일어나도 같은 사본을 읽습니다.
            with TemporaryDirectory(dir=scratch_root()) as tmp:
                snapshot = Path(tmp) / path.name
                shutil.copyfile(path, snapshot)
                validate_month(db, snapshot, month, meta)
                hashes[month] = meta["sha256"]
                part = pd.read_parquet(snapshot)
            part["slot"] = (
                (part.bucket_start_kst - START) // pd.Timedelta(minutes=10)
            ).astype("int32")
            part = part.loc[~bad[part.slot.to_numpy() // SLOTS]]
            parts.append(part[["station_no", "slot", "rental_count", "return_count"]])
    return pd.concat(parts, ignore_index=True), bad, hashes


def gap_lengths(slots, bad):
    """거래가 기록된 두 칸 사이에 비어 있는 칸만 센다. 공백일을 건너뛰지 않는다."""
    span = np.diff(slots) - 1
    segment = np.cumsum(bad)[slots // SLOTS]
    return span[(span > 0) & (np.diff(segment) == 0)]


def near_count(gaps, hours):
    # 길이 g인 빈 구간에서 양쪽 거래까지 거리가 모두 h칸 이하인 위치 수.
    h = hours * 6
    return int(np.clip(2 * h - gaps, 0, gaps).sum())


def frequency(history, width):
    """같은 요일 ±1~4주에 해당 시각 거래가 몇 번 있었는지 빈 칸 단위로 계산한다."""
    bins = history.reshape(-1, SLOTS // width, width)
    hit = bins.any(axis=2).astype(np.int8)
    n = len(hit) - 56
    matches = sum(hit[i : i + n] for i in range(0, 57, 7) if i != 28)
    missing = width - bins[28:-28].sum(axis=2)
    return np.bincount(matches.ravel(), weights=missing.ravel(), minlength=9).astype(
        int
    )


def band(days, rate):
    if days < 57:
        return "단기"
    if rate < 10:
        return "10건 미만"
    return "10~50건 미만" if rate < 50 else "50건 이상"


def run(folder, output):
    manifest_hash = checksum(folder / "manifest.json")
    data, bad, hashes = read_activity(folder)
    print(f"입력 검증 완료 {len(data):,}행, 제외 {bad.sum()}일", flush=True)
    records, hours, groups = [], [], {}
    for station, part in data.groupby("station_no"):
        slots = np.sort(part.slot.to_numpy())
        lo, hi = slots[0] // SLOTS, slots[-1] // SLOTS + 1
        days = int((~bad[lo:hi]).sum())
        active = np.zeros((DAYS, SLOTS), dtype=bool)
        active.flat[slots] = True
        daily = active.any(axis=1)
        rentals, returns = int(part.rental_count.sum()), int(part.return_count.sum())
        rate = (rentals + returns) / days
        group = band(days, rate)
        gaps = gap_lengths(slots, bad)
        if group not in groups:
            groups[group] = (
                np.zeros(DAYS * SLOTS, dtype=np.int64),
                np.zeros(57, dtype=np.int64),
                np.zeros((3, 9), dtype=np.int64),
            )
        histogram, days_hist, freq = groups[group]
        histogram += np.bincount(gaps, minlength=len(histogram))
        # 56일 모두 비교 가능한 중심일만 사용한다. 중심일 자체는 활동일 수에서 제외한다.
        windows = []
        mask = ~bad[lo:hi]
        edges = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
        for start, end in edges:
            if end - start < 57:
                continue
            section = active[lo + start : lo + end]
            d = section.any(axis=1)
            cum = np.r_[0, d.cumsum()]
            windows.extend(cum[57:] - cum[:-57] - d[28:-28])
            for k, width in enumerate([1, 6, 144]):
                freq[k] += frequency(section, width)
        days_hist += np.bincount(np.asarray(windows, dtype=int), minlength=57)
        gap_stats = (
            np.quantile(gaps, [0.5, 0.9, 0.95, 0.99], method="inverted_cdf") * 10
            if len(gaps)
            else [None] * 4
        )
        records.append(
            {
                "대여소": station,
                "그룹": group,
                "첫기록일": (START + pd.Timedelta(days=int(lo))).date(),
                "최종기록일": (START + pd.Timedelta(days=int(hi) - 1)).date(),
                "비교일수": days,
                "활동일수": int(daily.sum()),
                "활동일비율_pct": daily.sum() * 100 / days,
                "대여": rentals,
                "반납": returns,
                "일평균합계": rate,
                "56일중활동일수_중앙값": np.median(windows) if windows else None,
                "구간수": len(gaps),
                "빈칸수": int(gaps.sum()),
                "전후3시간_빈칸수": near_count(gaps, 3),
                "전후6시간_빈칸수": near_count(gaps, 6),
                **dict(
                    zip(
                        ["P50_분", "P90_분", "P95_분", "P99_분"], gap_stats, strict=True
                    )
                ),
                "최장_분": int(gaps.max()) * 10 if len(gaps) else None,
            }
        )
        hourly = active.reshape(DAYS, 24, 6).any(axis=2).sum(axis=0)
        counts = [
            np.bincount(
                part.slot.to_numpy() // 6 % 24,
                weights=part[col].to_numpy(),
                minlength=24,
            )
            for col in ("rental_count", "return_count")
        ]
        for h in range(24):
            hours.append(
                (
                    station,
                    group,
                    h,
                    days,
                    hourly[h],
                    hourly[h] * 100 / days,
                    int(counts[0][h]),
                    int(counts[1][h]),
                )
            )
    stations = pd.DataFrame(records)
    hourly = pd.DataFrame(
        hours,
        columns=[
            "대여소",
            "그룹",
            "시작시",
            "비교일수",
            "거래기록일수",
            "거래기록률_pct",
            "대여",
            "반납",
        ],
    )
    totals = (
        hourly.groupby("시작시")[["비교일수", "거래기록일수", "대여", "반납"]]
        .sum()
        .reset_index()
    )
    totals["거래기록률_pct"] = totals.거래기록일수 * 100 / totals.비교일수
    assert totals.대여.sum() == stations.대여.sum() == data.rental_count.sum()
    assert totals.반납.sum() == stations.반납.sum() == data.return_count.sum()
    groups["전체"] = tuple(sum(values) for values in zip(*groups.values(), strict=True))
    summary, distribution, weekly = [], [], []
    for group, (hist, days_hist, freq) in groups.items():
        sub = stations if group == "전체" else stations[stations.그룹 == group]
        lengths = np.arange(len(hist))
        assert hist.sum() == sub.구간수.sum() and lengths @ hist == sub.빈칸수.sum()
        assert np.all(freq.sum(axis=1) == freq[0].sum())

        def percentile(x, p):
            return int(np.searchsorted(x.cumsum(), x.sum() * p)) if x.sum() else None

        summary.append(
            {
                "그룹": group,
                "대여소수": len(sub),
                "활동일비율_중앙값_pct": sub.활동일비율_pct.median(),
                "56일비교창수": int(days_hist.sum()),
                **{
                    f"56일중활동일_P{p}": percentile(days_hist, p / 100)
                    for p in (10, 50, 90)
                },
                "구간수": int(hist.sum()),
                "빈칸수": int(sub.빈칸수.sum()),
                **{
                    f"무기록_P{p}_분": percentile(hist, p / 100) * 10
                    if hist.sum()
                    else None
                    for p in (50, 90, 95, 99)
                },
                **{
                    f"전후{h}시간_pct": 100
                    * sub[f"전후{h}시간_빈칸수"].sum()
                    / sub.빈칸수.sum()
                    if sub.빈칸수.sum()
                    else None
                    for h in (3, 6)
                },
            }
        )
        for j, width in enumerate(["같은 10분", "같은 1시간", "하루"]):
            weekly.append([group, width, *freq[j]])
        for a, b in [
            (1, 6),
            (7, 18),
            (19, 36),
            (37, 72),
            (73, 144),
            (145, 1008),
            (1009, len(hist) - 1),
        ]:
            sl = slice(a, b + 1)
            distribution.append(
                [group, a * 10, b * 10, hist[sl].sum(), hist[sl] @ lengths[sl]]
            )
    if checksum(folder / "manifest.json") != manifest_hash or any(
        checksum(folder / f"{m}.parquet") != digest for m, digest in hashes.items()
    ):
        raise ValueError("분석 중 타슈 월별 실적이 변경되었습니다.")
    output.mkdir(parents=True, exist_ok=False)
    for name, table in {
        "stations": stations,
        "station_hour": hourly,
        "hourly": totals,
        "summary": pd.DataFrame(summary),
        "gap_distribution": pd.DataFrame(
            distribution, columns=["그룹", "최소_분", "최대_분", "구간수", "빈칸수"]
        ),
        "weekly": pd.DataFrame(
            weekly, columns=["그룹", "비교단위", *[f"{n}일" for n in range(9)]]
        ),
        "active_days": pd.DataFrame(
            {key: v[1] for key, v in groups.items()}
        ).reset_index(names="활동일수"),
    }.items():
        table.to_csv(
            output / f"{name}.csv",
            index=False,
            encoding="utf-8-sig",
            float_format="%.4f",
        )
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "start_kst": str(START),
                "end_exclusive_kst": str(END),
                "script_sha256": checksum(Path(__file__)),
                "excluded_dates": pd.date_range(START, END, inclusive="left")[bad]
                .strftime("%Y-%m-%d")
                .tolist(),
                "inputs": hashes,
                "rows": len(data),
                "files": {p.name: checksum(p) for p in sorted(output.glob("*.csv"))},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.folder, args.output)
