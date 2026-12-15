import json

import numpy as np
import pandas as pd
import pytest

from ai_backend.features.data_versions import checksum
from ai_backend.preprocessing.daejeon_dc import (
    cases,
    correlations,
    history,
    jaccard,
    rolling_inputs,
    run,
    select,
)
from ai_backend.preprocessing.daejeon_dc_report import paired_review


def test_history_cutoff_and_initial_month():
    assert list(map(str, history(pd.Period("2022-09")))) == ["2022-08"]
    window = history(pd.Period("2025-04"))
    assert (len(window), str(window[0]), str(window[-1])) == (12, "2024-04", "2025-03")


def test_pairwise_recomputed_after_joint_estimates_only():
    # 0열은 동시 추정, 1열은 한쪽만 추정, 2열은 양쪽 모두 실기록이 있는 방향별 0건이다.
    x = np.array(
        [[0, 0, 0, 2, 1, -1, 2, 6], [0, 1, 0, 1, -1, 3, 4, 3], [2] * 8], np.int16
    )
    mask = (x >= 0).astype(np.float32)
    est = np.array([[1, 1, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0, 0], [0] * 8])
    before, after = correlations(x, mask, mask @ mask.T, est @ est.T)
    for result, columns in ((before, [0, 1, 2, 3, 6, 7]), (after, [1, 2, 3, 6, 7])):
        assert result[0, 1] == pytest.approx(np.corrcoef(x[:2, columns])[0, 1])
        assert np.isnan(result[2]).all() and np.isnan(result.diagonal()).all()
    assert before[0, 1] != after[0, 1]


def test_tie_break_and_top_k():
    n = np.full((13, 13), 168)
    n[0, 12] = 169
    c = np.full(n.shape, np.nan)
    c[0, 1:] = 0.5
    c[0, 2] = 0.4999
    c[0, 4] = 0.8
    n[0, 3] = 167
    i, j, rank = select(c, n, 168)
    assert not i.any()
    assert list(j) == [4, 12, 1, 5, 6, 7, 8, 9, 10, 11]
    assert list(rank) == list(range(1, 11))


def test_effective_threshold_and_directions():
    vals = np.tile(np.arange(168) % 3, (2, 1))
    missing = np.zeros_like(vals, dtype=bool)
    valid = np.ones_like(missing)
    est = missing.copy()
    est[:, 0] = True
    samples = list(
        cases(
            np.array(["ST0003", "ST0004"]),
            {"rental": vals, "return": np.zeros_like(vals)},
            {"V0": missing, "V3": valid, "V4": valid},
            {"V3": est, "V4": est},
        )
    )
    result = {(c["case"], c["direction"]): p for c, p in samples}
    assert len(result) == 40 and len(result[15, "rental"]) == 2
    assert result[19, "rental"].empty and result[15, "return"].empty
    pair = result[18, "rental"].iloc[0]
    assert pair.common_hours == 167 and pair.both_zero_hours == 55
    assert (
        pair.joint_estimated_ratio == 0 and pair.joint_estimated_ratio_before == 1 / 168
    )


def test_empty_sets_do_not_inflate_stability():
    assert np.isnan(jaccard(set(), set()))
    assert np.isnan(jaccard({"a"}, None))
    assert jaccard(set(), {"a"}) == 0
    assert jaccard({"a", "b"}, {"b", "c"}) == pytest.approx(1 / 3)


def test_rolling_inputs_align_changed_station_set_and_drop_old_month():
    months = pd.period_range("2023-01", "2023-03", freq="M")
    cache = {}
    for month, ids in zip(months, [["A"], ["A", "B"], ["B", "C"]], strict=True):
        values = np.full((len(ids), month.days_in_month * 24), month.month, np.int16)
        cache[month] = (
            pd.Index(ids),
            ({"rental": values}, {"V4": values > 0}, {"V4": values == 0}),
        )
    counts, valid, _ = rolling_inputs(
        cache, months[1:], np.array(["B", "C"]), None, None, None, None
    )
    assert months[0] not in cache
    assert counts["rental"].shape == (2, (28 + 31) * 24)
    assert counts["rental"][:, 0].tolist() == [2, -1]
    assert valid["V4"][:, 0].tolist() == [True, False]
    assert counts["rental"][:, -1].tolist() == [3, 3]


def test_paired_review_uses_same_stations_and_skips_one_sided_scores():
    data = pd.DataFrame(
        {
            "station_no": ["A", "B", "C"] * 2,
            "month": "2023-02",
            "tier": "low",
            "direction": "rental",
            "case": [11] * 3 + [19] * 3,
            "neighbors": [1, 0, 2, 0, 1, 2],
            "jaccard": [0.0, np.nan, 0.5, np.nan, 0.0, 1.0],
        }
    )
    summary = paired_review(data)
    row = summary[(summary.tier == "all") & (summary.period == "겨울")].iloc[0]
    assert row.both == row.only_11 == row.only_19 == row.samples == 1
    assert row.j11 == 0.5 and row.j19 == 1.0
    with pytest.raises(ValueError, match="모집단"):
        paired_review(data.iloc[:-1])


def test_experiment_outputs_and_exclusions(tmp_path):
    hourly, trips, out = (tmp_path / name for name in ("hours", "trips", "out"))
    hourly.mkdir()
    trips.mkdir()
    hm = {"region": "daejeon", "timezone": "Asia/Seoul", "outputs": {}}
    tm = {
        "region": "daejeon",
        "citywide_no_rentals_12h_kst_half_open": [
            ["2022-08-01 08:00", "2022-08-02 00:00"]
        ],
        "outputs": {},
    }
    for m in pd.period_range("2022-08", "2022-09", freq="M"):
        ids = ["ST0000", "ST0003", "ST0010", "ST0042"]
        times = pd.date_range(m.start_time, periods=m.days_in_month * 24, freq="h")
        df = pd.MultiIndex.from_product(
            [ids, times], names=["station_no", "hour_start_kst"]
        ).to_frame(index=False)
        df["recorded_slots"] = 6
        for v in ["v0", "v3", "v4"]:
            df["rental_count_" + v] = np.where(
                df.station_no == "ST0042", 0, df.hour_start_kst.dt.hour
            )
            df["return_count_" + v] = 6
            if v != "v0":
                df["estimated_zero_slots_" + v] = 0
        hp = hourly / f"{m}.parquet"
        df.to_parquet(hp, index=False)
        hm["outputs"][hp.name] = {
            "sha256": checksum(hp),
            "rows": len(df),
            "cutoff_exclusive_kst": (m + 1).start_time.isoformat(),
        }
        tp = trips / hp.name
        pd.DataFrame(
            {
                "station_no": ids,
                "bucket_start_kst": times[:4],
                "rental_count": 400,
                "return_count": 2,
            }
        ).to_parquet(tp, index=False)
        tm["outputs"][str(m)] = {"sha256": checksum(tp), "rows": 4}
        hm["outputs"][hp.name]["trip_checksums"] = {str(m): checksum(tp)}
    for root, meta in [(hourly, hm), (trips, tm)]:
        (root / "manifest.json").write_text(json.dumps(meta), encoding="utf8")
    run(hourly, trips, out, "2022-09", "2022-10")
    report = pd.read_csv(out / "summary.csv")
    assert len(report) == 80 and (report.stations == 3).all()
    aggregate = pd.read_csv(out / "aggregate.csv")
    assert len(aggregate) == 160
    all_rentals = aggregate[
        (aggregate.tier == "all") & (aggregate.direction == "rental")
    ]
    assert all_rentals.mapped.eq(4).all() and all_rentals.stable_samples.eq(2).all()
    html = (out / "report.html").read_text(encoding="utf8")
    assert "__RECORDS__" not in html and "2022-10" in html and "전체 기간" in html
    assert report[report.month == "2022-09"].stability.isna().all()
    assert (
        report[(report.month == "2022-10") & (report.direction == "rental")]
        .stability.eq(1)
        .all()
    )
    s = pd.read_parquet(out / "2022-09/station_metrics.parquet")
    assert set(s.station_no) == set(ids[1:]) and s.daily_trips.eq(0).all()
    review = tmp_path / "review"
    run(hourly, trips, review, "2022-09", "2022-10", review=True)
    subset = pd.read_csv(review / "summary.csv")
    assert len(subset) == 8
    pd.testing.assert_frame_equal(
        subset, report[report.case.isin([11, 19])].reset_index(drop=True)
    )
    for month in ("2022-09", "2022-10"):
        for name in ("neighbors.parquet", "station_metrics.parquet"):
            expected = pd.read_parquet(out / month / name)
            pd.testing.assert_frame_equal(
                pd.read_parquet(review / month / name),
                expected[expected.case.isin([11, 19])].reset_index(drop=True),
            )
    with pytest.raises(FileExistsError):
        run(hourly, trips, out, "2022-09", "2022-10")
    with pytest.raises(ValueError, match="학습 기간"):
        run(hourly, trips, out, "2025-07", "2025-07")
    hm["outputs"][hp.name]["trip_checksums"]["2022-09"] = "outdated"
    (hourly / "manifest.json").write_text(json.dumps(hm), encoding="utf8")
    for review in (False, True):
        with pytest.raises(ValueError, match="거래 판본"):
            run(hourly, trips, tmp_path / "stale", "2022-10", "2022-10", review=review)
    hm["outputs"][hp.name]["trip_checksums"]["2022-09"] = checksum(tp)
    (hourly / "manifest.json").write_text(json.dumps(hm), encoding="utf8")
    original = hp.read_bytes()
    hp.write_bytes(b"broken")
    with pytest.raises(ValueError, match="해시"):
        run(hourly, trips, tmp_path / "bad", "2022-09", "2022-10")
    assert not (tmp_path / "bad").exists()
    hp.write_bytes(original)
    run(hourly, trips, tmp_path / "bad", "2022-09", "2022-10")
    assert (tmp_path / "bad/report.html").is_file()
