import json

import numpy as np
import pandas as pd
import pytest

from ai_backend.features.data_versions import checksum
from ai_backend.preprocessing.daejeon_rental_status import (
    DAY,
    LOOKBACK,
    bracket_distance,
    candidates,
    day_profiles,
    reference_days,
    run,
)
from ai_backend.preprocessing.tashu_10min import INTERNAL


def test_cutoff_reference_days_and_tier_boundaries():
    n = LOOKBACK + 31
    valid = np.ones(n * DAY, dtype=bool)
    refs = list(reference_days(valid))
    for i, (days, weekly) in enumerate(refs):
        d = LOOKBACK + i
        assert len(set(days)) == 56 and len(set(weekly)) == 8
        assert d not in days and d not in weekly
        assert max(days + weekly) <= min(d + 28, n - 1)
        assert all((w - d) % 7 == 0 for w in weekly)
    assert sum(j > LOOKBACK for j in refs[0][1]) == 4
    assert all(j < n - 1 for j in refs[-1][1])
    valid[(n - 8) * DAY] = False
    days, weekly = list(reference_days(valid))[-1]
    assert n - 8 not in days + weekly
    daily = np.repeat(np.array([[9], [10], [49], [50]]), n, axis=1)
    daily[:, -1] = 500
    tier, active, threshold = day_profiles(daily, np.full((2, n, DAY), 50), valid)
    assert tier[:, -1].tolist() == [0, 1, 1, 2]
    assert active[:, -1].tolist() == [56] * 4
    assert np.all(threshold == 5)
    valid[: LOOKBACK * DAY] = False
    tier, _, threshold = day_profiles(daily, np.full((2, n, DAY), 50), valid)
    assert (tier == 3).all() and np.isinf(threshold).all()


def test_same_slot_is_excluded_and_outage_breaks_search():
    seen = np.array([[1, 0, 1, 0, 0, 1]], dtype=bool)
    valid = np.ones(6, dtype=bool)
    dist = bracket_distance(seen, valid)[0]
    assert dist[1:5].tolist() == [1, 3, 2, 2]
    valid[3] = False
    assert bracket_distance(seen, valid)[0, 4] > 6


def test_tier_distance_limits_and_activity_floor():
    n = LOOKBACK + 1
    start = LOOKBACK * DAY
    counts = np.zeros((2, 6, n * DAY), dtype=int)
    # 등급별 활동일 하한과 하루 미달인 경우를 비교한다.
    for i, h in enumerate([72, 72, 36, 36, 18, 18]):
        counts[0, i, start + 60 - h] = counts[0, i, start + 60 + h] = 1
    profiles = (
        np.repeat([0, 1, 2], 2)[:, None],
        np.array([[28], [27], [42], [41], [49], [48]]),
        np.ones((2, DAY)),
    )
    _, rules = candidates(
        counts, np.ones(n * DAY, dtype=bool), np.full((2, n, DAY), 100), profiles
    )
    assert rules["V3"][:, 60].all()
    assert not rules["V3"][:, 61].any()
    assert rules["V4"][:, 60].tolist() == [True, False] * 3
    assert rules["V1"][:, 60].sum() == 2
    assert rules["V2"][:, 60].sum() == 4


def test_single_hidden_event_is_removed_from_city_counts():
    n = LOOKBACK + 1
    counts = np.zeros((2, 1, n * DAY), dtype=int)
    counts[0, 0, -5:-2] = 1
    city = np.ones((2, n, DAY), dtype=int)
    profiles = (np.array([[0]]), np.array([[56]]), np.ones((2, DAY)))
    valid = np.ones(n * DAY, dtype=bool)
    seen, rules = candidates(counts, valid, city, profiles)
    assert seen[0, -4] and not rules["V4"][0, -4]
    city[0, -1, -4] += 1
    _, rules = candidates(counts, valid, city, profiles)
    assert rules["V4"][0, -4]
    counts[0, 0, -4] = 0
    city[0, -1, -4] -= 1
    seen, masked = candidates(counts, valid, city, profiles)
    assert not seen[0, -4] and masked["V4"][0, -4]


def test_monthly_export_excludes_outages_and_preserves_observations(tmp_path):
    entries = {}
    for m in ("2024-01", "2024-02", "2024-03"):
        dates = pd.date_range(m + "-01", pd.Period(m).end_time, freq="10min")
        frame = pd.DataFrame(
            {
                "station_no": "ST0003",
                "bucket_start_kst": dates,
                "rental_count": 1,
                "return_count": 1,
            }
        )
        if m == "2024-03":
            frame = pd.concat(
                [
                    frame,
                    pd.DataFrame(
                        {
                            "station_no": "ST0004",
                            "bucket_start_kst": dates[[2, 4, 6]],
                            "rental_count": 0,
                            "return_count": 1,
                        }
                    ),
                ]
            )
        path = tmp_path / f"{m}.parquet"
        frame.to_parquet(path, index=False)
        entries[m] = {"sha256": checksum(path), "rows": len(frame)}
    meta = {
        "region": "daejeon",
        "range": ["2024-01", "2024-03"],
        "excluded_if_either_station": INTERNAL,
        "outputs": entries,
        "citywide_no_rentals_12h_kst_half_open": [
            ["2024-03-01 00:50", "2024-03-01 01:00"]
        ],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
    output = tmp_path / "out"
    output.mkdir()
    (output / ".daejeon_status.lock").touch()
    (output / ".publish.lock").touch()
    summary = run(tmp_path, output, "2024-03", "2024-03")
    assert summary.filled_pct.between(0, 100).all()
    result = pd.read_parquet(output / "2024-03.parquet")
    b = result.loc[result.station_no == "ST0004"].reset_index(drop=True)
    assert b.status_v3.iloc[2:7].tolist() == [
        "observed",
        "estimated_zero",
        "observed",
        "unknown",
        "observed",
    ]
    assert b.status_v4[3] == "unknown" and pd.isna(b.rental_count_v4[3])
    assert (
        b.rental_count_v3[3] == b.rental_count_v3[2] == 0 and b.return_count_v3[2] == 1
    )
    assert pd.isna(b.rental_count_v3[5])
    with pytest.raises(FileExistsError):
        run(tmp_path, output, "2024-03", "2024-03")
