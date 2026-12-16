import json
from datetime import date
from types import SimpleNamespace

import duckdb
import pandas as pd
import pytest

from ai_backend.features.dataset_catalog import feature_profile, profile_label
from ai_backend.preprocessing.tashu_10min import INTERNAL
from ai_backend.training.daejeon_policy import BASES
from ai_backend.training.daejeon_targets import merge_windows, policy_inputs
from ai_backend.training.model_c_data import (
    feature_columns,
    stage_month,
    validate_target_basis,
)
from ai_backend.training.model_c_preparation import prepare_model_c_data


def sample(root, month, policy):
    profile = feature_profile((), station_identity=True, target_policy=policy)
    folder = root / profile / month
    folder.mkdir(parents=True)
    start = date.fromisoformat(month + "-01")
    end = start.replace(month=start.month + 1)
    features = folder / "features.parquet"
    targets = folder / "targets.parquet"
    baseline = folder / "baseline.parquet"
    with duckdb.connect() as db:
        # 07:00의 첫 반쪽은 추정 0 → 기록 1 → 추정 0, 두 번째는 세 칸 모두 기록.
        db.execute(
            """CREATE TEMP TABLE eligible_slots AS
            SELECT 'ST0003' AS station_no, ?::DATE + INTERVAL '7 hours' + i*INTERVAL '10 minutes' AS t,
                   if(i IN (0,2),0,1) AS rentals, if(i IN (0,2),0,2) AS returns,
                   i IN (0,2) AS estimated
            FROM range(6) s(i)""",
            [start],
        )
        db.execute(
            """COPY (SELECT station_no, t AS prediction_at_kst, 'DJ_1' AS model_station_id,
                           hour(t) AS hr FROM eligible_slots) TO ? (FORMAT PARQUET)""",
            [str(features)],
        )
        db.execute(
            """COPY (SELECT station_no,t AS prediction_at_kst,
                   if(minute(t)=30,3,NULL) AS target_rental_0_30,
                   if(minute(t)=30,6,NULL) AS target_return_0_30,
                   if(minute(t)=0,3,NULL) AS target_rental_30_60,
                   if(minute(t)=0,6,NULL) AS target_return_30_60
                   FROM eligible_slots WHERE minute(t) IN (0,30)) TO ? (FORMAT PARQUET)""",
            [str(baseline)],
        )
        merge_windows(db, baseline, targets, start, end, policy)
    (folder / "manifest.json").write_text(
        json.dumps(
            {
                "target_basis": BASES[policy],
                "target_policy": policy,
                "zero_rule": "daejeon_v4_month_end_v1",
                "estimated_weight": 0.5 if policy == "C" else 1.0,
            }
        ),
        "utf8",
    )
    return features, targets


def test_preserve_observed_and_weight_only_the_estimated_half(tmp_path):
    results = {}
    for policy in ("B", "C"):
        f, t = sample(tmp_path, "2025-03", policy)
        rows = pd.read_parquet(t).set_index("prediction_at_kst").sort_index()
        results[policy] = rows
        first = rows.loc["2025-03-01 07:00"]
        assert (first.target_rental_0_30, first.target_return_0_30) == (1, 2)
        assert (first.target_rental_30_60, first.target_return_30_60) == (3, 6)
        assert (first.estimated_slots_0_30, first.estimated_slots_30_60) == (2, 0)
        assert first.weight_0_30 == (1 if policy == "B" else 0.5)
        assert first.weight_30_60 == 1
        assert pd.isna(rows.loc["2025-03-01 07:10", "weight_30_60"])
        assert pd.isna(rows.loc["2025-03-01 07:10", "target_return_30_60"])
        assert feature_columns([f]) == ("model_station_id", "hr")
        assert policy in profile_label(t.parent.parent.name)
    pd.testing.assert_frame_equal(
        results["B"].filter(regex="^target_"), results["C"].filter(regex="^target_")
    )
    assert (
        len(
            {feature_profile((), station_identity=True, target_policy=p) for p in BASES}
        )
        == 3
    )


def test_weighted_batches_and_policy_guards(tmp_path):
    sources = {m: sample(tmp_path, m, "C") for m in ("2025-03", "2025-04")}
    profile = sources["2025-03"][0].parent.parent.name
    with prepare_model_c_data(
        tmp_path, profile, sources, ("2025-03",), ("2025-04",), threads=1
    ) as data:
        for direction in ("rental", "return"):
            with data.weighted_matrix(direction + "_0_30") as (_, labels, weights):
                assert sorted(weights.tolist()) == [0.5, 0.5, 0.5, 1.0]
                assert len(labels) == 4
            with data.weighted_matrix(direction + "_30_60") as (_, labels, weights):
                assert weights.tolist() == [1.0]
    other = sample(tmp_path, "2025-04", "B")
    with pytest.raises(ValueError, match="정답 기준이 다른"):
        validate_target_basis({**sources, "2025-04": other}, tuple(sources))
    f, t = sources["2025-03"]
    frame = pd.read_parquet(t)
    frame["weight_0_30"] = 1.0
    frame.to_parquet(t, index=False)
    with duckdb.connect() as db, pytest.raises(ValueError, match="가중치"):
        stage_month(
            db,
            (f, t),
            tmp_path / "staged.parquet",
            "2025-03",
            date(2025, 4, 1),
            feature_columns([f]),
        )


def test_policy_manifest_rejects_changed_weight(tmp_path):
    f, t = sample(tmp_path, "2025-03", "C")
    path = t.with_name("manifest.json")
    info = json.loads(path.read_text("utf8"))
    info["estimated_weight"] = 1.0
    path.write_text(json.dumps(info), "utf8")
    with pytest.raises(ValueError, match="정답 기준"):
        validate_target_basis({"2025-03": (f, t)}, ("2025-03",))


@pytest.mark.parametrize(
    "month,expected",
    [
        ("2025-04", "2025-05"),
        ("2025-06", "2025-06"),
        ("2025-12", "2025-12"),
        ("2026-06", "2026-06"),
    ],
)
def test_status_inputs_stop_at_split(tmp_path, month, expected):
    folder = tmp_path / "regions/daejeon/processed/bike/rental_10min"
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_text(
        json.dumps(
            {
                "region": "daejeon",
                "range": ["2022-08", "2026-10"],
                "excluded_if_either_station": list(INTERNAL),
            }
        ),
        "utf8",
    )
    inputs = SimpleNamespace(start=date.fromisoformat(month + "-01"), files={})
    with pytest.raises(ValueError, match="내부 ID"):
        policy_inputs(tmp_path, inputs)
    inputs.files["station_identity"] = ()
    assert policy_inputs(tmp_path, inputs)[-1].stem == expected
