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
                "region": "daejeon",
                "include_estimated_zeros": True,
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
    sources = {m: sample(tmp_path, m, "C") for m in ("2025-03", "2025-07")}
    profile = sources["2025-03"][0].parent.parent.name
    with prepare_model_c_data(
        tmp_path,
        profile,
        sources,
        ("2025-03",),
        ("2025-07",),
        threads=1,
        region="daejeon",
    ) as data:
        for direction in ("rental", "return"):
            with data.weighted_matrix(direction + "_0_30") as (_, labels, weights):
                assert sorted(weights.tolist()) == [0.5, 0.5, 0.5, 1.0]
                assert len(labels) == 4
            with data.weighted_matrix(direction + "_30_60") as (_, labels, weights):
                assert weights.tolist() == [1.0]
    other = sample(tmp_path, "2025-07", "B")
    with pytest.raises(ValueError, match="정답 기준이 다른"):
        validate_target_basis({**sources, "2025-07": other}, tuple(sources))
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


@pytest.mark.parametrize("policy", ["B", "C"])
def test_policy_history_round_trip(tmp_path, monkeypatch, policy):
    from ai_backend.training.evaluate_model_c import evaluate_saved_model
    from ai_backend.training.model_catalog import read_model_run, saved_report
    from ai_backend.training.train_model_c import Selection, train_model_c

    monkeypatch.setenv("MODUTA_MLFLOW_DIR", str(tmp_path / "tracking"))
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    for month in ("2025-06", "2025-07"):
        _, target = sample(tmp_path, month, policy)
    profile = target.parent.parent.name
    folder = train_model_c(
        tmp_path,
        tmp_path / "models",
        Selection(profile, ("2025-06",), "2025-07", "2025-07"),
        region="daejeon",
        settings={"rounds": 2, "num_threads": 1},
        require_tracking=True,
    )
    run = read_model_run(folder, "로컬")
    params = json.loads((folder / "run.json").read_bytes())["mlflow"]["params"]
    assert saved_report(run)["target_basis"] == BASES[policy]
    assert run.manifest["target_policy"] == params["target_policy"] == policy
    assert params["target_policy_version"] == "v1"
    assert params["zero_rule"] == "daejeon_v4_month_end_v1"
    assert float(params["estimated_weight"]) == (0.5 if policy == "C" else 1.0)
    report = evaluate_saved_model(
        run, tmp_path, "2025-07", "2025-07", record_to=tmp_path / "models"
    )
    assert report["target_policy"] == policy
    assert report["overall"]["rental_0_30"]["samples"] == 4
    assert report["record_warning"] is None


def test_policy_manifest_rejects_changed_weight(tmp_path):
    f, t = sample(tmp_path, "2025-03", "C")
    path = t.with_name("manifest.json")
    info = json.loads(path.read_text("utf8"))
    info["estimated_weight"] = 1.0
    path.write_text(json.dumps(info), "utf8")
    with pytest.raises(ValueError, match="정답 기준"):
        validate_target_basis({"2025-03": (f, t)}, ("2025-03",))


@pytest.mark.parametrize("policy", ["A", "B", "C"])
def test_third_window_is_independent_and_requires_six_bins(tmp_path, policy):
    baseline = tmp_path / "old.parquet"
    output = tmp_path / "targets.parquet"
    with duckdb.connect() as db:
        # 07:10 기준 08:10~09:10만 합산한다. 09:10의 큰 값은 제외한다.
        db.execute("""CREATE TEMP TABLE eligible_slots AS
            SELECT station_no, TIMESTAMP '2025-06-01 08:10' + i*INTERVAL '10 minutes' AS t,
                   if(estimated,0,if(i=6,100,1)) AS rentals,
                   if(estimated,0,if(i=6,200,2)) AS returns, estimated
            FROM (
              SELECT station_no, i, (station_no='ST0004' AND i=2) OR station_no='ST0006' AS estimated
              FROM (VALUES ('ST0003'),('ST0004'),('ST0005'),('ST0006')) v(station_no)
              CROSS JOIN range(7) s(i)
              WHERE NOT (station_no='ST0005' AND i=3)
            )""")
        db.execute(
            """COPY (SELECT 'ST0005' AS station_no,
               TIMESTAMP '2025-06-01 07:10' AS prediction_at_kst,
               1 AS target_rental_0_30,2 AS target_return_0_30,
               NULL::INT AS target_rental_30_60,NULL::INT AS target_return_30_60)
               TO ? (FORMAT PARQUET)""",
            [str(baseline)],
        )
        estimates = merge_windows(
            db, baseline, output, date(2025, 6, 1), date(2025, 7, 1), policy
        )
    rows = pd.read_parquet(output)
    rows = rows.loc[rows.prediction_at_kst == "2025-06-01 07:10"].set_index(
        "station_no"
    )
    assert not rows.index.has_duplicates
    assert pd.isna(rows.loc["ST0003", "target_rental_0_30"])
    assert rows.loc["ST0003", "target_rental_60_120"] == 6
    assert rows.loc["ST0003", "target_return_60_120"] == 12
    assert rows.loc["ST0005", "target_rental_0_30"] == 1
    assert pd.isna(rows.loc["ST0005", "target_return_60_120"])
    if policy == "A":
        assert set(rows.index) == {"ST0003", "ST0005"}
        assert "weight_60_120" not in rows
        return
    assert rows.loc["ST0004", "target_rental_60_120"] == 5
    assert rows.loc["ST0004", "target_return_60_120"] == 10
    assert rows.loc["ST0004", "estimated_slots_60_120"] == 1
    assert rows.loc["ST0006", "estimated_slots_60_120"] == 6
    assert rows.loc["ST0006", "target_rental_60_120"] == 0
    assert rows.loc["ST0003", "weight_60_120"] == 1
    assert rows.loc["ST0004", "weight_60_120"] == (0.5 if policy == "C" else 1)
    assert pd.isna(rows.loc["ST0005", "weight_60_120"])
    assert estimates["60_120"] == 4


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


def test_six_weighted_models_round_trip(tmp_path, monkeypatch):
    """대전 120분 학습·공유·재검증과 기간 끝의 구간별 가중치 마스킹."""
    from ai_backend.training.evaluate_model_c import evaluate_saved_model
    from ai_backend.training.model_catalog import list_model_runs, saved_report
    from ai_backend.training.prediction_horizons import PredictionHorizon
    from ai_backend.training.train_model_c import Selection, train_model_c
    from ai_backend.ui.model_validation import scan_validation_sources

    monkeypatch.setenv("MODUTA_MLFLOW_DIR", str(tmp_path / "tracking"))
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    horizon = PredictionHorizon(120)
    base = tmp_path / "sets"
    root = horizon.dataset_root(base)
    drive = tmp_path / "drive"
    drive.mkdir()
    sources = {}
    for month, last in (("2025-06", 30), ("2025-07", 31)):
        f, t = sample(root / "regions/daejeon", month, "C")
        sources[month] = (f, t)
        profile = t.parent.parent.name
        frame = pd.read_parquet(f)
        at = pd.Timestamp(f"{month}-{last} 22:00")
        frame["prediction_at_kst"] = [
            at + pd.Timedelta(minutes=m) for m in (-20, -10, 0, 10, 60, 90)
        ]
        frame["hr"] = frame.prediction_at_kst.dt.hour
        frame.to_parquet(f, index=False)
        labels = frame[["station_no", "prediction_at_kst"]].copy()
        for lo, hi in horizon.intervals:
            labels[f"target_rental_{lo}_{hi}"] = [1, 2, 0, 1, 2, 1]
            labels[f"target_return_{lo}_{hi}"] = [2, 1, 0, 1, 2, 1]
            labels[f"estimated_slots_{lo}_{hi}"] = [0, 1, (hi - lo) // 10, 1, 1, 1]
            labels[f"weight_{lo}_{hi}"] = [1.0, 0.5, 0.5, 0.5, 0.5, 0.5]
        labels.to_parquet(t, index=False)
        path = t.with_name("manifest.json")
        meta = json.loads(path.read_bytes())
        meta.update(max_minutes=120, target_columns=horizon.target_columns)
        path.write_text(json.dumps(meta), encoding="utf8")
    with prepare_model_c_data(
        root,
        profile,
        sources,
        ("2025-06",),
        ("2025-07",),
        region="daejeon",
        threads=1,
        horizon=horizon,
    ) as data:
        for direction in ("rental", "return"):
            with data.weighted_matrix(direction + "_60_120") as (_, labels, weights):
                assert sorted(weights.tolist()) == [0.5, 0.5, 1.0]
                assert len(labels) == 3
    events = []
    saved = train_model_c(
        root,
        tmp_path / "models",
        Selection(profile, ("2025-06",), "2025-07", "2025-07", 120),
        region="daejeon",
        settings={"rounds": 2, "num_threads": 1},
        progress=events.append,
        require_tracking=True,
        share_drive=drive,
    )
    assert events[-1].fitted == 6 and events[-1].max_minutes == 120
    [run], skipped = list_model_runs(tmp_path / "empty", drive, region="daejeon")
    assert not skipped and tuple(run.files) == horizon.targets
    assert (
        run.folder
        == drive / "regions/daejeon/models/horizon-120m-v2/lightgbm" / saved.name
    )
    assert run.manifest["target_policy"] == "C"
    assert [run.manifest["training_rows"][k] for k in horizon.targets] == [
        6,
        6,
        5,
        5,
        3,
        3,
    ]
    assert (
        str(root / "regions/daejeon")
        in scan_validation_sources(tmp_path / "empty", base, drive, region="daejeon")[2]
    )
    report = evaluate_saved_model(run, root, "2025-07", "2025-07")
    assert report["selection_score"] == pytest.approx(
        saved_report(run)["selection_score"]
    )
    assert report["overall"]["return_0_120"]["samples"] == 3
    assert "inventory_120" not in report["overall"]
    assert (
        json.loads((saved / "run.json").read_bytes())["mlflow"]["params"]["model_count"]
        == "6"
    )


def test_profile_b_rechecks_older_month_before_remapping(tmp_path):
    from ai_backend.features.data_versions import checksum
    from ai_backend.preprocessing.daejeon_profile_b import status_month

    months = pd.period_range("2025-03", "2025-04", freq="M")
    outputs = {}
    for month in months:
        path = tmp_path / f"{month}.parquet"
        path.write_bytes(b"original")
        outputs[str(month)] = {"sha256": checksum(path)}
    (tmp_path / "2025-03.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="2025-03 대전 10분 실적 판본"):
        status_month(None, tmp_path, months, {"outputs": outputs}, months[-1], tmp_path)


def augmented_example(db, root, monkeypatch, policy, ids, frames, gaps):
    from ai_backend.features.data_versions import checksum
    from ai_backend.preprocessing.daejeon_targets import build_month
    from ai_backend.training import daejeon_targets as targets

    paths, outputs = [], {}
    for month, frame in frames.items():
        path = root / f"{month}.parquet"
        frame.to_parquet(path, index=False)
        outputs[month] = {"sha256": checksum(path), "rows": len(frame)}
        paths.append(path)
    receipt, release = root / "trips.json", root / "release.json"
    receipt.write_text(json.dumps({
        "region": "daejeon", "outputs": outputs, "citywide_no_rentals_12h_kst_half_open": gaps,
    }))
    hashes = {m: row["sha256"] for m, row in outputs.items()}
    release.write_text(json.dumps({"region": "daejeon", "trip_checksums": hashes}))
    monkeypatch.setattr(targets.rekey, "identities", lambda path: ids)
    db.execute("CREATE TABLE gaps(lo TIMESTAMP, hi TIMESTAMP)")
    if gaps:
        db.executemany("INSERT INTO gaps VALUES (?,?)", gaps)
    base = root / "base"
    month = paths[0].stem
    build_month(db, month, paths[0], paths[1] if len(paths) > 1 else None,
                None, base, outputs, identities=ids)
    period = pd.Period(month)
    inputs = SimpleNamespace(
        start=period.start_time.date(), end=(period + 1).start_time.date(),
        files={"station_identity": (None, None, release),
               "rentals": (base / "targets.parquet", base / "manifest.json")},
    )
    out = root / "augmented.parquet"
    targets.write_augmented(db, inputs, (receipt, *paths), policy, out)
    return pd.read_parquet(out).set_index(["station_no", "prediction_at_kst"])


@pytest.mark.parametrize("policy", ["B", "C"])
@pytest.mark.parametrize("begin,known", [("18:10", False), ("12:00", True)])
def test_v4_gap_must_be_known_before_split(tmp_path, monkeypatch, policy, begin, known):
    ids = {m: pd.Series({"ST0003": "A"}).rename_axis("station_no")
           for m in pd.period_range("2025-05", "2025-06", freq="M")}
    data = pd.DataFrame({
        "station_no": "ST0003", "rental_count": 0, "return_count": 1,
        "bucket_start_kst": pd.date_range("2025-06-30 21:00", periods=12, freq="10min"),
    })
    gaps = [["2025-06-30 " + begin, "2025-07-01 06:10"]]
    with duckdb.connect() as db:
        result = augmented_example(db, tmp_path, monkeypatch, policy, ids, {"2025-06": data}, gaps)
    key = ("ST0003", pd.Timestamp("2025-06-30 21:00"))
    if known:
        assert key not in result.index
    else:
        assert result.loc[key, "target_return_60_120"] == 6


@pytest.mark.parametrize("policy", ["A", "B", "C"])
def test_next_month_uses_same_place_after_renumbering(tmp_path, monkeypatch, policy):
    from ai_backend.preprocessing.daejeon_targets import build_month
    from ai_backend.training.prediction_horizons import PredictionHorizon

    ids = {m: pd.Series({"ST0007": "A"}).rename_axis("station_no")
           for m in pd.period_range("2025-02", "2025-03", freq="M")}
    ids[pd.Period("2025-04")] = pd.Series({"ST0007": "B", "ST0008": "A"}).rename_axis("station_no")

    def bins(number, start, size, rentals):
        return pd.DataFrame({
            "station_no": number, "rental_count": rentals, "return_count": 2,
            "bucket_start_kst": pd.date_range(start, periods=size, freq="10min"),
        })

    frames = {
        "2025-03": bins("ST0007", "2025-03-31 23:50", 1, 1),
        "2025-04": pd.concat([bins("ST0007", "2025-04-01", 11, 100),
                              bins("ST0008", "2025-04-01", 11, 1)]),
    }
    with duckdb.connect() as db:
        result = augmented_example(db, tmp_path, monkeypatch, policy, ids, frames, [])
        build_month(db, "2025-03", tmp_path / "2025-03.parquet", tmp_path / "2025-04.parquet",
                    None, tmp_path / "long", {m: {"sha256": "test"} for m in frames},
                    identities=ids, horizon=PredictionHorizon(120))
    prebuilt = pd.read_parquet(tmp_path / "long/targets.parquet").set_index(
        ["station_no", "prediction_at_kst"]
    )
    for frame in (result, prebuilt):
        row = frame.loc[("ST0007", pd.Timestamp("2025-03-31 23:50"))]
        assert [row[f"target_rental_{w}"] for w in ("0_30", "30_60", "60_120")] == [3, 3, 6]
        assert [row[f"target_return_{w}"] for w in ("0_30", "30_60", "60_120")] == [6, 6, 12]


@pytest.mark.parametrize("policy", ["B", "C"])
def test_v4_freezes_month_before_final_split_mask(tmp_path, monkeypatch, policy):
    from ai_backend.preprocessing.daejeon_profile_b import status_month

    ids = {m: pd.Series({"ST0003": "A"}).rename_axis("station_no")
           for m in pd.period_range("2025-02", "2025-03", freq="M")}
    data = pd.DataFrame({
        "station_no": "ST0003", "rental_count": 0, "return_count": 1,
        "bucket_start_kst": pd.date_range("2025-03-31 18:10", periods=12, freq="10min"),
    })
    gaps = [["2025-03-31 18:10", "2025-04-01 06:10"]]
    with duckdb.connect() as db:
        result = augmented_example(db, tmp_path, monkeypatch, policy, ids, {"2025-03": data}, gaps)
        # 프로필에는 3월 이력만 제공하고 같은 V4 판정 결과를 확인한다.
        month = pd.Period("2025-03")
        cache = tmp_path / "profile"
        cache.mkdir()
        status_month(db, tmp_path, {month: ids[month]}, json.loads((tmp_path / "trips.json").read_bytes()),
                     month, cache)
    for path in (tmp_path / "v4.parquet", cache / "2025-03.parquet"):
        status = pd.read_parquet(path).set_index("bucket_start_kst")
        assert status.loc[pd.Timestamp("2025-03-31 18:10"), "return_count_v4"] == 1
    # 6월 말까지 확정된 공백이므로 최종 60~120분 정답에는 포함하지 않는다.
    assert ("ST0003", pd.Timestamp("2025-03-31 17:10")) not in result.index
