import hashlib
import json
from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ai_backend.preprocessing.publication import PENDING
from ai_backend.training.build_targets import RECORDED_TARGET_BASIS
from ai_backend.training.demand_baselines import demand_history
from ai_backend.training.evaluation_context import (
    FLOW_SCORING_VERSION,
    comparison_context_from_references,
)
from ai_backend.training.model_c_metrics import ScoringFeatures, evaluate_months
from ai_backend.training.model_catalog import ModelRun, read_report
from ai_backend.training.model_trends import timeline
from ai_backend.training.prediction_horizons import PredictionHorizon


@pytest.mark.parametrize(
    "region, matches, release_issue",
    [
        ("seoul", True, None),
        ("daejeon", True, None),
        ("daejeon", False, None),
        ("daejeon", None, None),
        ("daejeon", True, "replaced_history"),
        ("daejeon", True, "wrong_identity"),
        ("daejeon", True, "missing_month"),
        ("daejeon", True, "missing_history_file"),
        ("daejeon", True, "missing_release"),
        ("daejeon", True, "invalid_release"),
        ("daejeon", True, "pending"),
        ("daejeon", True, "pending_during_scoring"),
        ("daejeon", True, "wrong_region"),
        ("daejeon", True, "outside"),
        ("daejeon", True, "restricted"),
        ("daejeon", True, "linked_folder"),
        ("daejeon", True, "linked_pending"),
        ("daejeon", True, "linked_ok"),
    ],
)
def test_common_demand_samples_use_full_past_windows_and_station_identity(
    tmp_path, monkeypatch, region, matches, release_issue
):
    horizon = PredictionHorizon(120)
    month = "2025-02"
    drive = tmp_path / "drive"
    bike = (
        drive / "regions/daejeon/processed/bike"
        if region == "daejeon"
        else drive / "processed/bike/seoul"
    )
    rentals = bike / "rental_10min"
    rentals.mkdir(parents=True)
    old, station, other = (
        ("ST0001", "ST0002", "ST0099") if region == "daejeon" else ("001", "1", "99")
    )
    if region == "daejeon":
        identity = bike / "station_identity_v1" / "station_identity.parquet"
        identity.parent.mkdir()
        pq.write_table(
            pa.table(
                {
                    "station_no": [old, station],
                    "snapshot_month": ["2024-12", "2025-01"],
                    "model_station_id": ["location", "location"],
                }
            ),
            identity,
        )
        if matches is not None:
            digest = (
                hashlib.sha256(identity.read_bytes()).hexdigest()
                if matches
                else "0" * 64
            )
            (tmp_path / "manifest.json").write_text(
                json.dumps(
                    {
                        "station_identity": {"version": "station_rekey_v1"},
                        "source_versions": [
                            {
                                "path": identity.relative_to(drive).as_posix(),
                                "sha256": digest,
                            }
                        ],
                    }
                ),
                encoding="utf8",
            )
        identity.with_name("manifest.json").write_text(
            json.dumps(
                {
                    "outputs": {
                        identity.name: {
                            "sha256": hashlib.sha256(identity.read_bytes()).hexdigest()
                        }
                    }
                }
            ),
            encoding="utf8",
        )

    def write_history(month, day, number, rate, bins):
        start = datetime.fromisoformat(day + "T08:00")
        pq.write_table(
            pa.table(
                {
                    "station_no": [number] * bins,
                    "bucket_start_kst": [
                        start + timedelta(minutes=i * 10) for i in range(bins)
                    ],
                    "rental_count": [rate] * bins,
                    "return_count": [0] * bins,
                }
            ),
            rentals / f"{month}.parquet",
        )

    write_history("2024-12", "2024-12-30", old, 1, 12)
    write_history("2025-01", "2025-01-06", station, 3, 6)
    if region == "daejeon" and release_issue != "missing_release":
        release = bike / "station_rekey_v1" / "manifest.json"
        release.parent.mkdir()
        info = {
            "region": "seoul" if release_issue == "wrong_region" else "daejeon",
            "identity_sha256": hashlib.sha256(identity.read_bytes()).hexdigest(),
            "trip_checksums": {
                p.stem: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in rentals.glob("*.parquet")
            },
        }
        if release_issue == "wrong_identity":
            info["identity_sha256"] = "0" * 64
        elif release_issue == "missing_month":
            del info["trip_checksums"]["2024-12"]
        elif release_issue == "invalid_release":
            info["trip_checksums"] = None
        release.write_text(json.dumps(info), encoding="utf8")
        if release_issue == "pending":
            (release.parent / PENDING).touch()
        if release_issue in {"outside", "restricted", "linked_folder", "linked_pending", "linked_ok"}:
            # Windows에서도 링크 생성 권한 없이 실제 연결 대상 경로를 모사한다.
            folder = "dem" if release_issue == "restricted" else "versions"
            target = (tmp_path if release_issue == "outside" else drive) / folder / "rekey.json"
            target.parent.mkdir()
            target.write_bytes(release.read_bytes())
            if release_issue == "linked_ok":
                # 평가 기록에 실제 연결 대상의 해시가 남아야 한다.
                release.write_text("{}", encoding="utf8")
            if release_issue == "linked_pending":
                (target.parent / PENDING).touch()
            resolve = Path.resolve

            def redirected(path, *args, **kwargs):
                if path == release.parent and release_issue == "linked_folder":
                    path = target.parent
                elif path == release:
                    path = target
                return resolve(path, *args, **kwargs)

            monkeypatch.setattr(Path, "resolve", redirected)
        if release_issue == "missing_history_file":
            # 명세의 체크섬은 그대로 두고 첫 평가 전에 한 달만 동기화되지 않은 상황.
            (rentals / "2024-12.parquet").unlink()
        if release_issue == "replaced_history":
            # 평가 전에만 실적을 바꿔도 평가 전후 파일 해시는 동일하다.
            write_history("2025-01", "2025-01-06", station, 8, 6)
    # 평가 월 실적은 과거 평균에 노출되지 않는다.
    write_history("2025-02", "2025-02-03", station, 120, 12)
    staged = tmp_path / "evaluation.parquet"
    pq.write_table(
        pa.table(
            {
                "station_no": [station, other],
                "prediction_at_kst": [datetime(2025, 2, 3, 8)] * 2,
                "dummy": [0, 0],
                **{key: [12, 100] for key in horizon.target_columns},
            }
        ),
        staged,
    )

    def predict(batch):
        if release_issue == "pending_during_scoring":
            (release.parent / PENDING).touch()
        return {key: np.full(batch.num_rows, 9) for key in horizon.targets}

    scoring = ScoringFeatures("x.dummy", "", 1, predict)
    files = {month: staged}
    with duckdb.connect() as db:
        report = evaluate_months(
            db,
            files,
            files,
            (month,),
            scoring,
            None,
            drive_root=drive,
            include_inventory=False,
            demand_region=region,
            horizon=horizon,
        )

    path = tmp_path / "metrics.json"
    path.with_name("manifest.json").write_text(
        json.dumps({"region": region}), encoding="utf8"
    )
    path.write_text(json.dumps(report, allow_nan=False), encoding="utf8")
    restored = read_report(path, "features-base", region=region)
    assert (
        restored["demand_comparison"]["monthly"][month]
        == report["demand_comparison"]["monthly"][month]
    )
    baseline = restored["demand_comparison"]["overall"]
    assert report["overall"]["rental_0_30"]["samples"] == 2
    assert report["overall"]["rental_0_30"]["mae"] == 47
    if not matches or release_issue not in (None, "linked_ok"):
        assert month in report["demand_comparison"]["notes"]
        if release_issue == "missing_history_file":
            assert "누락" in report["demand_comparison"]["notes"][month]
        assert baseline["rental_0_30"]["mae_improvement_pct"]["historical_mean"] is None
        assert baseline["rental_0_30"]["methods"]["model"]["samples"] == 0
        assert baseline["rental_0_30"]["methods"]["historical_mean"]["mae"] is None
        return
    if region == "daejeon":
        source = target if release_issue == "linked_ok" else release
        assert report["demand_comparison"]["inputs"][month]["rekey_manifest"] == (
            hashlib.sha256(source.read_bytes()).hexdigest()
        )
    for key in ("version", "inputs"):
        assert restored["demand_comparison"][key] == report["demand_comparison"][key]
    assert baseline["rental_0_30"]["methods"]["model"]["samples"] == 1
    assert baseline["rental_0_30"]["methods"]["model"]["candidate_samples"] == 2
    assert baseline["rental_0_30"]["methods"]["historical_mean"]["mae"] == 6
    assert baseline["rental_0_30"]["mae_improvement_pct"]["historical_mean"] == 50
    assert baseline["rental_0_60"]["methods"]["historical_mean"]["mae"] == 12
    assert baseline["rental_0_120"]["methods"]["historical_mean"]["mae"] == 24
    assert baseline["return_0_120"]["methods"]["historical_mean"]["mae"] == 36


def test_paired_trend_checks_the_saved_history_behind_identical_baseline_scores(
    tmp_path,
):
    horizon = PredictionHorizon(30)
    month, history_month = "2025-03", "2025-02"
    staged = tmp_path / "eval.parquet"
    pq.write_table(
        pa.table(
            {
                "station_no": ["1", "2"],
                "prediction_at_kst": [datetime(2025, 3, 3, 8)] * 2,
                "prediction": [1, 3],
                **{key: [1, 1] for key in horizon.target_columns},
            }
        ),
        staged,
    )
    files = {month: staged}
    scoring = ScoringFeatures(
        "x.prediction",
        "",
        1,
        lambda batch: {key: batch["prediction"].to_numpy() for key in horizon.targets},
    )

    def evaluate(station):
        pq.write_table(
            pa.table(
                {
                    "station_no": [station] * 3,
                    "bucket_start_kst": [
                        datetime(2025, 2, 3, 8, m) for m in (0, 10, 20)
                    ],
                    "rental_count": [0] * 3,
                    "return_count": [0] * 3,
                }
            ),
            tmp_path / f"{history_month}.parquet",
        )
        with duckdb.connect() as db:
            return evaluate_months(
                db,
                files,
                files,
                (month,),
                scoring,
                None,
                rental_dir=tmp_path,
                include_inventory=False,
                demand_region="seoul",
                horizon=horizon,
            )

    def save_run(day, report):
        run_id = f"run-202612{day:02d}-110000-lightgbm"
        folder = tmp_path / run_id
        folder.mkdir()
        references = [
            {
                "context": "validation",
                "name": f"features-base/{month}",
                "sha256": hashlib.sha256(staged.read_bytes()).hexdigest(),
            }
        ]
        context = comparison_context_from_references(
            region="seoul",
            profile="features-base",
            target_basis=RECORDED_TARGET_BASIS,
            evaluation_kind="training_validation",
            references=references,
        )
        manifest = {
            "run_id": run_id,
            "region": context["region"],
            "profile": context["profile"],
            "target_basis": context["target_basis"],
            "evaluation_kind": context["evaluation_kind"],
            "scoring_version": FLOW_SCORING_VERSION,
            "datasets": references,
            "validation_months": [month],
            "max_minutes": horizon.max_minutes,
        }
        (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        path = folder / "metrics.json"
        path.write_text(
            json.dumps(
                {
                    **report,
                    "evaluation_kind": context["evaluation_kind"],
                    "comparison_context": context,
                },
                allow_nan=False,
            ),
            encoding="utf-8",
        )
        model = ModelRun(
            folder,
            "로컬",
            "lightgbm",
            "features-base",
            ("prediction",),
            (history_month,),
            (month,),
            {},
            manifest,
        )
        return model, read_report(path, model.profile)

    first = evaluate("1")
    second = evaluate("2")  # The same baseline score now covers a different station.
    old_version = deepcopy(first)
    old_version["demand_comparison"]["version"] = "recorded_56d_v3"
    legacy = deepcopy(second)
    legacy["demand_comparison"].pop("inputs")
    invalid = deepcopy(second)
    invalid["demand_comparison"]["inputs"][month][history_month] = "incomplete"
    records = [
        save_run(day, report)
        for day, report in enumerate(
            (first, first, second, old_version, legacy, invalid), 1
        )
    ]
    for flow in ("rental", "return"):
        for metric in ("mae", "rmse"):
            a, repeat, b, earlier, old, malformed = timeline(
                records, "seoul", flow, 30, metric, paired=True
            )
            assert (a.score, b.score) == (0, 2)
            assert a.samples == b.samples == 1
            assert a.baseline == b.baseline == 1
            assert a.cohort and a.cohort == repeat.cohort
            assert len({a.cohort, b.cohort, earlier.cohort}) == 3
            assert b.cohort and earlier.cohort
            assert old.score == malformed.score == 2
            assert old.cohort is None and malformed.cohort is None
    unpaired = timeline(records, "seoul", "rental", 30, "mae")
    assert unpaired[0].cohort and len({point.cohort for point in unpaired}) == 1


def test_history_window_includes_exact_start_and_exact_cutoff(tmp_path):
    def write(month, first_slots):
        times = [
            datetime.fromisoformat(first) + timedelta(minutes=10 * i)
            for first, count in first_slots
            for i in range(count)
        ]
        path = tmp_path / f"{month}.parquet"
        pq.write_table(
            pa.table(
                {
                    "station_no": ["1"] * len(times),
                    "bucket_start_kst": times,
                    "rental_count": [1] * len(times),
                    "return_count": [0] * len(times),
                }
            ),
            path,
        )
        return path

    files = {
        "2024-12": write("2024-12", [("2024-12-06T23:50", 4)]),
        "2025-01": write("2025-01", [("2025-01-31T22:00", 12)]),
    }
    with (
        duckdb.connect() as db,
        demand_history(db, files, "2025-02", PredictionHorizon(120)),
    ):
        scores = dict(
            db.execute("""
            SELECT (weekday, slot), (rental_0_30, rental_0_120)
            FROM demand_history
        """).fetchall()
        )
    assert (5, 143) in scores  # 금요일 23:50은 1월 자료의 마지막 관측으로도 등장한다.
    assert scores[5, 143] == (None, None)
    assert scores[6, 0] == (3, None)
    assert scores[5, 132] == (3, 12)
    assert scores[5, 133] == (3, None)


def test_shifted_windows_filter_prediction_time_before_weekly_average(tmp_path):
    # 2월 기준 56일 시작은 12/7 토요일 00:00. 직전 금요일 예측은
    # 12/7 자정 실적을 쓸 수 없지만 다음 주 금요일 예측은 유효하다.
    horizon = PredictionHorizon(120)
    start = datetime(2024, 12, 7)
    pq.write_table(
        pa.table(
            {
                "station_no": ["1"] * 24,
                "bucket_start_kst": [
                    start + timedelta(weeks=week, minutes=10 * i)
                    for week in (0, 1)
                    for i in range(12)
                ],
                "rental_count": [1] * 12 + [3] * 12,
                "return_count": [2] * 12 + [4] * 12,
            }
        ),
        tmp_path / "2024-12.parquet",
    )
    month = "2025-02"
    staged = tmp_path / "evaluation.parquet"
    midnight = datetime(2025, 2, 8)
    pq.write_table(
        pa.table(
            {
                "station_no": ["1"] * 3,
                "prediction_at_kst": [
                    midnight - timedelta(minutes=offset) for offset in (60, 30, 0)
                ],
                "dummy": [0] * 3,
                **{key: [0] * 3 for key in horizon.target_columns},
                "target_rental_30_60": [0, 9, 6],
                "target_return_30_60": [0, 12, 9],
                "target_rental_60_120": [18, 18, 12],
                "target_return_60_120": [24, 24, 18],
            }
        ),
        staged,
    )
    scoring = ScoringFeatures(
        "x.dummy", "", 1, lambda b: {k: np.zeros(b.num_rows) for k in horizon.targets}
    )
    with duckdb.connect() as db:
        report = evaluate_months(
            db,
            {month: staged},
            {month: staged},
            (month,),
            scoring,
            None,
            rental_dir=tmp_path,
            include_inventory=False,
            demand_region="seoul",
            horizon=horizon,
        )
    overall = report["demand_comparison"]["overall"]
    # 23:30 → 00:00은 두 번째 주만, 00:00 → 00:30은 두 주 모두 사용한다.
    for direction in ("rental", "return"):
        for interval, count in (("30_60", 2), ("60_120", 3)):
            score = overall[f"{direction}_{interval}"]["methods"]["historical_mean"]
            assert score["samples"] == count
            assert score["mae"] == 0
    assert overall["rental_0_30"]["methods"]["historical_mean"]["mae"] == 6
