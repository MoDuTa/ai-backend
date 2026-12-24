import hashlib
import json
from datetime import datetime, timedelta

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ai_backend.training.model_c_metrics import ScoringFeatures, evaluate_months
from ai_backend.training.model_catalog import read_report
from ai_backend.training.prediction_horizons import PredictionHorizon


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_common_demand_samples_use_full_past_windows_and_station_identity(
    tmp_path, region
):
    horizon = PredictionHorizon(120)
    month = "2025-02"
    bike = (
        tmp_path / "regions/daejeon/processed/bike"
        if region == "daejeon"
        else tmp_path / "processed/bike/seoul"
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
    scoring = ScoringFeatures(
        "x.dummy",
        "",
        1,
        lambda batch: {key: np.full(batch.num_rows, 9) for key in horizon.targets},
    )
    files = {month: staged}
    with duckdb.connect() as db:
        report = evaluate_months(
            db,
            files,
            files,
            (month,),
            scoring,
            None,
            drive_root=tmp_path,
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
    assert baseline["rental_0_30"]["methods"]["model"]["samples"] == 1
    assert baseline["rental_0_30"]["methods"]["model"]["candidate_samples"] == 2
    assert baseline["rental_0_30"]["methods"]["historical_mean"]["mae"] == 6
    assert baseline["rental_0_30"]["mae_improvement_pct"]["historical_mean"] == 50
    assert baseline["rental_0_60"]["methods"]["historical_mean"]["mae"] == 12
    assert baseline["rental_0_120"]["methods"]["historical_mean"]["mae"] == 24
    assert baseline["return_0_120"]["methods"]["historical_mean"]["mae"] == 36
