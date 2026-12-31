"""운영 회차의 원자료를 월별 학습 변환 결과 및 v1 번호 변환과 대조한다."""

import json
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import duckdb
import pyarrow as pa
import pytest
from pydantic import TypeAdapter

from ai_backend.api.main import unsupported
from ai_backend.api.prediction_input import PredictRequest
from ai_backend.inference.artifacts import Component
from ai_backend.inference.features import FeatureInputs, MissingFeatures, build_features
from ai_backend.inference.releases import Bundle, Release
from ai_backend.inference.station_mapping import infer_mapped
from ai_backend.inference.stations import parse_table
from ai_backend.rebalancing.contracts import Usage

AT = datetime.fromisoformat("2027-01-09T08:00:00+09:00")
END = AT - timedelta(minutes=2)
EXAMPLE = json.loads(
    (Path(__file__).parent / "fixtures/prediction_api_v1.json").read_bytes()
)["full"]["request"]


def sample(columns, *, algorithm="lightgbm", region="seoul", ids=("101",), **meta):
    tenant = "001" if region == "seoul" else "002"
    raw = "stationId,stationNo,centerId,changedAt\n" + "".join(
        f"{n},{n},C01,2026-12-30T00:00:00+09:00\n" for n in ids
    )
    table = parse_table(tenant, AT.date(), raw.encode())
    stations = [
        {**EXAMPLE["stations"][0], "stationId": n, "snapshotAt": END.isoformat()}
        for n in ids
    ]
    request = TypeAdapter(PredictRequest).validate_python(
        {
            **EXAMPLE,
            "baseTime": AT.isoformat(),
            "tenantId": tenant,
            "stations": stations,
            "centers": [{"centerId": "C01", "operationsAvailable": False}],
        }
    )
    ref = {"version": "v1", "sha256": "a" * 64}
    release = Release.model_validate(
        {
            "version": "approved",
            "approved": True,
            "validFrom": AT.isoformat(),
            "validUntil": (AT + timedelta(days=1)).isoformat(),
            "forecast": ref,
            "mileage": ref,
        }
    )
    manifest = {
        "region": region,
        "feature_columns": columns,
        "algorithm": algorithm,
        "category_values": {},
        "categorical": [],
    }
    manifest.update(meta)
    forecast = Component(release.forecast, manifest, {})
    mileage = Component(
        release.mileage, {"spec": {"policy": {"center_ids": ["C01"]}}}, {}
    )
    return (
        request,
        Bundle(region, release, forecast, mileage, table),
        FeatureInputs(region, AT, END, table.digest, "ctx1"),
    )


@pytest.mark.parametrize(
    "algorithm", ["lightgbm", "random_forest", "xgboost", "catboost"]
)
def test_training_transform(algorithm):
    from ai_backend.training.catboost_adapter import _feature_fields
    from ai_backend.training.model_c_data import encoded_sql, install_encoding
    from ai_backend.training.xgboost_adapter import raw_fields

    columns = [
        "holiday_name",
        "station_no",
        "weekday",
        "is_weekend",
        "rental_last_30m",
        "slot_10min",
    ]
    codes = {"station_no": ["103", "101"], "holiday_name": ["가", "대체공휴일"]}
    cats = [*codes, "weekday"]
    req, bundle, source = sample(
        columns,
        algorithm=algorithm,
        ids=("102", "101"),
        category_values=codes,
        categorical=cats,
        category_encoding="utf8_hex_v1",
        category_missing_token="m",
    )
    req.stations[0].rentals[1] = None
    inputs = replace(source, holidays={AT.date(): ("대체공휴일",)})
    result = build_features(req, bundle, inputs)
    assert result.station_numbers == ("101", "102")
    assert result.features.schema.names == columns
    assert result.input_version == "ctx1"
    raw = pa.table(
        {
            "station_no": ["101", "102"],
            "weekday": [6, 6],
            "is_weekend": [True, True],
            "slot_10min": [48, 48],
            "rental_last_30m": [9, None],
            "holiday_name": ["대체공휴일"] * 2,
        }
    )
    with duckdb.connect() as db:
        db.register("input_rows", raw)
        joins = ""
        if algorithm == "catboost":
            fields = _feature_fields(tuple(columns), cats, "utf8_hex_v1")
        elif algorithm == "xgboost":
            fields = raw_fields(tuple(columns), tuple(codes))
        else:
            install_encoding(db, codes)
            fields, joins = encoded_sql(tuple(columns), codes)
        expected = db.sql(
            f"SELECT {fields} FROM input_rows x {joins} ORDER BY x.station_no"
        ).to_arrow_table()
    assert result.features.to_pylist() == expected.to_pylist()


def test_mapping_then_midnight_calendar_and_weather():
    columns = [
        "nx",
        "ny",
        "rack_count",
        "srtm_elevation_m",
        "month_of_year",
        "season",
        "weekday",
        "slot_10min",
        "is_holiday",
        "is_substitute_holiday",
        "temperature_c",
        "precipitation_type",
        "sea_level_pressure_hpa",
        "commute_net_inflow",
        "pf_avg_return_10min",
        "return_last_60m",
    ]
    req, bundle, source = sample(columns)
    at = AT.replace(day=10, hour=0)
    end = at - timedelta(minutes=2)
    hour = at - timedelta(hours=1)
    req = req.model_copy(update={"base_time": at})
    req.stations[0].station_id = "service"
    req.stations[0].snapshot_at = end
    table = parse_table(
        "001",
        AT.date(),
        b"stationId,stationNo,centerId,changedAt\nservice,0101,C01,2027-01-02T00:00:00\n",
    )
    inputs = replace(
        source,
        base_time=at,
        available_at=end,
        station_sha256=table.digest,
        stations={"101": {"nx": 60, "ny": 125, "srtm_elevation_m": 25}},
        holidays={at.date(): ()},
        pressure={hour: 1012},
        weather={
            (60, 125, hour): {"temperature_c": -7, "precipitation_type": 3},
            (60, 125, at): {"temperature_c": 11, "precipitation_type": 0},
        },
        profiles={
            ("101", 7, 0): {"commute_net_inflow": -2, "pf_avg_return_10min": 0.25}
        },
    )

    def infer(mapped, models):
        result = build_features(mapped, models, inputs)
        assert result.station_numbers == ("101",)
        assert result.features.to_pylist() == [
            dict(
                zip(
                    columns,
                    [60, 125, 20, 25, 1, 4, 7, 0, 0, 0, -7, 3, 1012, -2, 0.25, 8],
                    strict=True,
                )
            )
        ]
        return unsupported(mapped)

    assert (
        infer_mapped(req, bundle, table, infer)["stations"][0]["stationId"] == "service"
    )


def test_daejeon_identity_and_profile():
    req, bundle, source = sample(
        ["avg_net_inflow_60_120", "model_station_id", "sample_count"],
        region="daejeon",
        ids=("ST0003", "ST0004"),
        category_values={"model_station_id": ["DJ_202208_ST0003"]},
    )
    inputs = replace(
        source,
        stations={"ST0003": {"model_station_id": "DJ_202208_ST0003"}},
        profiles={("ST0003", 6, 48): {"avg_net_inflow_60_120": -3, "sample_count": 0}},
    )
    result = build_features(req, bundle, inputs)
    assert result.station_numbers == ("ST0003",)
    assert result.excluded == {"ST0004": "missing:model_station_id"}
    assert result.features.to_pylist() == [
        {"model_station_id": 0, "avg_net_inflow_60_120": -3, "sample_count": 0}
    ]
    with pytest.raises(MissingFeatures):
        build_features(req, bundle, replace(inputs, stations={}))


def test_neighbors_preserve_zero_missing_direction_and_cutoff():
    req, bundle, source = sample(
        [
            "sd_rental_sum_10m",
            "od_return_sum_30m",
            "dc_rental_sum_60m",
            "dc_return_sum_60m",
            "return_last_30m",
        ],
        ids=("103", "101", "102", "104"),
    )
    late, _, other, closed = req.stations
    late.snapshot_at = END + timedelta(seconds=1)
    closed.operating = False
    other.rentals[:] = [0, 1, 4]
    other.returns[:] = [0, None, 5]
    links = {"101": ("102", "103", "104", "999")}
    inputs = replace(
        source,
        neighbors={
            ("sd", "both"): links,
            ("od", "both"): links,
            ("dc", "rental"): links,
            ("dc", "return"): {"102": ("101",)},
        },
    )
    result = build_features(req, bundle, inputs)
    assert result.excluded == {"103": "after_cutoff", "104": "not_operating"}
    assert result.features.to_pydict() == {
        "sd_rental_sum_10m": [0, None],
        "od_return_sum_30m": [None, None],
        "dc_rental_sum_60m": [4, None],
        "dc_return_sum_60m": [None, 8],
        "return_last_30m": [3, None],
    }


@pytest.mark.parametrize("links", [None, ("101",), ("102", "102")])
def test_invalid_relations(links):
    req, bundle, source = sample(["sd_return_sum_10m"])
    inputs = replace(
        source, neighbors={} if links is None else {("sd", "both"): {"101": links}}
    )
    with pytest.raises(MissingFeatures):
        build_features(req, bundle, inputs)


def test_t4_and_nd_need_true_history():
    req, bundle, source = sample(
        [
            "recorded_slots_30m",
            "rental_last_30m",
            "recorded_rental_last_60m",
            "nd_sd_mapped_neighbors",
            "nd_sd_active_neighbors_10m",
            "nd_sd_return_sum_30m",
        ],
        ids=("101", "102"),
    )
    history = (
        Usage(5, 5),
        Usage(0, 0),
        Usage(0, 0),
        Usage(4, 2),
        Usage(0, 0),
        Usage(5, 1),
    )
    inputs = replace(source, neighbors={("sd", "both"): {"101": ("102", "103")}})
    with pytest.raises(MissingFeatures):
        build_features(req, bundle, inputs)
    inputs = replace(inputs, history={"101": history, "102": history})
    req.stations[1].rentals[1] = None
    assert build_features(req, bundle, inputs).features.to_pydict() == {
        "recorded_slots_30m": [2, 2],
        "rental_last_30m": [9, None],
        "recorded_rental_last_60m": [14, 14],
        "nd_sd_mapped_neighbors": [2, 0],
        "nd_sd_active_neighbors_10m": [1, 0],
        "nd_sd_return_sum_30m": [3, None],
    }
    req.stations[1].returns[-1] = 12
    assert build_features(req, bundle, inputs).excluded == {"102": "history_mismatch"}


@pytest.mark.parametrize(
    "change",
    [
        {"region": "daejeon"},
        {"available_at": AT},
        {"base_time": END},
        {"station_sha256": "x"},
        {"version": ""},
    ],
)
def test_source_identity_and_time(change):
    req, bundle, source = sample(["weekday"])
    with pytest.raises(MissingFeatures):
        build_features(req, bundle, replace(source, **change))


def test_bad_external_value_and_duplicate_model_identity():
    req, bundle, source = sample(["sea_level_pressure_hpa"])
    with pytest.raises(MissingFeatures):
        build_features(
            req,
            bundle,
            replace(source, pressure={AT - timedelta(hours=1): float("inf")}),
        )
    req, bundle, source = sample(
        ["model_station_id"], region="daejeon", ids=("ST0003", "ST0004")
    )
    with pytest.raises(MissingFeatures, match="중복"):
        build_features(
            req,
            bundle,
            replace(
                source,
                stations={
                    key: {"model_station_id": "DJ_202208_ST0003"}
                    for key in ("ST0003", "ST0004")
                },
            ),
        )


@pytest.mark.parametrize("bad", [float("inf"), "invalid"])
def test_malformed_station_feature_keeps_other_rows_in_order(bad):
    req, bundle, source = sample(
        ["slot_10min", "srtm_elevation_m", "nx"], ids=("104", "101", "102", "103")
    )
    source = replace(
        source,
        stations={
            "101": {"nx": 60, "srtm_elevation_m": 11.5},
            "102": {"nx": 61, "srtm_elevation_m": bad},
            "103": {"nx": "bad", "srtm_elevation_m": 99.5},
            "104": {"nx": 64, "srtm_elevation_m": 21.5},
        },
    )
    batch = build_features(req, bundle, source)
    assert batch.excluded == {"102": "invalid:srtm_elevation_m", "103": "invalid:nx"}
    assert batch.station_numbers == ("101", "104")
    assert batch.features.to_pydict() == {
        "slot_10min": [48, 48],
        "srtm_elevation_m": [11.5, 21.5],
        "nx": [60, 64],
    }


def test_daejeon_excludes_both_duplicate_model_ids_only():
    req, bundle, source = sample(
        ["model_station_id"],
        region="daejeon",
        ids=("ST0003", "ST0004", "ST0005"),
        algorithm="xgboost",
    )
    source = replace(
        source,
        stations={
            key: {
                "model_station_id": "DJ_202208_ST0003"
                if key != "ST0005"
                else "DJ_202208_ST0005"
            }
            for key in ("ST0003", "ST0004", "ST0005")
        },
    )
    batch = build_features(req, bundle, source)
    assert batch.station_numbers == ("ST0005",)
    assert set(batch.excluded) == {"ST0003", "ST0004"}


def test_request_only_and_missing_sources():
    req, bundle, _ = sample(["return_last_10m", "rental_last_60m"])
    assert build_features(req, bundle).features.to_pydict() == {
        "return_last_10m": [1],
        "rental_last_60m": [14],
    }
    req.stations[0].operating = False
    result = build_features(req, bundle)
    assert not result.station_numbers and result.features.num_rows == 0
    for column in (
        "is_holiday",
        "temperature_c",
        "sea_level_pressure_hpa",
        "commute_net_inflow",
        "target_rental_0_30",
        "model_station_id",
        "unknown",
    ):
        req, bundle, _ = sample([column])
        with pytest.raises(MissingFeatures):
            build_features(req, bundle)
