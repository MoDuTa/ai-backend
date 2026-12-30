"""독립형 E0-A v5의 저장 계약. 학습 환경이나 시뮬레이터를 실행하지 않는다."""

import re
from datetime import date
from pathlib import Path

from ai_backend.rebalancing.observations import SlotLayout
from ai_backend.rebalancing.version import execution_version

# v1의 26열 정책은 학습기의 최신 체크포인트 판본과 독립적으로 유지한다.
V1_CHECKPOINT_SCHEMA = 2


def policy_schema(stations: list[str], centers: list[str]) -> dict:
    # 같은 26열이라도 순서 또는 결측 처리 방식이 다르면 다른 입력 판본이다.
    if not all(isinstance(ids, list) and ids for ids in (stations, centers)):
        raise ValueError("대여소와 센터 목록이 필요합니다.")
    SlotLayout(tuple(stations), tuple(centers))
    return {
        "version": 5,
        "policy": "E0-A",
        "actions_per_station": 5,
        "station_ids": stations,
        "center_ids": centers,
        "columns": [
            "inventory",
            "capacity",
            "inventory_ratio",
            "is_empty",
            "rental_10m",
            "return_10m",
            "rental_30m",
            "return_30m",
            "rental_60m",
            "return_60m",
            "recent_valid_10m",
            "recent_valid_30m",
            "recent_valid_60m",
            "hour_sin",
            "hour_cos",
            "weekday",
            "is_weekend",
            "is_holiday",
            "nearby_station_count",
            "nearest_station_distance",
            "nearby_inventory_ratio",
            "nearby_empty_count",
            "nearby_rental_30m",
            "nearby_return_30m",
            "monthly_budget_ratio",
            "remaining_month_ratio",
        ],
        "transforms": (
            ["z"] * 3
            + ["raw"]
            + ["log1p_z"] * 6
            + ["raw"] * 5
            + ["z", "raw", "raw"]
            + ["z"] * 4
            + ["raw"] * 4
        ),
        "valid_if": (
            ["capacity"] * 4
            + [f"recent_valid_{minutes}m" for minutes in (10, 30, 60) for _ in range(2)]
            + ["capacity"] * 9
            + ["nearby_station_count"] * 5
            + ["capacity"] * 2
        ),
        "critic": {"pool": "active_station_mean", "masks": ["any_active"]},
        "neighbors": {"meters": 300, "count": 3, "missing_usage": -1, "usage": "log1p"},
    }


def execution_schema(region: str, predictor: str) -> dict:
    # 마일리지 행동 번호표는 E와 동일하다. 규칙 배차에는 과거 평균만 사용한다.
    if predictor.startswith("model-c:"):
        raise ValueError("E0-A에는 규칙 배차용 과거 평균이 필요합니다.")
    return {
        **execution_version(region, "main", predictor, "E"),
        "policy": "E0-A",
        "policy_version": "independent-mileage-v1",
        "environment_version": "independent-city-v1",
        "observation_schema_version": "mileage-26-v1",
        "normalization_version": "independent-valid-v1",
        "mask_version": "independent-active-v1",
        "dispatch": "regional-supply-v1",
    }


def inference_spec(record: dict) -> dict:
    spec = record["spec"]
    region = spec["region"]
    policy = spec["policy"]
    if (
        type(record["schema"]) is not int
        or record["schema"] != V1_CHECKPOINT_SCHEMA
        or type(record["steps"]) is not int
        or record["steps"] <= 0
        or spec["purpose"] != "main"
        or spec["experiment"]["lead_minutes"] != 2
        or policy != policy_schema(policy["station_ids"], policy["center_ids"])
        or spec["execution"] != execution_schema(region, spec["predictor_version"])
    ):
        raise ValueError("E0-A 본 실험의 입력·행동·실행 판본을 확인하세요.")
    evidence = spec["independent"]
    keys = ("preflight_sha256", "input_sha256")
    days = spec["inputs"]["days"]
    if (
        evidence["region"] != region
        or not all(re.fullmatch("[0-9a-f]{64}", evidence[key]) for key in keys)
        or not isinstance(days, dict)
        or not days
        or not isinstance(spec["holidays"], list)
        or not all(
            isinstance(day, dict) and day.get("forecast_model") is None
            for day in days.values()
        )
    ):
        raise ValueError("E0-A의 사전 검증·학습 입력 근거를 확인하세요.")
    for day in [*days, *spec["holidays"]]:
        date.fromisoformat(day)
    return {
        "region": region,
        "purpose": "main",
        "policy": policy,
        "execution": spec["execution"],
        "predictor_version": spec["predictor_version"],
        "holidays": spec["holidays"],
        "experiment": {"lead_minutes": 2},
        "independent": {key: evidence[key] for key in ("region", *keys)},
        "inputs": {"days": {day: {} for day in days}},
    }


def validate_weights(path: Path, normalization: dict) -> dict:
    import torch

    if path.stat().st_size > 8 * 1024**2:
        raise ValueError("E0-A 가중치 크기 제한을 초과했습니다.")
    state = torch.load(path, map_location="cpu", weights_only=True)
    shapes = {
        "mean": (26,),
        "scale": (26,),
        "valid_count": (26,),
        "reward_scale": (),
        "city_mean": (0,),
        "city_scale": (0,),
        "city_count": (0,),
    }
    stats = tuple(shapes)
    # 재개용 최적화 상태가 섞이지 않게 v5의 실제 선형층만 허용한다.
    for name, width, units in (
        ("encoder.0", 26, 128),
        ("actor.0", 256, 128),
        ("actor.2", 128, 5),
        ("critic.0", 27, 128),
        ("critic.2", 128, 128),
        ("critic.4", 128, 1),
    ):
        shapes[name + ".weight"] = (units, width)
        shapes[name + ".bias"] = (units,)
    if (
        not isinstance(state, dict)
        or state.keys() != shapes.keys()
        or any(
            not isinstance(t, torch.Tensor)
            or t.shape != shapes[key]
            or t.dtype != (torch.long if key.endswith("_count") else torch.float32)
            or not torch.isfinite(t).all()
            for key, t in state.items()
        )
        or (state["scale"] <= 0).any()
        or state["reward_scale"] <= 0
        or (state["valid_count"] < 0).any()
        or normalization != {key: state[key].tolist() for key in stats}
    ):
        raise ValueError("E0-A 가중치와 정규화 통계를 확인하세요.")
    return state
