"""분리 API 로컬 연동 전용. 합성 모델은 운영 로더가 거부한다."""

import io
import json
from dataclasses import asdict
from datetime import datetime, timedelta
from hashlib import sha256

import lightgbm as lgb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from ai_backend.api.independent import KST, active_slot
from ai_backend.api.independent_artifacts import TARGETS
from ai_backend.api.independent_bundle import BundleResolver
from ai_backend.api.independent_input import REGIONS
from ai_backend.inference.split import create_split_app
from ai_backend.inference.split_truck import truck_model, truck_spec
from ai_backend.rebalancing.fieldops.routing_settings import DEFAULT_DISPATCH
from ai_backend.rebalancing.gym_env import policy_spec
from ai_backend.rebalancing.joint_policy import ActionSpace
from ai_backend.rebalancing.mileage_model import MileageModel
from ai_backend.rebalancing.observations import SlotLayout
from ai_backend.rebalancing.policy_checkpoints import _stats
from ai_backend.rebalancing.version import CHECKPOINT_SCHEMA, execution_version


def _dump(data):
    return json.dumps(data, sort_keys=True).encode()


def _parquet(data, **metadata):
    buf = io.BytesIO()
    pq.write_table(pa.table(data).replace_schema_metadata(metadata), buf)
    return buf.getvalue()


def _calendar_file(day, total=1):
    return _dump(
        {
            "response": {
                "header": {"resultCode": "00"},
                "body": {
                    "pageNo": 1,
                    "totalCount": total,
                    "numOfRows": 100,
                    "items": {"item": [{"locdate": day, "isHoliday": "Y"}]},
                },
            }
        }
    )


def _demo_forecast(put, root, region, source, at):
    slots = [at + timedelta(minutes=i * 10) for i in range(-1, 289)]
    folder = root + "/forecast/c/"
    hashes = {}
    for i, target in enumerate(TARGETS):
        training = lgb.Dataset(
            np.arange(10, dtype="float64")[:, None],
            label=np.full(10, i + 1),
            feature_name=["slot"],
        )
        booster = lgb.train(
            {"objective": "regression", "num_threads": 1, "verbose": -1},
            training,
            num_boost_round=1,
        )
        hashes[target + ".txt"] = put(
            folder + target + ".txt", booster.model_to_string().encode()
        )
    hashes["features.parquet"] = put(
        folder + "features.parquet",
        _parquet(
            {
                "sourceStationId": [source] * len(slots),
                "predictionAt": slots,
                "availableAt": [t - timedelta(minutes=3) for t in slots],
                "slot": [t.hour * 6 + t.minute // 10 for t in slots],
            },
            region=region,
            run_id="c",
        ),
    )
    return put(
        folder + "manifest.json",
        _dump(
            {
                "region": region,
                "format": "lightgbm-encoded-120m-v1",
                "run_id": "c",
                "feature_columns": ["slot"],
                "sha256": hashes,
                "local_only": False,
            }
        ),
    )


def demo_files(tenant, region, at, *, with_truck=False, with_forecast=True):
    """정책 복원만 대조할 때는 지도학습 모델 생성 없이 과거 평균을 유지한다."""
    center = "이수" if tenant == "001" else "mock-1"
    source = "101" if tenant == "001" else "ST0003"
    station = "svc-" + tenant
    day = at.date().replace(day=1) - timedelta(days=1)

    items = {}

    def put(key, body):
        items[key] = body
        return sha256(body).hexdigest()

    root = f"models/{region}"
    services = put(
        f"stations/{tenant}/{day}.csv",
        (
            "tenantId,stationId,stationNo,centerId,capacity,latitude,longitude,changedAt\n"
            f"{tenant},{station},{source},center-{tenant},20,36.1,127.1,{day}T00:00:00+09:00\n"
        ).encode(),
    )
    average = put(
        root + "/forecast/a/average.parquet",
        _parquet(
            {
                "sourceStationId": [source] * 1008,
                "isoWeekday": [i // 144 + 1 for i in range(1008)],
                "slot": list(range(144)) * 7,
                "rentals": [1] * 1008,
                "returns": [1] * 1008,
            },
            month=at.strftime("%Y-%m"),
            history_through=str(day),
            region=region,
        ),
    )

    layout = SlotLayout((source,), (center,))
    model = MileageModel(layout, state_width=24)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.actor[-1].bias[3] = 1
    raw = io.BytesIO()
    torch.save(model.state_dict(), raw)
    weights = put(root + "/policy/mileage/e/policy.pt", raw.getvalue())
    # 추론 이미지에는 OR-Tools가 없다. 합성 학습일의 배차 입력과 기록만 구성한다.
    dispatch = DEFAULT_DISPATCH
    routes = {
        "routing": dispatch.routing.input_signature(),
        "cadence": dispatch.cadence.value,
    }
    manifest = {
        "schema": CHECKPOINT_SCHEMA,
        "local_only": False,
        "steps": 144,
        "spec": {
            "region": region,
            "purpose": "main",
            "policy": policy_spec(layout, ActionSpace.MILEAGE, 24),
            "holidays": [],
            "independent": {
                "budget_mode": "uncapped-training",
                "preflight_sha256": "7" * 64,
                "input_sha256": "8" * 64,
                "region": region,
            },
            "predictor_version": "historical",
            "experiment": {"lead_minutes": 2},
            "execution": execution_version(region, "main", "historical", "E0-A"),
            "inputs": {"days": {"2025-01-02": {"routes": routes}}},
            "dispatch": {
                "routing_preset": dispatch.routing_preset,
                "cadence": dispatch.cadence.value,
                "routing": asdict(dispatch.routing),
                "ortools_version": "synthetic",
            },
        },
        "normalization": _stats(model),
        "sha256": {"policy.pt": weights},
    }
    mileage = put(root + "/policy/mileage/e/manifest.json", _dump(manifest))

    if with_forecast:
        forecast = _demo_forecast(put, root, region, source, at)
    calendar = put(
        root + f"/calendar/h/{at.year}.json", _calendar_file(at.year * 10000 + 101)
    )
    active = {
        "calendars": {str(at.year): {"version": "h", "sha256": calendar}},
        "format": "split-v2",
        "synthetic": True,
        "centerMap": {"center-" + tenant: center},
        "approved": True,
        "tenantId": tenant,
        "region": region,
        "version": "demo-" + tenant,
        "stations": {"day": str(day), "sha256": services},
        "average": {"version": "a", "sha256": average},
        "mileage": {"version": "e", "sha256": mileage},
        **({"forecast": {"version": "c", "sha256": forecast}} if with_forecast else {}),
        "probe": {
            "at": at.isoformat(),
            "stationId": station,
            "expected": "return_100",
        },
    }
    if with_truck:
        truck = truck_model(layout, [])
        with torch.no_grad():
            for parameter in truck.parameters():
                parameter.zero_()
            truck.actor[-1].bias[2] = 1
        raw = io.BytesIO()
        torch.save(truck.state_dict(), raw)
        manifest.update(
            normalization=_stats(truck),
            updates=[{"actions": [0, 0, 1], "forced_actions": 0}],
            sha256={
                "policy.pt": put(root + "/policy/truck/t/policy.pt", raw.getvalue())
            },
        )
        manifest["spec"].update(
            policy=truck_spec(layout),
            mileage_partner={"policy": "C"},
            experiment={"lead_minutes": 2, "approved_points": 0},
            rewards={"approved_points": 0},
            execution=execution_version(region, "main", "historical", "T"),
        )
        active["truck"] = {
            "version": "t",
            "sha256": put(root + "/policy/truck/t/manifest.json", _dump(manifest)),
        }
    put(root + "/active.json", _dump(active))
    return items


def demo_resolver(clock, *, with_truck=False):
    at = active_slot(clock())
    items = {}
    for tenant, region in REGIONS.items():
        items.update(demo_files(tenant, region, at, with_truck=with_truck))
    resolver = BundleResolver(lambda key, limit: items[key], clock=clock, split=True)
    resolver.synthetic = True
    return resolver


def create_app():
    def clock():
        return datetime.now(KST)

    return create_split_app(demo_resolver(clock), clock=clock)
