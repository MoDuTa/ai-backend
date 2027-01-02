"""같은 합성 PPO 가중치를 학습용 체크포인트와 운영용 묶음에서 각각 복원한다."""

import io
import json
from dataclasses import replace
from datetime import timedelta
from hashlib import sha256
from types import SimpleNamespace

import pytest
from test_split_bundle import AT, sample

torch = pytest.importorskip("torch")
from ai_backend.api.independent_artifacts import Release, load_release
from ai_backend.inference.split import Stations, TruckRequest, mileage_results
from ai_backend.inference.split_demo import demo_files
from ai_backend.inference.split_truck import truck_results
from ai_backend.rebalancing import policy_checkpoints as checkpoints
from ai_backend.rebalancing.contracts import Usage
from ai_backend.rebalancing.contracts.independent import (
    HistoricalMileageView,
    MileageStation,
    MileageView,
)
from ai_backend.rebalancing.gym_env import policy_spec
from ai_backend.rebalancing.mileage_model import MileageModel, TruckModel
from ai_backend.rebalancing.observations import SlotLayout
from ai_backend.rebalancing.version import execution_version


def _write(files, pointer, kind, manifest, state):
    region = pointer["region"]
    root = f"models/{region}/policy/{kind}/{pointer[kind]['version']}/"
    buf = io.BytesIO()
    torch.save(state, buf)
    raw = files[root + "policy.pt"] = buf.getvalue()
    manifest["sha256"]["policy.pt"] = sha256(raw).hexdigest()
    body = files[root + "manifest.json"] = json.dumps(manifest).encode()
    pointer[kind]["sha256"] = sha256(body).hexdigest()
    return raw


def _training_copy(tmp_path, monkeypatch, kind, manifest, weights):
    run = tmp_path / kind
    folder = run / "step-000000144"
    folder.mkdir(parents=True)
    record = {
        **manifest,
        "run_id": kind,
        "local_only": True,
        "updates": [{"steps": 144}],
    }
    body = json.dumps(record).encode()
    (folder / "manifest.json").write_bytes(body)
    (folder / "policy.pt").write_bytes(weights)
    (folder / "COMPLETE").write_text(sha256(body).hexdigest(), encoding="ascii")
    monkeypatch.setattr(
        checkpoints,
        "get_region",
        lambda _: SimpleNamespace(run_path=lambda name: tmp_path / name),
    )
    return checkpoints.load_policy(
        kind, step=144, region=record["spec"]["region"], purpose="main"
    )


@pytest.mark.parametrize(
    ("tenant", "region", "width"),
    [("001", "seoul", 24), ("001", "seoul", 28), ("002", "daejeon", 24)],
)
def test_training_and_split_cpu_decisions_match(
    tenant, region, width, tmp_path, monkeypatch
):
    files = demo_files(tenant, region, AT, with_truck=True)
    pointer = json.loads(files[f"models/{region}/active.json"])
    local = {}
    for kind, cls, size in (
        ("mileage", MileageModel, width),
        ("truck", TruckModel, 57),
    ):
        version = pointer[kind]["version"]
        manifest = json.loads(
            files[f"models/{region}/policy/{kind}/{version}/manifest.json"]
        )
        spec = manifest["spec"]
        policy = spec["policy"]
        layout = SlotLayout(tuple(policy["station_ids"]), tuple(policy["center_ids"]))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            model = cls(layout, state_width=size)
        model.mean.fill_(0.4)
        model.scale.fill_(1.2)
        model.valid_count.fill_(123)
        manifest["normalization"] = checkpoints._stats(model)
        spec["policy"] = policy_spec(layout, model.space, size)
        spec["execution"] = execution_version(
            region, "main", "historical", policy["policy"], history=size == 28
        )
        raw = _write(files, pointer, kind, manifest, model.state_dict())
        local[kind] = _training_copy(tmp_path, monkeypatch, kind, manifest, raw)
    mileage = local["mileage"]
    layout = mileage.layout
    row = MileageStation(
        layout.station_ids[0], layout.center_ids[0], True, 1, 20, (Usage(0, 0),) * 3, ()
    )
    view = MileageView(region, AT, AT - timedelta(minutes=2), (row,))
    if width == 28:
        view = HistoricalMileageView(region, AT, view.cutoff, (row,), ())
    pointer["probe"]["expected"] = mileage.offers(view)[row.station_no].value
    release = Release.model_validate_json(json.dumps(pointer))
    runtime = load_release(lambda k, limit: files[k], tenant, release, slot=AT)
    assert not runtime.mileage.training
    assert all(
        p.device.type == "cpu" and not p.requires_grad
        for p in runtime.mileage.parameters()
    )
    reference = replace(runtime, mileage=mileage, truck=local["truck"].interventions)
    for inventory in (0, 3, 19, 42):
        for kind, schema in (("mileage", Stations), ("truck", TruckRequest)):
            body = sample(tenant, kind)
            body["stations"][0]["normalInventory"] = inventory
            req = schema.model_validate(body)
            inputs = req.bind_runtime(runtime)
            if kind == "mileage":
                actual = mileage_results(runtime, inputs)
                expected = mileage_results(reference, inputs)
            else:
                actual = truck_results(req, runtime, inputs)
                expected = truck_results(req, reference, inputs)
            assert actual == expected
            # 고갈 시에는 학습과 운영 모두 긴급 배차 규칙에 위임한다.
            expected_policy = (
                "E0-A" if kind == "mileage" else ("RULE" if inventory == 0 else "T")
            )
            assert actual["svc-" + tenant][0] == expected_policy


@pytest.mark.parametrize("kind", ["mileage", "truck"])
@pytest.mark.parametrize("fault", ["dtype", "shape", "order", "stats", "local"])
def test_incompatible_policy_rejected(kind, fault):
    files = demo_files("001", "seoul", AT, with_truck=True)
    pointer = json.loads(files["models/seoul/active.json"])
    root = f"models/seoul/policy/{kind}/{pointer[kind]['version']}/"
    manifest = json.loads(files[root + "manifest.json"])
    state = torch.load(io.BytesIO(files[root + "policy.pt"]), weights_only=True)
    if fault == "dtype":
        state["actor.0.weight"] = state["actor.0.weight"].double()
    elif fault == "shape":
        state["actor.0.weight"] = state["actor.0.weight"][:-1]
    elif fault == "order":
        manifest["spec"]["policy"]["columns"].reverse()
    elif fault == "stats":
        manifest["normalization"]["mean"][0] += 1
    else:
        manifest["local_only"] = True
    _write(files, pointer, kind, manifest, state)
    release = Release.model_validate_json(json.dumps(pointer))
    with pytest.raises(ValueError):
        load_release(lambda k, limit: files[k], "001", release, slot=AT)
