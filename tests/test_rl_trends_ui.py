import asyncio
from dataclasses import replace

import pytest
from nicegui.testing.user_simulation import user_simulation

from ai_backend.ui import rl_trends
from ai_backend.ui.rl_runs import SavedRun


def saved(region, policy, name="trial"):
    return SavedRun(
        name,
        15,
        {
            "region": region,
            "purpose": "development",
            "policy": {"policy": policy},
            "inputs": {"days": {"2025-03-01": {}}},
            "date_split": {"version": "v001", "split_id": "a" * 64},
            "rewards": {"cost": 2},
            "ppo": {"learning_rate": 0.003},
        },
        [
            {"steps": 10, "seoul": {"cost": 5}, "policy_loss": 1, "value_loss": 2},
            {"steps": 5, "seoul": {"cost": 8}, "policy_loss": 0.4, "value_loss": 1},
        ],
        "b" * 64,
        200.0,
    )


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
@pytest.mark.parametrize("policy", ["E0-A", "T"])
def test_training_trends_isolate_run_scope(region, policy):
    current = saved(region, policy)
    first = replace(saved(region, policy, "first"), modified=100)
    first.spec["ppo"]["learning_rate"] = 0.02
    others = [
        saved("seoul" if region == "daejeon" else "daejeon", policy),
        saved(region, "T" if policy == "E0-A" else "E0-A"),
        replace(current, spec={**current.spec, "purpose": "other"}),
    ]
    runs = [current, first, *others]
    assert rl_trends.peers(current, runs) == [first, current]
    assert "learning_rate" in rl_trends.settings_diff(first, current)[0]
    rows = rl_trends.learning_points(current)
    assert [row["steps"] for row in rows] == [10, 15]
    assert [row["reward"] for row in rows] == [-1, -3.2]

    async def run():
        async with user_simulation(
            lambda: rl_trends.learning_dashboard(current, runs, lambda _: None)
        ) as user:
            await user.open("/")
            [metric] = user.find(marker="rl-curve-metric").elements
            with user:
                metric.set_value("policy_loss")
            [curve] = user.find(marker="rl-step-chart").elements
            assert curve.options["series"][0]["data"][1]["value"] == 0.4

    asyncio.run(run())


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
@pytest.mark.parametrize("policy", ["E0-A", "T"])
@pytest.mark.parametrize(
    "old_code,old_torch",
    [
        ("a", "2.16.0+cu132"),  # 동일 명세
        ("b", "2.16.0+cu132"),  # 평가 코드만 변경
        ("a", "2.16.0+cpu"),  # 빌드만 변경
        ("b", "2.16.0+cpu"),
    ],
)
def test_validation_requires_exact_step_hash_and_split(
    monkeypatch, tmp_path, region, policy, old_code, old_torch
):
    from ai_backend.rebalancing.evaluation import independent_comparison as comparison
    from ai_backend.rebalancing.resource_scenario import ResourceScenario

    monkeypatch.chdir(tmp_path)
    model = saved(region, policy)
    model.spec.update(
        code_sha256="a" * 64, training_sha256="c" * 64, torch="2.16.0+cu132"
    )
    old_spec = dict(model.spec, code_sha256=old_code * 64, torch=old_torch)
    older = replace(
        model,
        steps=10,
        checksum="d" * 64,
        updates=model.updates[:1],
        spec=old_spec.copy(),
    )
    meta = {
        "region": region,
        "purpose": "development",
        "phase": "validation",
        "schema": comparison.MATRIX_SCHEMA,
        "model_id": "trial",
        "model_steps": 10,
        "policy_sha256": older.checksum,
        "truck_model": {"run_id": "trial", "steps": 10, "checksum": older.checksum},
        "split": model.spec["date_split"],
        "seed": 9,
        "created": "2026-12-01",
        "matrix": {},
        "reports": {
            ResourceScenario(region).label: {
                "metrics": {
                    policy: {
                        "rental_rate": 0.1,
                        "return_rate": None,
                        "approved_points": 50,
                        "distance_m": 2400,
                    }
                }
            }
        },
    }
    assert not rl_trends.reference(model, dict(meta, split={}))
    assert not rl_trends.reference(model, dict(meta, phase="test"))
    assert not rl_trends.reference(model, dict(meta, region="foreign"))
    verified = []

    def read(area, key, verify=True):
        if verify:
            verified.append(key)
        return meta

    monkeypatch.setattr(comparison, "list_batches", lambda _: ["batch"])
    monkeypatch.setattr(comparison, "read_batch", read)

    def read_checkpoint(folder, n, *, region, verify_policy):
        assert verify_policy
        return older

    monkeypatch.setattr(rl_trends, "read_step", read_checkpoint)
    rows, skipped = rl_trends.validation_points(model)
    assert skipped == 0 and verified == ["batch"]
    assert rows[0]["steps"] == 10 and rows[0]["rental_rate"] == 10
    assert rows[0]["return_rate"] is None and rows[0]["km"] == 2.4
    assert older.spec == old_spec
    for change in (
        {"training_sha256": "e" * 64},
        {"torch": "2.15.0+cpu"},
        {"ppo": {"learning_rate": 0.02}},
    ):
        older = replace(older, spec={**old_spec, **change})
        assert rl_trends.validation_points(model) == ([], 1)
    older = replace(older, spec=old_spec, updates=[{"steps": 10}])
    assert rl_trends.validation_points(model) == ([], 1)
    older = model
    assert rl_trends.validation_points(model) == ([], 1)
    assert verified == ["batch"]
