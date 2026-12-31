"""서울 독립 정책의 학습 표본, 선택과 학습 상태 진단."""

from dataclasses import replace
from threading import Event

import pytest


@pytest.mark.parametrize(
    "n,valid", [(288, 14), (288, 0), (288, 288), (50, 1), (13, 6), (7, 4)]
)
def test_balanced_epoch(n, valid):
    torch = pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    from ai_backend.rebalancing.mileage_training import _epoch_order

    sizes = [8] * valid + [0] * (n - valid)
    rng = torch.Generator().manual_seed(29)
    other = torch.Generator().manual_seed(29)
    assert (
        _epoch_order(sizes, rng, False) == torch.randperm(n, generator=other).tolist()
    )
    order = _epoch_order(sizes, rng, True)
    assert order == _epoch_order(sizes, other, True)
    assert sorted(order) == list(range(n))
    for i in range(0, n, 48):
        group = order[i : i + 48]
        assert abs(sum(sizes[j] > 0 for j in group) - len(group) * valid / n) < 1


def test_seoul_balanced_training_and_resume(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    from test_independent_training import fixture_inputs, read_latest, train_region

    from ai_backend.rebalancing.experiment_settings import TRUCK_EXPERIMENT
    from ai_backend.rebalancing.fieldops.routing_settings import DispatchSettings
    from ai_backend.rebalancing.regions import get_region

    monkeypatch.chdir(tmp_path)
    req = fixture_inputs(monkeypatch, tmp_path, "seoul")
    with pytest.raises(ValueError, match="서울 T"):
        replace(req, seoul_balanced_t=True)
    assert (
        req.statistics_cache(tmp_path, None).selection
        != replace(req, mileage_history=True).statistics_cache(tmp_path, None).selection
    )
    truck = replace(
        req,
        policy="T",
        run_id="balanced",
        experiment=TRUCK_EXPERIMENT,
        dispatch=DispatchSettings("R10", "R4"),
        seoul_balanced_t=True,
    )
    with pytest.raises(ValueError, match="서울 T"):
        replace(truck, region="daejeon")
    assert (
        truck.statistics_cache(tmp_path, None).selection
        == replace(truck, seoul_balanced_t=False)
        .statistics_cache(tmp_path, None)
        .selection
    )

    def train(request):
        train_region(tmp_path, request, lambda **kw: None, Event())
        return read_latest(get_region("seoul").run_path(request.run_id), region="seoul")

    saved = train(truck)
    initial = saved.updates[0]["seoul_ppo"]
    assert initial["empty_batches"] == 5 and initial["actor_batches"] == 0
    assert initial["choice_times"] == initial["station_choices"] == 0
    resume = saved.request(144, device="cpu")
    from ai_backend.ui.seoul_ppo import experience_summary

    assert experience_summary(saved)[0]["2025-01-02"]["episodes"] == 0
    assert resume.seoul_balanced_t
    with pytest.raises(ValueError, match="학습 조건"):
        train(replace(resume, seoul_balanced_t=False))
    result = train(resume)
    days, groups = experience_summary(result)
    assert days["2025-01-02"]["episodes"] == 1
    assert groups["2025-01"]["requests"] == 1
    assert groups["목요일"] == groups["비공휴일"] == groups["2025-01"]
    assert result.updates[0]["seoul_ppo"] == initial
    row = result.updates[-1]
    counts = row["seoul_ppo"]
    assert counts["choice_times"] == row["advantages"]["times"] <= 7
    assert counts["station_choices"] == sum(row["actions"]) - row["forced_actions"]
    assert (
        counts["actor_batches"] + counts["empty_batches"] + counts["kl_skipped_batches"]
        == 15
    )


def test_explained_variance_and_distribution():
    import numpy as np

    torch = pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    from ai_backend.rebalancing.mileage_training import (
        _choice_distribution,
        _explained_variance,
    )
    from ai_backend.ui.seoul_ppo import _distribution_rows

    y = torch.arange(3)
    flat = torch.ones_like(y)
    assert _explained_variance(y, flat) is None
    assert _explained_variance(y, y) == 1
    assert _explained_variance(flat, y) == 0
    assert _explained_variance(-y, y) == -3
    distribution = _choice_distribution(
        np.array([0, 1, 2, 1]),
        np.zeros(4, dtype=int),
        np.array([0.0, 1.99, 2.0, 4.0]),
        3,
    )
    assert distribution["empty"]["sampled"] == [1, 0, 0]
    assert distribution["middle"]["sampled"] == [0, 1, 0]
    assert distribution["excess"]["sampled"] == [0, 1, 1]
    overall = _distribution_rows({"distribution": distribution})[0]
    assert overall["count"] == 4 and overall["sampled"] == "25.0% · 50.0% · 25.0%"
    assert overall["greedy"] == "100.0% · 0.0% · 0.0%"


def test_seoul_saved_diagnostics_panel():
    import asyncio
    from types import SimpleNamespace

    from nicegui.testing import user_simulation

    from ai_backend.ui.seoul_ppo import BANDS, _series, _warnings, diagnostics_panel

    data = {
        "choice_times": 2,
        "station_choices": 2,
        "actor_batches": 1,
        "empty_batches": 0,
        "kl_skipped_batches": 0,
        "distribution": {
            k: {"sampled": [0, 1, 1], "greedy": [0, 2, 0]}
            if k in ("all", "middle")
            else {"sampled": [0] * 3, "greedy": [0] * 3}
            for k in BANDS
        },
        "explained_variance": -1,
    }
    row = {
        "seoul_ppo": data,
        "steps": 3,
        "forced_actions": 1,
        "entropy": 0.5,
        "policy_epochs": [{"mean": 0.03, "p95": 0.04, "maximum": 0.05}],
    }
    assert _series({})["Clip"] is None
    assert _series(row)["KL 최대"] == 0.05
    assert not _warnings([row] * 2)
    assert len(_warnings([row] * 3)) == 3
    assert _warnings([{"seoul_ppo": {"choice_times": 0}}])

    def page():
        diagnostics_panel(SimpleNamespace(updates=[{}]))
        diagnostics_panel(SimpleNamespace(updates=[row] * 3, policy="T"))

    async def check():
        async with user_simulation(page) as user:
            await user.open("/")
            await user.should_see("이 기록에는 서울 PPO 상세 진단이 없습니다.")
            await user.should_see("서울 PPO 학습 진단")
            await user.should_see("최근 3회 연속 EV가 음수입니다.")

    asyncio.run(check())


@pytest.mark.parametrize("policy", ["E0-A", "T"])
def test_seoul_diagnostics_resume_matches_continuous(tmp_path, monkeypatch, policy):
    """같은 수집 구간 경계에서 재개했을 때 진단과 추론 가중치가 모두 일치해야 한다."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    from test_independent_training import fixture_inputs, read_latest, train_region

    from ai_backend.rebalancing.experiment_settings import TRUCK_EXPERIMENT
    from ai_backend.rebalancing.fieldops.routing_settings import DispatchSettings
    from ai_backend.rebalancing.policy_checkpoints import load_recorded_policy
    from ai_backend.rebalancing.regions import get_region

    monkeypatch.chdir(tmp_path)
    req = replace(
        fixture_inputs(monkeypatch, tmp_path, "seoul"),
        dispatch=DispatchSettings("R10", "R4"),
    )
    if policy == "T":
        req = replace(
            req, policy=policy, experiment=TRUCK_EXPERIMENT, seoul_balanced_t=True
        )

    def run(request):
        train_region(tmp_path, request, lambda **kw: None, Event())
        return read_latest(get_region("seoul").run_path(request.run_id), region="seoul")

    first = run(replace(req, run_id="split", steps=288))
    resumed = run(first.request(576, device="cpu"))
    direct = run(replace(req, run_id="continuous", steps=576))
    assert resumed.updates == direct.updates
    assert len(resumed.updates) == 2
    for update in direct.updates:
        info = update["seoul_ppo"]
        assert (
            info["actor_batches"] + info["empty_batches"] + info["kl_skipped_batches"]
            == 30
        )
        assert info["station_choices"] + update["forced_actions"] == sum(
            update["actions"]
        )
        assert info["choice_times"] == update["advantages"]["times"]
        if policy == "E0-A":
            assert info["choice_times"] > 0
        else:
            assert 0 < info["choice_times"] <= 14
            assert info["empty_batches"] == 0
        dist = info["distribution"]
        for key in ("greedy", "sampled"):
            assert sum(dist["all"][key]) == info["station_choices"]
            assert dist["all"][key] == [
                sum(ns)
                for ns in zip(
                    *(dist[k][key] for k in ("empty", "middle", "excess")), strict=True
                )
            ]
    split, _ = load_recorded_policy("split", region="seoul")
    continuous, _ = load_recorded_policy("continuous", region="seoul")
    for name, value in split.state_dict().items():
        assert torch.equal(value, continuous.state_dict()[name])


def test_forced_rows_do_not_change_diagnostic_distribution():
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    from ai_backend.rebalancing.mileage_training import _seoul_diagnostics

    model = SimpleNamespace(columns=["inventory_ratio"], space=SimpleNamespace(width=3))
    step = SimpleNamespace(
        rows=SimpleNamespace(features=torch.tensor([[0.0], [1.0], [2.0]])),
        actions=torch.tensor([1, 0, 2]),
        value=0,
        old_distribution=torch.tensor(
            [[0.7, 0.3, 0], [1.0, 0, 0], [0, 0.6, 0.4]]
        ).log(),
    )
    mask = torch.isfinite(step.old_distribution).sum(1) > 1
    result = _seoul_diagnostics(model, [step], [mask], torch.zeros(1))
    assert result["explained_variance"] is None
    dist = result["distribution"]
    assert dist["all"] == {"sampled": [0, 1, 1], "greedy": [1, 1, 0]}
    assert dist["middle"]["greedy"] == [0, 0, 0]
