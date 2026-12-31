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
    assert resume.seoul_balanced_t
    with pytest.raises(ValueError, match="학습 조건"):
        train(replace(resume, seoul_balanced_t=False))
    result = train(resume)
    assert result.updates[0]["seoul_ppo"] == initial
    row = result.updates[-1]
    counts = row["seoul_ppo"]
    assert counts["choice_times"] == row["advantages"]["times"] <= 7
    assert counts["station_choices"] == sum(row["actions"]) - row["forced_actions"]
    assert (
        counts["actor_batches"] + counts["empty_batches"] + counts["kl_skipped_batches"]
        == 15
    )
