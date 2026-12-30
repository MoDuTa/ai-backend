"""합성 점수 순차 재생. 실제 모델 성능·절감 시간은 측정하지 않는다."""

from collections import Counter
from statistics import mean

from optuna.trial import TrialState
from test_tuning_pruning import (
    HORIZON,
    FixedModel,
    FixedMonitor,
    new_study,
    reference,
    validated,
)

from ai_backend.training.tuning_pruning import TrialPruning

# 각 구간의 대여·반납에 같은 고정 점수를 준다. 입력 순서대로 한 후보씩 공개한다.
PAIRS = {
    "initial": (2, 2, 2),
    "second": (4, 4, 4),
    "third": (3, 3, 3),
    "poor": (8, 8, 8),
    "late_recovery": (3.3, 0, 0),
    "weak_middle": (1, 8, 8),
    "tie": (3, 3, 3),
    "missing_step": (2, 2, 2),
    "good": (0.5, 0.5, 0.5),
    "weak_end": (1, 1, 10),
}


def replay(pairs):
    study = new_study()
    stopped = {}
    trained = 0
    skipped = 0
    for name, values in pairs.items():
        if name == "missing_step":
            # 완주했지만 첫 단계의 기록이 없는 과거 후보를 삽입한다.
            reference(study, [None, mean(values[:2]), mean(values)], score=mean(values))
            trained += HORIZON.model_count
            continue
        monitor = FixedMonitor()

        def evaluate(trial, monitor=monitor, values=values):
            pruning = TrialPruning(trial, monitor)
            for i, target in enumerate(HORIZON.targets):
                pruning.on_model(target, FixedModel(values[i // 2]))
            pruning.finish()
            return validated(trial, mean(values))

        study.optimize(evaluate, n_trials=1, n_jobs=1)
        trained += len(monitor.scores)
        result = study.trials[-1]
        if result.state == TrialState.PRUNED:
            record = result.user_attrs["pruning_steps"][-1]
            stopped[name] = record["step"]
            skipped += record["skipped_targets"]

    # 완주 대조군은 모든 판정이 끝난 뒤에만 연다. 동점은 Trial 번호순이다.
    top = sorted(pairs, key=lambda name: mean(pairs[name]))[:3]
    missed = [name for name in top if name in stopped]
    return study.trials, {
        "candidates": len(pairs),
        "pruned": len(stopped),
        "by_step": dict(Counter(stopped.values())),
        "trained": trained,
        "skipped": skipped,
        "top_three": top,
        "missed": missed,
        "missed_count": len(missed),
        "missed_rate": len(missed) / len(top),
    }


def test_sequential_replay_and_missed_long_horizon_winner():
    trials, result = replay(PAIRS)
    assert result == {
        "candidates": 10,
        "pruned": 3,
        "by_step": {1: 2, 2: 1},
        "trained": 50,
        "skipped": 10,
        "top_three": ["good", "late_recovery", "initial"],
        "missed": ["late_recovery"],
        "missed_count": 1,
        "missed_rate": 1 / 3,
    }
    assert result["trained"] + result["skipped"] == len(PAIRS) * HORIZON.model_count
    assert [
        t.user_attrs["pruning_steps"][0]["reference_count"] for t in trials[:3]
    ] == [0, 1, 2]
    assert trials[4].intermediate_values == {1: 3.3}
    assert trials[5].intermediate_values == {1: 1, 2: 4.5}
    tie = trials[6].user_attrs["pruning_steps"]
    assert all(r["reference_count"] == 3 and r["threshold"] == r["value"] for r in tie)
    assert [r["reference_count"] for r in trials[8].user_attrs["pruning_steps"]] == [
        4,
        5,
    ]
    assert trials[9].state == TrialState.COMPLETE


def test_future_candidates_and_unseen_tail_cannot_change_earlier_decisions():
    prefix = dict(list(PAIRS.items())[:5])
    prefix["late_recovery"] = (3.3, 30, 30)
    early, _ = replay(prefix)
    full, _ = replay(PAIRS)
    for a, b in zip(early, full[: len(early)], strict=True):
        assert a.state == b.state
        assert a.user_attrs["pruning_steps"] == b.user_attrs["pruning_steps"]
