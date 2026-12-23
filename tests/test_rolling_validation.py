from dataclasses import replace
from types import SimpleNamespace

import pytest
from test_workflow_comparison import group

from ai_backend.flows.rolling_validation import enqueue_rolling, plan_rolling
from ai_backend.flows.workflow_comparison import group_results
from ai_backend.flows.workflow_queue import WorkflowQueue
from ai_backend.flows.workflow_state import WorkflowRequest
from ai_backend.ui.workflow_comparison import comparison_rows


@pytest.fixture
def common(tmp_path, monkeypatch):
    versions = {}

    def coverage(folder, train, validation, policy):
        return SimpleNamespace(
            datasets={m: versions.get(m, m) for m in (*train, *validation)},
            automatic=("month",),
            check=lambda groups: None,
        )

    monkeypatch.setattr("ai_backend.training.feature_coverage.period_report", coverage)
    req = WorkflowRequest(
        str(tmp_path),
        str(tmp_path / "sets"),
        str(tmp_path / "models"),
        str(tmp_path / "tracking"),
        ("2024-09", "2024-10"),
        "2024-11",
        "2024-12",
        (),
        False,
        unified_revision=1,
        rounds=1,
    )
    return req, versions


def test_windows_and_registration(common, tmp_path):
    req, versions = common
    queue = WorkflowQueue(tmp_path / "jobs")
    plans = plan_rolling(queue.root, req, 3)
    assert [p.spec.request.months() for p in plans] == [
        (("2024-09", "2024-10"), ("2024-11", "2024-12")),
        (("2024-11", "2024-12"), ("2025-01", "2025-02")),
        (("2025-01", "2025-02"), ("2025-03", "2025-04")),
    ]
    assert all(p.spec.request.training_features == ("month",) for p in plans)
    with pytest.raises(ValueError):
        enqueue_rolling(queue, plans[:2])
    with pytest.raises(ValueError):
        enqueue_rolling(queue, (plans[0], plans[2], plans[1]))
    versions["2025-04"] = "changed"
    with pytest.raises(ValueError, match="판본"):
        enqueue_rolling(queue, plans)
    assert not queue.entries()
    versions.clear()
    entries = enqueue_rolling(queue, plans)
    assert [e.workflow_id for e in entries] == [p.job.id for p in plans]


def test_policy_and_missing_features(common, tmp_path):
    req, _ = common
    with pytest.raises(ValueError, match="튜닝"):
        plan_rolling(tmp_path, replace(req, tuning_trials=1), 2)
    with pytest.raises(ValueError, match="공통 피처 부족"):
        plan_rolling(tmp_path, replace(req, training_features=("season",)), 2)
    daejeon = replace(
        req,
        region="daejeon",
        features=(),
        unified_profile=None,
        pinned_policy=None,
        training=("2025-06",),
        start="2025-07",
        end="2025-08",
    )
    folds = plan_rolling(tmp_path, daejeon, 3)
    assert all(p.spec.request.training == ("2025-06",) for p in folds)
    assert folds[-1].spec.request.end == "2025-12"
    with pytest.raises(ValueError, match="4회차"):
        plan_rolling(tmp_path, daejeon, 4)


def test_fold_mean_requires_complete_group(tmp_path):
    name = "cv03-" + "a" * 32
    queue, jobs = group(tmp_path, name=name)
    results = group_results(queue, tmp_path / "models", "seoul", name)
    rows, note = comparison_rows(results, "mae", jobs[0].id)
    assert "1.3333" in note and "2.0000" in note
    assert all(r["rank"] == r["gain"] == "—" for r in rows)
    results[-1].report["period_issue"] = "incomplete"
    assert "2/3" in comparison_rows(results, "mae", jobs[0].id)[1]
