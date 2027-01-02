from dataclasses import replace
from datetime import date
from threading import Event
from types import SimpleNamespace

import pytest

from ai_backend.rebalancing import date_split_sharing
from ai_backend.rebalancing.date_split import DateRole, SplitDay, load_registered_split
from ai_backend.ui import rl_training
from ai_backend.ui.rl_runs import RunRequest, SavedRun


@pytest.mark.parametrize(
    ("region", "day", "role"),
    [
        ("seoul", date(2025, 1, 9), "excluded"),
        ("seoul", date(2025, 3, 1), "validation"),
        ("seoul", date(2025, 11, 1), "test"),
        ("daejeon", date(2026, 2, 16), "validation"),
        ("daejeon", date(2026, 9, 1), "test"),
        ("daejeon", date(2026, 12, 10), "날짜표 범위 밖"),
    ],
)
@pytest.mark.parametrize("resuming", [False, True])
def test_managed_training_rejects_protected_dates_before_loading_inputs(
    tmp_path, monkeypatch, region, day, role, resuming
):
    pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    date_split_sharing.publish_date_split(tmp_path, load_registered_split(region))
    monkeypatch.setattr(
        rl_training, "_prepare", lambda *args: pytest.fail("정책 학습 입력을 읽음")
    )
    if resuming:
        monkeypatch.setattr(
            rl_training, "read_latest", lambda *args, **kwargs: SimpleNamespace(steps=1)
        )
    request = RunRequest(
        "protected", "E", day, day, 42, 2, completed=int(resuming), region=region
    )
    with pytest.raises(ValueError, match=role):
        rl_training.train_region(tmp_path, request, lambda **kw: None, Event())


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
@pytest.mark.parametrize("stale", ["other_version", "other_contents", "no_record"])
def test_resume_rejects_a_different_or_missing_split_identity(
    tmp_path, monkeypatch, region, stale
):
    pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    split = load_registered_split(region)
    date_split_sharing.publish_date_split(tmp_path, split)
    day = split.dates(DateRole.TRAIN)[0]
    identity = split.identity()
    if stale == "other_version":
        identity["version"] = "v002"
    elif stale == "other_contents":
        changed = replace(
            split,
            days=(
                *split.days[:-1],
                SplitDay(split.last, DateRole.EXCLUDED, "품질 오류"),
            ),
        )
        identity = changed.identity()
    else:
        identity = None
    saved = SimpleNamespace(
        steps=1, spec={"date_split": identity, "inputs": {"days": {str(day): {}}}}
    )
    monkeypatch.setattr(rl_training, "read_latest", lambda *args, **kwargs: saved)
    monkeypatch.setattr(
        rl_training, "_prepare", lambda *args: pytest.fail("정책 학습 입력을 읽음")
    )
    request = RunRequest("stale", "E", day, day, 42, 2, completed=1, region=region)
    with pytest.raises(ValueError, match="체크포인트의 날짜표"):
        rl_training.train_region(tmp_path, request, lambda **kw: None, Event())


def test_resume_request_preserves_a_gap_for_the_validation_week():
    from ai_backend.rebalancing.fieldops.routing_settings import RoutingSettings

    first, last = date(2025, 2, 3), date(2025, 2, 11)
    split = load_registered_split("seoul")
    spec = {
        "region": "seoul",
        "policy": {"policy": "E"},
        "purpose": "development",
        "seed": 42,
        "predictor_version": "average",
        "date_split": split.identity(),
        "inputs": {
            "max_steps": 144,
            "days": {
                str(day): {
                    "limits": {"city_monthly": 0},
                    "routes": {"routing": RoutingSettings().input_signature()},
                }
                for day in (first, last)
            },
        },
    }
    saved = SavedRun("gap", 2, spec, [], "checksum", 0)

    request = saved.request(4)
    assert request.days == (first, last)
    assert request.split_version == split.version
    split.require_training_days(request.days)


def test_training_rejects_preview_from_a_different_split(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    split = load_registered_split("seoul")
    date_split_sharing.publish_date_split(tmp_path, split)
    day = split.dates(DateRole.TRAIN)[0]
    request = RunRequest("preview", "E", day, day, 42, 2, split_id="0" * 64)
    monkeypatch.setattr(
        rl_training, "_prepare", lambda *args: pytest.fail("정책 학습 입력을 읽음")
    )
    with pytest.raises(ValueError, match="선택 후 공유 날짜표가 바뀌었습니다"):
        rl_training.train_region(tmp_path, request, lambda **kw: None, Event())


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
@pytest.mark.parametrize("late_selection", [False, True])
def test_sparse_training_checks_model_and_all_selected_features_before_usage(
    tmp_path, monkeypatch, region, late_selection
):
    from ai_backend.rebalancing.evaluation import input_versions, supervised
    from ai_backend.rebalancing.evaluation.periods import PeriodConflict
    from ai_backend.rebalancing.evaluation.preflight import Preflight
    from ai_backend.rebalancing.regions import get_region

    monkeypatch.chdir(tmp_path)
    area = get_region(region)
    split = load_registered_split(region)
    training = split.dates(DateRole.TRAIN)
    first = next(day for day in training if day.month == 2)
    last = training[-1]
    request = RunRequest(
        "sparse",
        "E",
        training[0],
        last,
        42,
        2,
        region=region,
        model_id="model-" + "0" * 64,
        selected_days=(last, first),
    )
    metadata = {
        "model": request.model_id,
        "training_months": [f"{first.year - 1}-12"],
        "tuning_months": [f"{first.year}-02" if late_selection else f"{first.year}-01"],
    }
    source = SimpleNamespace(metadata=metadata)
    monkeypatch.setattr(supervised, "ModelCSource", lambda *a, **kw: source)
    monkeypatch.setattr(
        rl_training, "prediction_models", lambda *a: ({}, {request.model_id: tmp_path})
    )
    monkeypatch.setattr(
        rl_training, "_inputs", lambda *a: pytest.fail("학습 자료 사용")
    )

    def check_features(model, days, purpose, *, label):
        assert not late_selection and model is source and days == (first, last)
        raise PeriodConflict("피처 시각 충돌", days=[last])

    monkeypatch.setattr(input_versions, "check_feature_periods", check_features)
    inputs = SimpleNamespace(datasets=lambda drive: tmp_path)
    audit = Preflight(area, request.days, "training", request.purpose, request.run_id)
    expected = "마지막 월" if late_selection else "피처 시각 충돌"
    with pytest.raises(PeriodConflict, match=expected), audit:
        rl_training._prepare(
            tmp_path, request, lambda **kw: None, area, inputs, None, audit
        )


@pytest.mark.parametrize("policy", ["E0-A", "T"])
def test_new_calendar_rejects_one_guard_before_precompute_or_resume(
    tmp_path, monkeypatch, policy
):
    from ai_backend.rebalancing.date_split import check_resume_dates
    from ai_backend.rebalancing.experiment_settings import TRUCK_EXPERIMENT, Experiment
    from ai_backend.rebalancing.normalization_cache import _identity
    from ai_backend.rebalancing.version import execution_version

    pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    monkeypatch.chdir(tmp_path)
    split = load_registered_split("daejeon", "v002")
    date_split_sharing.publish_date_split(tmp_path, split)
    identity = split.identity()
    old = load_registered_split("daejeon").identity()
    first, guard = date(2026, 5, 30), date(2026, 5, 31)
    request = RunRequest(
        "guard",
        policy,
        first,
        guard,
        42,
        2,
        region="daejeon",
        experiment=TRUCK_EXPERIMENT if policy == "T" else Experiment(lead_minutes=2),
        split_version=split.version,
        split_id=identity["split_id"],
        precompute_only=True,
    )
    with pytest.raises(ValueError, match="검증 직전일"):
        rl_training.train_region(tmp_path, request, lambda **kw: None, Event())
    spec = {
        "date_split": identity,
        "inputs": {"days": {str(first): {}, str(guard): {}}},
        "torch": "2.16",
        "region": "daejeon",
        "execution": execution_version(
            "daejeon", "main", "average", policy, split=identity
        ),
    }
    with pytest.raises(ValueError, match="검증 직전일"):
        check_resume_dates(spec, identity, request.days)
    with pytest.raises(ValueError, match="검증 직전일"):
        _identity(spec)
    spec["inputs"]["days"].pop(str(guard))
    check_resume_dates(spec, identity, [first])
    with pytest.raises(ValueError, match="체크포인트의 학습일"):
        check_resume_dates(spec, identity, [date(2026, 5, 29)])
    with pytest.raises(ValueError, match="운영일"):
        _identity(dict(spec, date_split=old))
    assert _identity(spec) != _identity(
        dict(
            spec,
            date_split=old,
            execution=execution_version("daejeon", "main", "average", policy),
        )
    )
    args = ("daejeon", "main", "average", policy)
    assert execution_version(*args, split=old) == execution_version(*args)
    assert (
        execution_version(*args, split=identity)["environment_version"]
        == "daejeon-independent-01h-v1"
    )
    with pytest.raises(ValueError, match="내용"):
        execution_version(*args, split=dict(identity, split_id="a" * 64))


@pytest.mark.parametrize("kind", ["E", "F"])
def test_old_environment_rejects_operating_calendar(kind):
    from ai_backend.rebalancing.version import check_checkpoint, execution_version

    spec = {
        "region": "daejeon",
        "purpose": "main",
        "policy": {"policy": kind},
        "predictor_version": "average",
        "execution": execution_version("daejeon", "main", "average", kind),
        "inputs": {"days": {"2026-01-02": {}}},
    }
    record = {"schema": 2, "spec": spec}
    check_checkpoint(record, "daejeon")
    spec["date_split"] = load_registered_split("daejeon", "v001").identity()
    check_checkpoint(record, "daejeon")
    spec["date_split"] = dict(spec["date_split"], version="v002")
    with pytest.raises(ValueError, match="체크포인트의 날짜표 판본"):
        check_checkpoint(record, "daejeon")
    spec["date_split"] = load_registered_split("daejeon", "v002").identity()
    with pytest.raises(ValueError, match="독립 정책"):
        check_checkpoint(record, "daejeon")
