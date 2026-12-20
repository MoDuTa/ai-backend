"""지도학습 모델 선택과 정책 학습 입력의 판본·기간 검증."""

from datetime import date
from types import SimpleNamespace

import pytest

from ai_backend.rebalancing import regions
from ai_backend.rebalancing.evaluation import supervised
from ai_backend.ui import rl_training
from ai_backend.ui.rl_runs import RunRequest

DAY = date(2025, 8, 1)
MODEL = "model-" + "f" * 64


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_model_c_pinned_before_policy_training(region, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    req = RunRequest("test", "E", DAY, DAY, 42, 10, region=region, model_id=MODEL)
    area = regions.get_region(region)
    info = {
        "model": MODEL,
        "training_months": ["2025-01"],
        "validation_months": ["2025-07"],
        "tuning_months": [],
    }

    class Source:
        metadata = info

        def __call__(self, day):
            assert day == DAY
            return "pinned"

    monkeypatch.setattr(
        rl_training, "prediction_models", lambda *args: ({}, {MODEL: tmp_path})
    )
    monkeypatch.setattr(supervised, "ModelCSource", lambda *a, **k: Source())
    monkeypatch.setattr(
        rl_training,
        "_inputs",
        lambda drive, days, report, region, inputs: inputs.load_average(drive, days[0]),
    )

    def prepare():
        return rl_training._prepare(
            tmp_path, req, lambda **kw: None, area, area.inputs()
        )

    assert prepare() == "pinned"
    info["tuning_months"] = ["2025-08"]
    with pytest.raises(ValueError, match="튜닝"):
        prepare()
    info["model"] = "another"
    with pytest.raises(ValueError, match="변경"):
        prepare()


def test_digest_covers_late_slots():
    slots = [{} for _ in range(144)]
    first = supervised.DailyForecast(DAY, slots, {}).profiles_sha256
    slots[-1]["ST0002"] = SimpleNamespace(count=2)
    assert first != supervised.DailyForecast(DAY, slots, {}).profiles_sha256
