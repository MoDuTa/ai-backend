"""9df5674a의 구판 합성 입력과 결과를 고정해 대전 운영일 설정의 누출을 검사한다."""

import json
from dataclasses import asdict, replace
from datetime import timedelta
from hashlib import sha256
from types import SimpleNamespace

import torch
from test_truck_policy import state

from ai_backend.rebalancing.contracts.independent import (
    HistoricalMileageView,
    MileageView,
)
from ai_backend.rebalancing.engine import EventKind, EventResult, Outcome
from ai_backend.rebalancing.engine.rewards import score_interval
from ai_backend.rebalancing.mileage_model import JointModel, MileageModel, TruckModel
from ai_backend.rebalancing.observations import (
    SlotLayout,
    encode_mileage,
    encode_observation,
)


@torch.no_grad()
def samples(region):
    result = {}
    for stock in (0, 4, 9):
        obs = replace(state(stock), region=region)
        layout = SlotLayout.union([obs.snapshot])
        day = {}
        for width in (24, 28, 57, 77) if region == "seoul" else (24, 57, 77):
            if width in (24, 28):
                model = MileageModel(layout, state_width=width)
                view = HistoricalMileageView if width == 28 else MileageView
                city = encode_mileage(view.from_input(obs), layout)
            else:
                model = (TruckModel if width == 57 else JointModel)(
                    layout, state_width=width
                )
                city = encode_observation(obs, layout=layout, state_width=width)
            for p in model.parameters():
                p.zero_()
            model.actor[-1].bias.copy_(torch.arange(model.space.width))
            model.mean.fill_(0.5)
            model.scale.fill_(2.0)
            raw = torch.tensor(city.joined())
            if width != 77:
                from ai_backend.rebalancing.policy_checkpoints import (
                    _restore_policy,
                    _stats,
                )

                restored = type(model)(layout, state_width=width).eval()
                _restore_policy(
                    restored,
                    {"spec": {"execution": {}}, "normalization": _stats(model)},
                    model.state_dict(),
                )
                assert torch.equal(restored.normalize(raw), model.normalize(raw))
                assert restored.predict(city).tolist() == model.predict(city).tolist()
            day[str(width)] = {
                "raw": raw.tolist(),
                "mask": model.space.masks(city).tolist(),
                "normalized": model.normalize(raw).tolist(),
                "action": model.predict(city).tolist(),
            }
        at = obs.snapshot.at
        event = EventResult(
            at + timedelta(minutes=3),
            EventKind.RENTAL,
            "trip",
            "a",
            stock,
            max(0, stock - 1),
            Outcome.APPLIED if stock else Outcome.EMPTY,
        )
        terms = score_interval(
            obs,
            at + timedelta(minutes=10),
            [event],
            [SimpleNamespace(station_no="a", approved=100)] if stock else [],
            [],
            {"c": 250},
            handling_seconds={"c": 60},
        ).seoul
        result[str(stock)] = {**day, "terms": asdict(terms), "score": terms.score()}
    return result


def signatures():
    with torch.random.fork_rng(devices=[]):
        return {
            r: sha256(
                json.dumps(samples(r), sort_keys=True, allow_nan=False).encode()
            ).hexdigest()
            for r in ("seoul", "daejeon")
        }


def test_legacy_policy_signatures():
    # 9df5674a의 원래 develop에서 위 samples 함수를 실행해 구한 값이다.
    assert signatures() == {
        "seoul": "4eaf9a197ff6d89dd95dd3e8fc4026cb9a3d8eaf4dd0e03bb889f6416061405c",
        "daejeon": "224aba36f5edfad79e75e15903405eb859c162d12d8537ea927d652629650b7d",
    }
