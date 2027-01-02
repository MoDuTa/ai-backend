import asyncio
import gzip
import json
from types import SimpleNamespace

import pytest
from nicegui import ui
from nicegui.testing.user_simulation import user_simulation

from ai_backend.rebalancing.evaluation import recording
from ai_backend.ui import replay_actions, rl_actions


@pytest.mark.parametrize("policy,width", [("E0-A", 5), ("T", 3)])
def test_recorded_action_choices_exclude_forced(policy, width):
    saved = SimpleNamespace(
        policy=policy,
        updates=[
            {"steps": 8, "actions": [7] + [1] * (width - 1), "forced_actions": 5},
            {"steps": 2, "actions": [4] + [0] * (width - 1), "forced_actions": 3},
        ],
    )
    assert rl_actions.action_rows(saved) == [
        (8, [2] + [1] * (width - 1), 5),
        (10, [1] + [0] * (width - 1), 3),
    ]

    async def exercise():
        async with user_simulation(lambda: rl_actions.action_panel(saved)) as user:
            await user.open("/")
            [bars] = user.find(marker="rl-action-bars").elements
            assert bars.options["xAxis"]["data"] == ["8", "10"]
            [toggle] = user.find(marker="rl-action-scope").elements
            with user:
                toggle.set_value("last")
            [pie] = user.find(marker="rl-action-pie").elements
            assert [d["value"] for d in pie.options["series"][0]["data"]] == [1] + [
                0
            ] * (width - 1)

    asyncio.run(exercise())
    saved.updates[1]["forced_actions"] = 5
    assert not rl_actions.action_rows(saved)
    saved.updates = [{"steps": 2}]
    assert not rl_actions.action_rows(saved)


def timeline():
    yield {"stations": [{"id": "a", "inventory": 2}]}
    for i in range(144):
        row = {
            "until": (i + 1) * 600,
            "choices": [],
            "events": [],
            "payments": [],
            "truck_decisions": [],
        }
        if i == 5:
            row["events"] = [{"station": "a", "after": 0}]
        if i == 6:
            choice = {
                "kind": "RENTAL",
                "at": 3610.0,
                "destination": "a",
                "offered_nominal": 200,
                "retry": False,
                "accepted": True,
            }
            row["choices"] = [
                choice,
                dict(choice, retry=True),
                dict(choice, kind="RETURN", offered_nominal=100, accepted=False),
            ]
            row["payments"] = [{"approved": 50}, {"approved": 0}]
            row["truck_decisions"] = [
                {
                    "at": "2025-03-01T01:00:00+09:00",
                    "selected_action": n,
                    "station_no": "a",
                }
                for n in (None, 0, 50, 100)
            ]
        yield row


@pytest.mark.parametrize("region", ["seoul", "daejeon"])
def test_replay_analysis_per_day(tmp_path, monkeypatch, region):
    key = "a" * 32
    folder = tmp_path / region / key
    folder.mkdir(parents=True)
    monkeypatch.setattr(recording, "root", lambda area: tmp_path / area)
    path = folder / "timeline.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as source:
        for item in timeline():
            source.write(json.dumps(item) + "\n")
    (folder / "report.json").write_text("{}")
    files = {name: recording.checksum(folder / name) for name in recording.FILES}
    row = {
        "replay_id": key,
        "policy": "T+E0-A",
        "day": "2025-03-01",
        "condition": "baseline",
        "seed": 5,
        "source_hash": files["report.json"],
        "input_hash": "a",
    }
    meta = {
        "independent_batch": "same",
        "scenario": row["policy"],
        "condition": "baseline",
        "day": row["day"],
        "files": files,
        "seed": 5,
        "block_input_hash": "a",
    }
    monkeypatch.setattr(recording, "read_manifest", lambda uid, area: meta)
    with pytest.raises(ValueError):
        replay_actions.read_actions(region, "other", row)
    result = replay_actions.read_actions(region, "same", row)
    assert result.destinations == {"a": 2}
    assert result.offers[1] == result.stock[0] == [0, 1, 1, 0]
    assert (result.accepted, result.points) == (1, 50)
    assert result.trucks[1] == [1, 1, 1]
    assert result.interventions == {"a": 2} and result.delegated == 1

    def page():
        pick = ui.select([key, "other"], value=key).mark("choose-replay")
        replay_actions.replay_actions(
            {"region": region, "batch_id": "same", "rows": [row]}, pick
        )

    async def exercise():
        async with user_simulation(page) as user:
            await user.open("/")
            user.find(marker="rl-replay-actions").click()
            await user.should_see("1건 · 50.0%")
            assert len(user.find(kind=ui.echart).elements) == 3
            [pick] = user.find(marker="choose-replay").elements
            with user:
                pick.set_value("other")
            await user.should_not_see("1건 · 50.0%")

    asyncio.run(exercise())
    path.write_bytes(b"broken")
    with pytest.raises(ValueError):
        replay_actions.read_actions(region, "same", row)
