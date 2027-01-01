"""하루 재생 기록에서 시민에게 노출된 제안과 배차 점검을 집계한다."""

import gzip
import json
import zlib
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime

from nicegui import run, ui

from .rl_actions import stacked
from .seoul_ppo import LABELS

HOURS = [f"{h:02}시" for h in range(24)]
STOCK = ["0대", "1~2대", "3~5대", "6대 이상", "미상"]
OFFERS = [("RENTAL", 100), ("RENTAL", 200), ("RETURN", 100), ("RETURN", 200)]


@dataclass
class DailyActions:
    offers: list = field(default_factory=lambda: [[0] * 4 for _ in HOURS])
    trucks: list = field(default_factory=lambda: [[0] * 3 for _ in HOURS])
    stock: list = field(default_factory=lambda: [[0] * 4 for _ in STOCK])
    destinations: Counter = field(default_factory=Counter)
    interventions: Counter = field(default_factory=Counter)
    accepted: int = 0
    points: int = 0
    delegated: int = 0


def _stock_band(value):
    if value is None:
        return 4
    return (value > 0) + (value > 2) + (value > 5)


def summarize(stream):
    result = DailyActions()
    header = json.loads(stream.readline())
    inventory = {s["id"]: s["inventory"] for s in header["stations"]}
    count = 0
    for count, line in enumerate(stream, 1):
        item = json.loads(line)
        if count > 144 or item["until"] != 600 * count:
            raise ValueError("재생 시각 불일치")
        for choice in item["choices"]:
            if choice["retry"]:
                continue
            hour = int(choice["at"] // 3600)
            if not 0 <= hour < 24:
                raise ValueError("제안 시각 범위 초과")
            index = OFFERS.index((choice["kind"], choice["offered_nominal"]))
            station = choice["destination"]
            result.offers[hour][index] += 1
            result.destinations[station] += 1
            result.stock[_stock_band(inventory.get(station))][index] += 1
            result.accepted += int(choice["accepted"])
        result.points += sum(p["approved"] for p in item["payments"])
        for check in item["truck_decisions"]:
            action = check["selected_action"]
            if action is None:
                result.delegated += 1
                continue
            hour = datetime.fromisoformat(check["at"]).hour
            result.trucks[hour][(0, 50, 100).index(action)] += 1
            if action:
                result.interventions[check["station_no"]] += 1
        # 제안 직전의 사건 순서를 추측하지 않고 구간 시작 재고를 사용한다.
        for event in item["events"]:
            inventory[event["station"]] = event["after"]
    if count != 144:
        raise ValueError("하루 기록 누락")
    return result


def read_actions(region, batch_id, row):
    from ai_backend.rebalancing.evaluation.recording import (
        checksum,
        read_manifest,
        root,
    )

    key = row["replay_id"]
    meta = read_manifest(key, region)
    folder = root(region) / key
    path = folder / "timeline.jsonl.gz"
    if (
        meta["independent_batch"] != batch_id
        or meta["scenario"] != row["policy"]
        or meta["day"] != row["day"]
        or meta["seed"] != row["seed"]
        or meta["condition"] != row["condition"]
        or meta["block_input_hash"] != row["input_hash"]
        or meta["files"]["report.json"] != row["source_hash"]
        or checksum(folder / "report.json") != row["source_hash"]
        or checksum(path) != meta["files"]["timeline.jsonl.gz"]
    ):
        raise ValueError("비교 조건 불일치")
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return summarize(stream)


def _chart(title, labels, groups, values):
    with ui.column().classes("dashboard-card w-full"):
        ui.label(title).classes("font-bold")
        ui.echart(stacked(labels, groups, values)).classes("w-full").style(
            "height:240px"
        )


def _leaders(title, counts):
    if counts:
        leaders = "  ·  ".join(
            f"{station}번 {n:,}건" for station, n in counts.most_common(5)
        )
        ui.label(f"{title} 상위 대여소  |  {leaders}").classes("text-sm")


def _render(row, data):
    offers = data.destinations.total()
    decisions = sum(map(sum, data.trucks))
    acceptance = f"{data.accepted / offers:.1%}" if offers else "해당 없음"
    ui.label(f"{row['day']} · {row['policy']} · {row['condition']}").classes(
        "text-lg font-bold"
    )
    with ui.element("div").classes("policy-stats"):
        for label, value in (
            ("마일리지 제안", f"{offers:,}건"),
            ("수락", f"{data.accepted:,}건 · {acceptance}"),
            ("당일 전체 승인", f"{data.points:,}P"),
            ("T 행동 기록", f"{decisions:,}건"),
        ):
            with ui.element("div").classes("policy-stat"):
                ui.label(label).classes("subtle")
                ui.label(value).classes("font-bold text-lg")
    ui.label(
        "무상 재시도는 제안에서 제외합니다. 승인액은 당일 정산된 전체 거래로, 제안을 수락한 거래와 다를 수 있습니다."
    ).classes("subtle")
    with ui.element("div").classes("policy-graphs"):
        if offers:
            _chart("시간별 제안 건수", LABELS["E0-A"][1:], HOURS, data.offers)
            _chart(
                "제안 대여소의 10분 구간 시작 재고별 건수",
                LABELS["E0-A"][1:],
                STOCK,
                data.stock,
            )
        if decisions:
            _chart("시간별 T 행동 기록 건수", LABELS["T"], HOURS, data.trucks)
    _leaders("제안", data.destinations)
    _leaders("50·100% 개입", data.interventions)
    ui.label(
        f"규칙 위임 {data.delegated:,}건은 0%와 구분합니다. 배차 점검 기록만 집계하며 강제 선택 여부와 실제 운송량은 나타내지 않습니다."
    ).classes("subtle")


def replay_actions(batch, pick):
    """선택한 하루만 백그라운드에서 읽고 선택이 바뀌면 이전 결과를 버린다."""

    async def analyze():
        key = pick.value
        row = next((r for r in batch["rows"] if r["replay_id"] == key), None)
        if not row:
            return
        button.disable()
        output.clear()
        with output:
            ui.label("선택한 하루의 기록을 확인하고 있습니다.")
        try:
            data = await run.io_bound(
                read_actions, batch["region"], batch["batch_id"], row
            )
        except (
            OSError,
            EOFError,
            zlib.error,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            OverflowError,
        ):
            data = None
        finally:
            if not button.is_deleted:
                button.enable()
        if output.is_deleted or pick.value != key:
            return
        output.clear()
        with output:
            if data is None:
                ui.label(
                    "해당 날짜의 행동 기록이나 비교 조건을 확인할 수 없습니다. 재생 파일과 판본을 확인하세요."
                ).classes("text-orange-900")
                return
            _render(row, data)

    button = (
        ui.button("선택한 하루 행동 분석", icon="insights", on_click=analyze)
        .props("outline")
        .mark("rl-replay-actions")
    )
    output = ui.column().classes("w-full gap-2")
    pick.on_value_change(lambda: output.clear())
