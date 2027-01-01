"""시나리오의 모델·날짜·시드 선택을 공유하는 로컬 배차 비교 화면."""

import json
from dataclasses import replace
from datetime import date
from queue import Empty, SimpleQueue
from threading import Event

from nicegui import run, ui

from ai_backend.rebalancing.evaluation.routing_comparison import (
    Comparison,
    compare,
    read_result,
    saved_runs,
)
from ai_backend.rebalancing.fieldops.routing_settings import (
    SPLIT_MODES,
    T08,
    routing_settings,
)


def split_strategies(strategies, mode):
    result = {}
    for key, cfg in strategies.items():
        if key == T08:
            result[key] = cfg
        elif mode == "both":
            for split, label in SPLIT_MODES.items():
                result[f"{key} · {label}"] = replace(cfg, split_mode=split)
        else:
            result[key] = replace(cfg, split_mode=mode)
    return result


def _pct(value):
    return "—" if value is None else f"{value:.2%}"


def results(report):
    rows = report["rows"]
    names = list(report["inputs"]["strategies"])
    ui.label(f"{report['created']} · {len(rows)}/{report['count']}건 완료").classes(
        "font-bold"
    )
    if "quantity_basis" not in report["inputs"]:
        ui.label(
            "구판 결과입니다. 미배정량은 기존 방문과 탐색 후보 기준이므로 현재 요청 기준과 다를 수 있습니다."
        )
    if not rows:
        ui.label("아직 완료된 비교 단위가 없습니다.")
    else:
        chart = []
        table = []
        for i, row in enumerate(rows):
            r = row["routing"]
            p95 = r["search_ms"]["p95"]
            chart.append(p95)
            requests = row.get("requests", {})
            table.append(
                {
                    "id": i,
                    "case": f"{row['day']} · {row['strategy']} · {row['repeat']}",
                    "p95": "—" if p95 is None else round(p95, 2),
                    "failed": r["failures"],
                    "attempts": r["attempts"],
                    "setup": round(r["setup_ms"]["total"], 1),
                    "timeout": _pct(r["timeout_rate"]),
                    "unassigned": r["urgent_unassigned"],
                    "normal": r["normal_unassigned"],
                    "km": round(row.get("distance_m", r["planned_m"]) / 1000, 2),
                    "completion": _pct(row.get("completion_rate")),
                    "rent": _pct(requests.get("rental", {}).get("failure_rate")),
                    "giveup": _pct(requests.get("abandonment_rate")),
                    "returns": _pct(requests.get("return", {}).get("failure_rate")),
                    "urgent": _pct(row.get("urgent_completion_rate")),
                    "empty": round(row["empty_minutes"], 1)
                    if "empty_minutes" in row
                    else "—",
                    "unit": round(row["meters_per_unit"], 1)
                    if row.get("meters_per_unit") is not None
                    else "—",
                    "violation": sum(
                        v for k, v in r.items() if k.endswith("_violations")
                    ),
                }
            )
        ui.echart(
            {
                "tooltip": {"trigger": "axis"},
                "grid": {"containLabel": True, "bottom": 20},
                "xAxis": {"type": "category", "data": [x["case"] for x in table]},
                "yAxis": {"type": "value", "name": "탐색 P95 (ms)"},
                "series": [
                    {"type": "bar", "data": chart, "itemStyle": {"color": "#0d9488"}}
                ],
            }
        ).classes("w-full h-64")
        labels = {
            "case": "검증일 · 전략 · 반복",
            "p95": "탐색 P95(ms)",
            "attempts": "탐색 횟수",
            "setup": "모델 구성 합계(ms)",
            "failed": "탐색 실패",
            "timeout": "시간 초과율",
            "unassigned": "긴급 미배정",
            "normal": "일반 미배정",
            "km": "계획 km" if report["inputs"]["samples"] else "실제 km",
            "completion": "완료율",
            "rent": "최초 대여 실패율",
            "giveup": "대여 포기율",
            "returns": "최초 반납 실패율",
            "urgent": "긴급 완료율",
            "empty": "고갈 대여소·분",
            "unit": "상하차당 m",
            "violation": "위반",
        }
        ui.table(
            columns=[{"name": k, "field": k, "label": v} for k, v in labels.items()],
            rows=table,
            row_key="id",
            pagination=10,
        ).classes("w-full max-w-full overflow-x-auto")
        ui.label(
            "미배정은 회차별 잔량 합계입니다. 동일 입력 시험에서는 시민·실제 운행 결과를 계산하지 않습니다."
        ).classes("subtle")
        with ui.expansion("상세 지표 · 회차별 작업").classes("w-full"):
            detail = ui.code(language="json").classes("w-full max-h-80 overflow-auto")

            def show(i):
                detail.set_content(json.dumps(rows[i], ensure_ascii=False, indent=2))

            ui.select(
                {r["id"]: r["case"] for r in table},
                value=0,
                on_change=lambda e: show(e.value),
            ).classes("w-full")
            show(0)
    with ui.expansion("실험 설정 · " + " / ".join(names)).classes("w-full"):
        ui.code(
            json.dumps(report["inputs"], ensure_ascii=False, indent=2), language="json"
        ).classes("w-full max-h-80 overflow-auto")


def routing_workspace(region, get_drive, read_inputs, lock):
    stop = Event()
    events = SimpleQueue()
    busy = False
    revision = 0

    def plan(settings):
        strategies = {k: routing_settings(k) for k in choices.value if k != "직접 설정"}
        if "직접 설정" in choices.value:
            strategies["직접 설정"] = replace(
                routing_settings(base.value),
                first_solution_strategy=initial.value,
                local_search_metaheuristic=local.value,
                full_ms=int(full.value),
                partial_ms=int(partial.value),
                solution_limit=int(solutions.value) or None,
                candidate_limit=int(nodes.value) or None,
            )
        return Comparison(
            settings,
            date.fromisoformat(end.value) if end.value else settings.day,
            split_strategies(strategies, split_mode.value),
            int(repeat.value),
            int(samples.value) if mode.value == "snapshot" else 0,
        )

    def refresh(key=None):
        options = saved_runs(region)
        saved.set_options(
            options, value=key if key in options else next(iter(options), None)
        )

    def reset():
        nonlocal revision
        revision += 1
        stop.set()
        output.clear()
        status.set_text("")

    def show(report):
        output.clear()
        with output:
            results(report)

    def inspect():
        if saved.value:
            try:
                show(read_result(region, saved.value))
            except (ValueError, KeyError, OSError, TypeError) as exc:
                status.set_text(f"조회 실패 · {exc}")

    def tick():
        try:
            while True:
                rev, msg = events.get_nowait()
                if rev == revision:
                    status.set_text(msg)
        except Empty:
            pass

    async def start(action):
        nonlocal busy
        if busy:
            return
        rev = revision
        try:
            settings, chosen, checkpoint = read_inputs()
            job = plan(settings)
            info = f"{job.count}건 · 탐색 한도 합계 최대 약 {job.search_budget():,.1f}초 (표본 생성·전처리·검증 시간 별도)"
            status.set_text(info)
            if action == "preview":
                return
            drive = get_drive()
            if not drive:
                raise ValueError("공유 Drive 연결이 필요합니다.")
            resume = saved.value if action == "resume" else None
            if action == "resume" and not resume:
                raise ValueError("재개할 기록을 선택하세요.")
            busy = True
            stop.clear()
            cancel.enable()
            output.clear()

            def execute():
                if not lock.acquire(blocking=False):
                    raise ValueError("이미 다른 시나리오를 검증 중입니다.")
                try:
                    return compare(
                        drive,
                        job,
                        chosen,
                        checkpoint,
                        resume=resume,
                        stop=stop,
                        progress=lambda msg: events.put((rev, msg)),
                    )
                finally:
                    lock.release()

            report = await run.io_bound(execute)
            if rev == revision and report:
                tick()
                refresh(report["id"])
                show(report)
                status.set_text(
                    "비교 완료"
                    if len(report["rows"]) == report["count"]
                    else "중단 · 완료한 단위까지 저장됨"
                )
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            ImportError,
            RuntimeError,
            EOFError,
        ) as exc:
            if rev == revision:
                tick()
                status.set_text(f"비교 불가 · {exc}")
                refresh()
        finally:
            busy = False
            cancel.disable()

    with ui.expansion("OR-Tools 배차 전략 비교", icon="local_shipping").classes(
        "w-full"
    ):
        ui.label(
            "위 검증일을 시작일로 사용합니다. 시나리오·예측기·정책·시민 시드·센터별 트럭 수는 위 설정을 공유합니다. 10분 배차를 선택하세요."
        )
        ui.label(
            "R01 명세 초안 10초 · R02 기본 100/50ms · R03 300/100ms · R04 개선 탐색 500/100ms"
        ).classes("subtle")
        with ui.row().classes("items-center w-full"):
            mode = ui.select(
                {"snapshot": "동일 입력 표본", "daily": "하루 시뮬레이션"},
                value="snapshot",
                label="비교 방식",
            ).classes("w-48")
            choices = (
                ui.select(
                    ["R01", "R02", "R03", "R04", T08, "직접 설정"],
                    value=["R01", "R02"],
                    multiple=True,
                    label="배차 전략",
                )
                .props("use-chips")
                .classes("min-w-64")
            )
            split_mode = ui.select(
                {**SPLIT_MODES, "both": "두 방식 비교"},
                value="adaptive",
                label="비교용 작업 분할",
            ).classes("w-48")
            end = ui.input("종료일 · 생략 시 하루").props("type=date")
            repeat = ui.number(
                "반복 횟수", value=1, min=1, max=30, precision=0
            ).classes("w-28")
            samples = ui.number(
                "전체·부분별 표본 수", value=1, min=1, max=100, precision=0
            ).bind_visibility_from(mode, "value", value="snapshot")
        ui.label(
            "T08은 비교용 분할 설정과 관계없이 고정 5대로 한 번만 포함합니다."
        ).classes("subtle").bind_visibility_from(
            choices, "value", lambda keys: T08 in (keys or [])
        )
        ui.label(
            "동일 입력은 R02로 하루를 실행해 전체·부분 갱신별로 처음 만나는 유효 작업을 저장합니다. R01로 하루 전체를 비교하면 수십 분 이상 걸릴 수 있습니다."
        ).classes("subtle")
        with (
            ui.row()
            .classes("items-center w-full")
            .bind_visibility_from(
                choices, "value", backward=lambda v: "직접 설정" in (v or [])
            )
        ):
            base = ui.select(["R01", "R02"], value="R02", label="비용 기준")
            initial = ui.select(
                ["PARALLEL_CHEAPEST_INSERTION", "PATH_CHEAPEST_ARC"],
                value="PARALLEL_CHEAPEST_INSERTION",
                label="초기 해",
            )
            local = ui.select(
                ["GREEDY_DESCENT", "GUIDED_LOCAL_SEARCH"],
                value="GREEDY_DESCENT",
                label="개선 탐색",
            )
            full, partial, solutions, nodes = [
                ui.number(label, value=value, min=minimum, precision=0).classes("w-44")
                for label, value, minimum in (
                    ("전체(ms)", 100, 1),
                    ("부분(ms)", 50, 1),
                    ("해 제한 · 0 무제한", 5, 0),
                    ("후보 수 · 0 무제한", 36, 0),
                )
            ]
        with ui.row():
            ui.button("탐색 시간 예산", on_click=lambda: start("preview")).props(
                "outline"
            )
            ui.button("배차 비교 실행", on_click=lambda: start("new"))
            cancel = ui.button("현재 탐색 후 중단", on_click=stop.set).props("outline")
            cancel.disable()
        status = ui.label().props('role="status"')
        with ui.row().classes("items-center w-full"):
            saved = ui.select({}, label="지역별 로컬 배차 비교 기록").classes(
                "flex-1 min-w-64"
            )
            ui.button(icon="refresh", on_click=lambda: refresh()).props("flat")
            ui.button("결과 조회", on_click=inspect)
            ui.button("같은 설정으로 재개", on_click=lambda: start("resume")).props(
                "outline"
            )
        output = ui.column().classes("w-full")
        refresh()
        ui.timer(0.5, tick)
    return reset
