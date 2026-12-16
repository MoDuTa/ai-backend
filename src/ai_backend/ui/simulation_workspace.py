"""Seoul trip replay and continuous-period policy comparison."""

import json
import os
from datetime import date
from pathlib import Path
from queue import Empty, SimpleQueue
from zipfile import BadZipFile

from nicegui import run, ui

CACHE = Path("data/simulation_cache")
MAP_COLORS = {
    "bike": "#1755e0",
    "route": "#4776cf",
    "detour": "#a82786",
}
PIN_CSS = Path(__file__).with_name("station_pins.css").read_text(encoding="utf-8")
RENDERER = Path(__file__).with_name("replay_map.js").read_text(encoding="utf-8")
BASEMAP_JS = Path(__file__).with_name("seoul_basemap.js").read_text(encoding="utf-8")
BASEMAP_JSON = (
    Path(__file__).with_name("seoul_basemap.geojson").read_text(encoding="utf-8")
)
MAJOR_ROADS_JSON = (
    Path(__file__).with_name("seoul_major_roads.geojson").read_text(encoding="utf-8")
)
_boundary = json.loads(
    Path(__file__).with_name("seoul_boundary.geojson").read_text(encoding="utf-8")
)
SEOUL_RING = [[lat, lon] for lon, lat in _boundary["geometry"]["coordinates"][0]]
SEOUL_BOUNDS = [
    [min(p[i] for p in SEOUL_RING) for i in (0, 1)],
    [max(p[i] for p in SEOUL_RING) for i in (0, 1)],
]
METRICS = {
    "low": "부족 (대여소·분)",
    "high": "과잉 (대여소·분)",
    "missed": "미충족 대여 (건)",
    "redirected": "우회 반납 (건)",
    "points": "지급액 (P)",
}
POLICIES = {
    "baseline": "마일리지 없음",
    "fixed": "규칙 기반 고정 지급",
    "rl": "강화학습",
}


def simulation_workspace(get_drive, *, remote=None):
    async def load_result(operation, *args, **kwargs):
        if remote is not None:
            return await getattr(remote, operation)(status, *args, **kwargs)
        from ai_backend.simulation.policies import compare
        from ai_backend.simulation.seoul import replay

        return await run.io_bound(
            compare if operation == "compare" else replay, *args, **kwargs
        )

    map_view = None
    generation = 0
    ready = busy = playing = False
    rl_factory = (
        "" if remote else os.environ.get("MODUTA_RL_POLICY_FACTORY", "").strip()
    )
    comparison = None
    loaded_day = None
    updates = SimpleQueue()

    def fit_seoul():
        if map_view is not None:
            map_view.run_map_method(
                "fitBounds", SEOUL_BOUNDS, {"padding": [12, 12], "animate": False}
            )

    def update_travel_layers():
        if ready and map_view is not None:
            ui.run_javascript(
                f"getElement({map_view.id}).map.modutaReplay?.setTravelLayers("
                f"{json.dumps(bikes.value)}, {json.dumps(routes.value)})"
            )

    def render_frame():
        minute = int(slider.value)
        clock.set_text(f"{minute // 60:02d}:{minute % 60:02d}")
        if ready and map_view:
            ui.run_javascript(
                f"getElement({map_view.id}).map.modutaReplay?.frame({minute})"
            )

    def pause():
        nonlocal playing
        playing = False
        play.set_text("재생")

    def toggle():
        nonlocal playing
        if playing:
            pause()
        elif ready:
            if slider.value >= 1440:
                slider.set_value(0)
            playing = True
            play.set_text("일시정지")

    def tick():
        if playing:
            slider.set_value(min(1440, slider.value + speed.value))
            if slider.value >= 1440:
                pause()
        try:
            while True:
                status.set_text(f"{updates.get_nowait()} 정책 비교 중…")
        except Empty:
            pass

    def set_busy(value):
        nonlocal busy
        busy = value
        for field in (
            day,
            start,
            end,
            reward,
            chance,
            radius,
            limit,
            budget,
            mode,
            replay_policy,
            load,
            evaluate,
        ):
            field.set_enabled(not value)
        use_rl.set_enabled(not value and bool(rl_factory))

    def reset():
        nonlocal generation, ready, comparison, loaded_day, updates
        generation += 1
        if remote is not None:
            remote.invalidate()
        updates = SimpleQueue()
        set_busy(False)
        pause()
        ready = False
        comparison = loaded_day = None
        replay_policy.set_options({"actual": "실제 이력"}, value="actual")
        play.disable()
        slider.disable()
        status.set_text("")
        day_caption.set_text("")
        if map_view:
            ui.run_javascript(
                f"({RENDERER})(getElement({map_view.id})?.map,null,null,{generation})"
            )
        slider.set_value(0)
        render_frame()
        report.clear()
        offer_details.clear()
        detour_legend.set_visibility(False)

    def enter():
        nonlocal map_view
        if map_view is None:
            with map_box:
                map_view = ui.leaflet(
                    center=(37.565, 126.974),
                    zoom=11,
                    options={
                        "maxBounds": SEOUL_BOUNDS,
                        "maxBoundsViscosity": 1,
                        "zoomSnap": 0.25,
                        "minZoom": 9.5,
                        "maxZoom": 19,
                    },
                ).classes("w-full h-full rounded-lg")
                map_view.clear_layers()
                # The cutout covers tiles and replay markers outside Seoul at every zoom.
                mask = [[-85, -180], [-85, 180], [85, 180], [85, -180]]
                map_view.generic_layer(
                    name="polygon",
                    args=[
                        [mask, SEOUL_RING],
                        {
                            "pane": "shadowPane",
                            "fillRule": "evenodd",
                            "fillColor": "#edf1f3",
                            "fillOpacity": 1,
                            "stroke": False,
                            "smoothFactor": 0,
                            "interactive": True,
                            "bubblingMouseEvents": False,
                        },
                    ],
                )
                map_view.generic_layer(
                    name="polygon",
                    args=[
                        SEOUL_RING,
                        {
                            "pane": "shadowPane",
                            "fill": False,
                            "weight": 2,
                            "color": "#486976",
                            "smoothFactor": 0,
                            "interactive": False,
                        },
                    ],
                )

                def initialize_map():
                    ui.run_javascript(
                        f"({BASEMAP_JS})(getElement({map_view.id}).map,"
                        f"{BASEMAP_JSON},{MAJOR_ROADS_JSON},{json.dumps(SEOUL_BOUNDS)})"
                    )
                    fit_seoul()

                map_view.on("init", initialize_map)
        else:
            map_view.run_map_method("invalidateSize")

    async def execute(period: bool, *, saved_id=None):
        nonlocal generation, ready, comparison, loaded_day, updates
        if busy:
            return
        drive = get_drive()
        if not drive:
            status.set_text(
                "실행 PC를 선택하세요."
                if remote
                else "데이터 목록·생성 탭에서 공유 Drive를 연결하세요."
            )
            return
        pause()
        generation += 1
        request = generation
        updates = SimpleQueue()
        set_busy(True)

        def current():
            return generation == request and get_drive() == drive

        try:
            saved = saved_report = None
            selected_policy = replay_policy.value
            if saved_id is not None:
                status.set_text("Drive에서 저장된 결과 조회 중…")
                task, saved = await remote.restore(drive, saved_id)
                if not current():
                    return
                period = task.action == "policy"
                spec = None
                if period:
                    spec, saved_report = task, saved
                elif task.comparison:
                    spec, saved_report = await remote.restore(drive, task.comparison)
                    if not current():
                        return
                    if (
                        spec.action != "policy"
                        or not spec.start <= task.day <= spec.end
                        or saved_report.get("traces", {}).get(task.policy)
                        != (task.policy, task.comparison)
                    ):
                        raise ValueError(
                            "저장된 정책 재생과 비교 기록이 일치하지 않습니다."
                        )
                mode.set_value("기간 비교" if period else "하루 재생")
                if spec is not None:
                    for field, value in (
                        (start, spec.start),
                        (end, spec.end),
                        (chance, spec.acceptance * 100),
                        (reward, spec.reward),
                        (radius, spec.radius),
                        (limit, spec.limit),
                        (budget, spec.budget),
                    ):
                        field.set_value(value)
                else:
                    report.clear()
                    comparison = None
                    replay_policy.set_options({"actual": "실제 이력"}, value="actual")
                if not period:
                    day.set_value(task.day)
                    selected_policy = task.policy

            if period or saved_report is not None:
                report.clear()
                first = date.fromisoformat(start.value or "")
                last = date.fromisoformat(end.value or "")
                status.set_text("실측 재고와 대여 이력을 읽는 중…")
                result = (
                    saved_report
                    if saved_report is not None
                    else await load_result(
                        "compare",
                        drive,
                        first,
                        last,
                        CACHE,
                        int(reward.value),
                        float(chance.value) / 100,
                        int(radius.value),
                        updates.put,
                        offer_limit=int(limit.value),
                        daily_budget=int(budget.value),
                        rl_factory=rl_factory if use_rl.value else "",
                    )
                )
                if not current() or result is None:
                    return
                tick()
                keys = list(result["traces"])
                comparison = (first, last, result["traces"])
                replay_policy.set_options(
                    {"actual": "실제 이력", **{k: POLICIES[k] for k in keys}},
                    value="actual" if period else selected_policy,
                )
                with report:
                    ui.label(
                        f"{first} ~ {last} · 시작 재고가 확인된 대여소 {result['stations']:,}곳"
                    ).classes("font-bold")
                    rows = [
                        {
                            "metric": "제안한 운행 (건)",
                            **result["offers"],
                            "difference": result["offers"]["fixed"],
                        }
                    ]
                    for key, label in METRICS.items():
                        a, b = result["baseline"][key], result["fixed"][key]
                        rows.append(
                            {
                                "metric": label,
                                **{k: f"{result[k][key]:,.1f}" for k in keys},
                                "difference": f"{b - a:+,.1f}",
                            }
                        )
                    cols = [
                        {"name": k, "field": k, "label": v, "align": "left"}
                        for k, v in [
                            ("metric", "지표"),
                            *((k, POLICIES[k]) for k in keys),
                            ("difference", "고정 − 없음"),
                        ]
                    ]
                    if "rl" in keys:
                        cols.append(
                            {
                                "name": "vs_fixed",
                                "field": "vs_fixed",
                                "align": "left",
                                "label": "강화학습 − 고정",
                            }
                        )
                        for row, metric in zip(rows, [None, *METRICS]):
                            values = (
                                result["offers"]
                                if metric is None
                                else {k: result[k][metric] for k in keys}
                            )
                            row["vs_fixed"] = f"{values['rl'] - values['fixed']:+,.1f}"
                    ui.table(columns=cols, rows=rows, row_key="metric").classes(
                        "w-full"
                    )
                    spent = result["fixed"]["points"]
                    reduction = result["baseline"]["low"] - result["fixed"]["low"]
                    if spent:
                        ui.label(
                            f"1,000P당 부족 시간 감소 {1000 * reduction / spent:,.1f} 대여소·분"
                        )
                    mae = f"{result['mae']:.2f}대" if result["samples"] else "산출 불가"
                    ui.label(
                        f"무정책 정각 재고 MAE {mae} · 실측 비교 {result['samples']:,}건 ({result['coverage']:.1%})"
                    )
                    rows = [
                        {
                            "day": d["day"],
                            "policy": POLICIES[k],
                            "row_id": f"{d['day']}-{k}",
                            "low": round(d[k]["low"] - d["baseline"]["low"], 1),
                            "high": round(d[k]["high"] - d["baseline"]["high"], 1),
                            "points": d[k]["points"],
                        }
                        for d in result["days"]
                        for k in keys
                        if k != "baseline"
                    ]
                    cols = [
                        {"name": k, "field": k, "label": v, "align": "left"}
                        for k, v in [
                            ("day", "날짜"),
                            ("policy", "정책 (무지급 대비)"),
                            ("low", "부족 증감 (대여소·분)"),
                            ("high", "과잉 증감 (대여소·분)"),
                            ("points", "지급액 (P)"),
                        ]
                    ]
                    ui.table(
                        columns=cols, rows=rows, row_key="row_id", pagination=7
                    ).classes("w-full")
                    with ui.row().classes("items-center"):
                        picked = ui.select(
                            [d["day"] for d in result["days"]],
                            value=rows[0]["day"],
                            label="지도로 볼 날짜",
                        )

                        async def open_day():
                            day.set_value(picked.value)
                            replay_policy.set_value("fixed")
                            mode.set_value("하루 재생")
                            await execute(False)

                        ui.button("정책 재생 열기", on_click=open_day).props("outline")
                status.set_text(
                    f"비교 완료 · {int(reward.value):,}P · 수락률 {chance.value:g}% · 반경 {radius.value:g}m"
                )
            if not period:
                selected = date.fromisoformat(day.value or "")
                trace = snapshot_day = None
                if selected_policy != "actual" and saved is None:
                    if (
                        comparison is None
                        or not comparison[0] <= selected <= comparison[1]
                    ):
                        raise ValueError(
                            "정책 재생은 마지막 비교 기간 안의 날짜를 선택하세요."
                        )
                    snapshot_day, _, traces = comparison
                    trace = traces[selected_policy]
                status.set_text(
                    "대여 이력을 읽는 중… 처음 읽는 월은 로컬에 캐시합니다."
                )
                result = (
                    saved
                    if saved is not None
                    else await load_result(
                        "replay", drive, selected, CACHE, trace, snapshot_day
                    )
                )
                if not current() or result is None:
                    return
                await map_view.initialized()
                if not current():
                    return
                offer_rows = result["offers"]
                payload = json.dumps(
                    {k: v for k, v in result.items() if k != "offers"},
                    ensure_ascii=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                installed = await ui.run_javascript(
                    f"({RENDERER})(getElement({map_view.id})?.map,{payload},{json.dumps(MAP_COLORS)},{request})",
                    timeout=60,
                )
                if not current() or not installed:
                    return
                ready = True
                update_travel_layers()
                slider.enable()
                play.enable()
                slider.set_value(slider.value if selected == loaded_day else 0)
                loaded_day = selected
                detour_legend.set_visibility(selected_policy in ("fixed", "rl"))
                offer_details.clear()
                if selected_policy != "actual":
                    with (
                        offer_details,
                        ui.expansion(f"당일 정책 제안 {len(offer_rows):,}건").classes(
                            "w-full"
                        ),
                    ):
                        columns = [
                            {"name": k, "field": k, "label": v, "align": "left"}
                            for k, v in (
                                ("time", "제안 시각"),
                                ("trip", "운행 ID"),
                                ("planned", "원래 반납소"),
                                ("target", "제안 반납소"),
                                ("extra", "추가 이동 (초)"),
                                ("decision", "수락 여부"),
                            )
                        ]
                        ui.table(
                            columns=columns,
                            rows=offer_rows,
                            row_key="trip",
                            pagination=8,
                        ).classes("w-full")
                render_frame()
                day_caption.set_text(
                    f"{selected} · {POLICIES.get(selected_policy, '실제 이력')} · 운행 {result['mapped_trips']:,}건"
                    f" · 시각·좌표 불완전 {result['excluded']:,}건 제외"
                    f"　|　대여소 위치 기준 {result['snapshot_month']} (게시일 {result['snapshot_published_on']})"
                )
                status.set_text("재생 준비 완료")
        except (ValueError, OSError, RuntimeError, BadZipFile, TypeError) as exc:
            if current():
                status.set_text(f"실행할 수 없습니다. {exc}")
        finally:
            if current():
                set_busy(False)

    ui.add_css(PIN_CSS)
    ui.add_css("""
        .replay-map-box { height: 72dvh; min-height: 320px; }
        .replay-map-box > .nicegui-leaflet { height: 100%; background: #f5f6ef; }
        .replay-map-box .seoul-district-label {
            background: transparent; border: 0; box-shadow: none; padding: 0;
            color: #566561; font: 600 12px/1.2 sans-serif;
            text-shadow: 0 0 3px #fff, 0 0 5px #fff;
        }
        .replay-card:not(:fullscreen) .exit-map-fullscreen,
        .replay-card:fullscreen .enter-map-fullscreen { display: none; }
        .replay-card:fullscreen {
            width: 100%; height: 100%; border: 0; border-radius: 0;
            padding: 10px; gap: 8px; overflow: auto; flex-wrap: nowrap;
        }
        .replay-card:fullscreen .replay-map-box { flex: 1 0 150px; min-height: 0; }
        .replay-card:fullscreen > :not(.replay-map-box) { flex-shrink: 0; }
        .replay-card:fullscreen .replay-hint { display: none; }
    """)
    with ui.column().classes("w-full px-2 sm:px-4 py-4 gap-4"):
        with ui.row().classes("w-full items-center justify-between"):
            ui.label("서울 따릉이 시뮬레이션").classes("text-2xl font-bold")
            mode = ui.toggle(
                ["하루 재생", "기간 비교"], value="하루 재생", on_change=pause
            )
        if remote:
            with ui.row().classes("w-full items-center"):
                saved_job = (
                    ui.input("완료한 시뮬레이션 작업 ID", placeholder="job-…")
                    .props("outlined dense")
                    .classes("flex-1")
                )
                ui.button(
                    "저장 결과 열기",
                    icon="history",
                    on_click=lambda: execute(False, saved_id=saved_job.value.strip()),
                ).props("outline")
        status = ui.label().classes("subtle").props('role="status"')
        with (
            ui.column()
            .classes("dashboard-card replay-card w-full")
            .bind_visibility_from(mode, "value", value="하루 재생")
        ) as replay_card:
            with ui.row().classes("items-center"):
                day = ui.input("재생일 (KST)", value="2022-01-01").props(
                    "type=date outlined dense"
                )
                replay_policy = ui.select(
                    {"actual": "실제 이력"}, value="actual", label="재생할 정책"
                ).classes("w-40")
                load = ui.button("하루 불러오기", on_click=lambda: execute(False))
                ui.button(
                    "서울 전체 보기", icon="center_focus_strong", on_click=fit_seoul
                ).props("outline")
                bikes = ui.switch(
                    "이동 자전거 표시", value=True, on_change=update_travel_layers
                )
                routes = ui.switch(
                    "추정 이동 경로", value=False, on_change=update_travel_layers
                )
                ui.button("지도 전체화면", icon="fullscreen").props("outline").classes(
                    "enter-map-fullscreen"
                ).on(
                    "click",
                    js_handler="e => e.currentTarget.closest('.replay-card').requestFullscreen()",
                )
                ui.button("전체화면 종료", icon="fullscreen_exit").props(
                    "outline"
                ).classes("exit-map-fullscreen").on(
                    "click", js_handler="() => document.exitFullscreen()"
                )
            day_caption = ui.label().classes("font-semibold")
            with (
                ui.row()
                .classes("w-full items-center gap-x-5 gap-y-1 text-sm")
                .props('role="group" aria-label="지도 범례"')
            ):
                for key, label in (
                    ("bike", "이동 중인 자전거 (추정 위치)"),
                    ("route", "대여소 간 추정 경로"),
                    ("detour", "수락 후 우회 반납"),
                    ("rental", "대여가 더 많음"),
                    ("return", "반납이 더 많음"),
                    ("equal", "대여·반납 같음 (0건 포함)"),
                ):
                    if key == "rental":
                        ui.label("최근 5분 대여소").classes("font-semibold")
                    with ui.row().classes("items-center gap-1.5") as item:
                        if key == "detour":
                            detour_legend = item
                            detour_legend.set_visibility(False)
                        if key in ("bike", "detour"):
                            ui.element("span").classes("rounded-full").style(
                                f"width:13px;height:13px;background:{MAP_COLORS[key]};"
                                "border:2px solid white;box-shadow:0 0 0 1px #92a7c6"
                            ).props('aria-hidden="true"')
                        elif key == "route":
                            item.bind_visibility_from(routes, "value")
                            ui.element("span").style(
                                f"width:23px;border-top:2px dashed {MAP_COLORS[key]}"
                            ).props('aria-hidden="true"')
                        else:
                            ui.element("span").classes("station-pin legend-pin").props(
                                f'data-flow="{key}" aria-hidden="true"'
                            )
                        ui.label(label)
            map_box = ui.column().classes("w-full replay-map-box")
            with ui.row().classes("items-center w-full"):
                play = ui.button("재생", on_click=toggle).props("outline").disable()
                clock = ui.label("00:00").classes("font-mono")
                slider = (
                    ui.slider(min=0, max=1440, step=1, value=0, on_change=render_frame)
                    .classes("flex-1")
                    .disable()
                )
                speed = ui.select(
                    {1: "1분씩", 5: "5분씩", 15: "15분씩"}, value=5, label="재생 간격"
                ).classes("w-24")
            ui.label(
                "대여소를 클릭하거나 Tab으로 선택한 뒤 Enter를 누르면 당일 누적 대여·반납 건수를 볼 수 있습니다."
            ).classes("subtle replay-hint")
            offer_details = ui.column().classes("w-full").classes("empty:hidden")
        replay_card.on(
            "fullscreenchange",
            lambda: map_view and map_view.run_map_method("invalidateSize"),
        )
        with (
            ui.column()
            .classes("dashboard-card w-full")
            .bind_visibility_from(mode, "value", value="기간 비교")
        ):
            with ui.row().classes("items-center"):
                start = ui.input("시작일 (KST)", value="2022-01-01").props(
                    "type=date outlined dense"
                )
                end = ui.input("종료일 (포함)", value="2022-01-02").props(
                    "type=date outlined dense"
                )
                reward = ui.number(
                    "반납 1건 지급 (P)", value=500, min=1, precision=0
                ).classes("w-36")
                chance = ui.number("가정 수락률 (%)", value=30, min=0, max=100).classes(
                    "w-32"
                )
                radius = ui.number(
                    "우회 반경 (m)", value=300, min=1, precision=0
                ).classes("w-32")
                limit = ui.number(
                    "하루 제안 한도 (건)", value=100, min=0, precision=0
                ).classes("w-36")
                budget = ui.number(
                    "하루 예산 (P)", value=30000, min=0, precision=0
                ).classes("w-36")
                use_rl = ui.switch(
                    "강화학습 포함" if rl_factory else "강화학습 · 모델 미연결",
                    value=False,
                )
                use_rl.set_enabled(bool(rl_factory))
                evaluate = ui.button("정책 비교 실행", on_click=lambda: execute(True))
            ui.label(
                "반납 후 15대 이상이 되는 곳에서 반경 내 가장 가까운 2대 이하 대여소로 반납을 제안합니다. 우회 속도는 10km/h로 가정하고 도착 시 지급합니다. 부족·과잉 시간과 미충족 대여는 이 조건에서 추정한 값입니다."
            ).classes("subtle")
            report = ui.column().classes("w-full")
    ui.timer(0.6, tick)
    return enter, pause, reset
