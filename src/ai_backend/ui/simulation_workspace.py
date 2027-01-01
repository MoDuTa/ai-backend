"""지역별 지도와 지원 지역의 운행 재생·정책 비교 화면."""

import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from queue import Empty, SimpleQueue
from zipfile import BadZipFile

from nicegui import run, ui

from ai_backend.core import settings as storage_settings
from ai_backend.features.regions import DAEJEON, SEOUL
from ai_backend.rebalancing.evaluation.recording import replay as replay_validation
from ai_backend.rebalancing.regions import get_region, supported
from ai_backend.simulation.policies import compare
from ai_backend.simulation.replay import ReplaySource, replay, source_for
from ai_backend.simulation.road_routes import latest_road_day
from ai_backend.ui.regional_map import RegionalMap, fullscreen_buttons, regional_map
from ai_backend.ui.replay_compare import comparison_workspace
from ai_backend.ui.replay_playback import (
    REPLAY_TICK_SECONDS,
    road_cache_caption,
    show_replay_frame,
)
from ai_backend.ui.scenario_workspace import scenario_workspace

CACHE = storage_settings.SIMULATION_CACHE
MAP_COLORS = {
    "bike": "#1755e0",
    "route": "#4776cf",
    "detour": "#a82786",
}
SEOUL_CONTROL_COLORS = {
    "bike": "#58cdff",
    "route": "#599d98",
    "detour": "#ffbd66",
    "truck": "#aa90ff",
}
SEOUL_OPERATIONS = (
    Path(__file__).with_name("seoul_operations.js").read_text(encoding="utf-8")
)
PIN_CSS = Path(__file__).with_name("station_pins.css").read_text(encoding="utf-8")
RENDERER = Path(__file__).with_name("replay_map.js").read_text(encoding="utf-8")
ROAD_RENDERER = Path(__file__).with_name("replay_roads.js").read_text(encoding="utf-8")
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


@dataclass
class _Panel:
    container: ui.column
    show: Callable[[], None]
    pause: Callable[[], None] = lambda: None
    reset: Callable[[], None] = lambda: None


def _preview(city: RegionalMap):
    """운행 자료가 연결되기 전에도 해당 지역의 지도를 열 수 있다."""
    with ui.column().classes("simulation-layout"):
        with ui.row().classes("w-full items-center"):
            ui.label(city.title).classes("simulation-title font-bold")
            ui.badge("지도 미리보기", color="primary").props("outline")
        with ui.column().classes("dashboard-card replay-card w-full") as card:
            with ui.row().classes("w-full items-center"):
                ui.label("운행 재생과 정책 비교는 준비 중입니다.").classes(
                    "subtle flex-1"
                )
                ui.button(
                    f"{city.label} 전체 보기",
                    icon="center_focus_strong",
                    on_click=lambda: city.fit(view),
                ).props("outline")
                fullscreen_buttons()
            with ui.column().classes("w-full replay-map-box"):
                view = city.create()
            card.on("fullscreenchange", lambda: view.run_map_method("invalidateSize"))
    return view


def simulation_workspace(get_drive, models_dir=Path("data/models")):
    ui.add_css(PIN_CSS)
    ui.add_css("""
        .replay-map-box { height: 72dvh; min-height: 320px; }
        .replay-map-box > .nicegui-leaflet { height: 100%; background: #f5f6ef; }
        .replay-map-box .city-district-label {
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

    # 지도와 조작 상태를 지역별로 한 번씩만 만들고, 떠나는 화면의 요청은 무효화한다.
    container = ui.column().classes("w-full")
    panels: dict[str, _Panel] = {}
    current = None

    def pause():
        if current is not None:
            panels[current].pause()

    def reset():
        nonlocal current
        if current is not None:
            panel = panels[current]
            current = None
            panel.pause()
            panel.reset()
            panel.container.set_visibility(False)

    def enter(region=SEOUL):
        nonlocal current
        if region != current:
            reset()
        if region not in panels:
            city = regional_map(region)
            source = source_for(region)
            with container:
                panel = ui.column().classes("w-full")
            with panel:
                if source is None:
                    panel.mark("map-preview")
                    view = _preview(city)
                    panels[region] = _Panel(
                        panel, lambda: view.run_map_method("invalidateSize")
                    )
                else:
                    panel.mark(f"{region}-simulation")
                    controls = _replay_workspace(
                        city,
                        source,
                        lambda: get_drive() if current == region else None,
                        models_dir,
                        lambda: current == region,
                    )
                    panels[region] = _Panel(panel, *controls)
        current = region
        panels[region].container.set_visibility(True)
        panels[region].show()

    return enter, pause, reset


def _replay_workspace(
    city: RegionalMap, source: ReplaySource, get_drive, models_dir, is_active
):
    operations = city.region == SEOUL
    colors = SEOUL_CONTROL_COLORS if operations else MAP_COLORS
    periods = source.observations is not None
    validation = supported(city.region)
    modes = ["하루 재생"]
    if periods:
        modes.append("기간 비교")
    if validation:
        validation_label = (
            "마일리지 검증" if get_region(city.region).mileage_only else "A~G 검증"
        )
        modes.extend([validation_label, "비교·판정"])
    period_controls = []
    map_view = None
    generation = 0
    ready = busy = playing = False
    advancing = False
    rl_factory = os.environ.get("MODUTA_RL_POLICY_FACTORY", "").strip()
    comparison = None
    loaded_day = None
    updates = SimpleQueue()

    def fit_city():
        if map_view is not None:
            if operations:
                map_view.run_map_method("closePopup")
            city.fit(map_view)

    def zoom_cue(view):
        if map_view is None:
            return
        if view == "여의도":
            map_view.run_map_method("closePopup")
            map_view.run_map_method(
                "setView", [37.5275, 126.9235], 14, {"animate": False}
            )
        elif ready:
            ui.run_javascript(
                f"getElement({map_view.id})?.map?.modutaReplay?.focusNearest([37.5271,126.9328])"
            )
        else:
            map_view.run_map_method(
                "setView", [37.5271, 126.9328], 16.25, {"animate": False}
            )

    def update_travel_layers():
        if ready and map_view is not None:
            ui.run_javascript(
                f"getElement({map_view.id}).map.modutaReplay?.setTravelLayers("
                f"{json.dumps(bikes.value)}, {json.dumps(routes.value)}, {json.dumps(trucks.value)})"
            )

    def render_frame(*, smooth=False):
        views = (map_view,) if ready and map_view is not None else ()
        show_replay_frame(views, clock, int(slider.value), smooth=smooth)

    def seek():
        if not advancing:
            render_frame()

    def set_playing(value):
        nonlocal playing
        playing = value
        play.set_text("일시정지" if playing else "재생")
        play.props("icon=pause" if playing else "icon=play_arrow")

    def pause():
        if playing:
            render_frame()
        set_playing(False)

    def saved_controls(active):
        for control in (day, replay_policy, load):
            control.set_visibility(not active)
        actual.set_visibility(active)

    def toggle():
        if playing:
            # Let the current transition finish so the marker does not jump.
            set_playing(False)
        elif ready:
            if slider.value >= 1440:
                slider.set_value(0)
            set_playing(True)

    def tick():
        nonlocal advancing
        if playing:
            advancing = True
            try:
                slider.set_value(min(1440, slider.value + speed.value))
            finally:
                advancing = False
            render_frame(smooth=True)
            if slider.value >= 1440:
                set_playing(False)
        try:
            while True:
                status.set_text(f"{updates.get_nowait()} 정책 비교 중…")
        except Empty:
            pass

    def set_busy(value):
        nonlocal busy
        busy = value
        for field in (day, mode, replay_policy, load, *period_controls):
            field.set_enabled(not value)
        if periods:
            use_rl.set_enabled(not value and bool(rl_factory))

    def reset():
        nonlocal generation, ready, comparison, loaded_day, updates
        if validation:
            reset_validation()
            clear_conditions()
        saved_controls(False)
        trucks.set_visibility(False)
        generation += 1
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
        road_status.clear()
        if map_view:
            ui.run_javascript(
                f"({RENDERER})(getElement({map_view.id})?.map,null,null,{generation})"
            )
        slider.set_value(0)
        render_frame()
        if periods:
            report.clear()
        offer_details.clear()
        detour_legend.set_visibility(False)

    def enter():
        nonlocal map_view
        if map_view is None:
            with map_box:
                map_view = city.create(operations=operations)
        else:
            map_view.run_map_method("invalidateSize")

    async def open_saved(key):
        if not busy:
            mode.set_value("하루 재생")
            await execute(False, key)

    async def execute(period: bool, saved_key=None):
        nonlocal generation, ready, comparison, loaded_day, updates
        if busy or not is_active() or (period and not periods):
            return
        drive = get_drive()
        if not drive and not saved_key:
            status.set_text("데이터 목록·생성 탭에서 공유 Drive를 연결하세요.")
            return
        pause()
        generation += 1
        request = generation
        updates = SimpleQueue()
        set_busy(True)

        def current():
            return is_active() and generation == request and get_drive() == drive

        try:
            if period:
                report.clear()
                first = date.fromisoformat(start.value or "")
                last = date.fromisoformat(end.value or "")
                status.set_text("실측 재고와 대여 이력을 읽는 중…")
                result = await run.io_bound(
                    compare,
                    drive,
                    first,
                    last,
                    CACHE,
                    int(reward.value),
                    float(chance.value) / 100,
                    int(radius.value),
                    updates.put,
                    region=city.region,
                    offer_limit=int(limit.value),
                    daily_budget=int(budget.value),
                    rl_factory=rl_factory if use_rl.value else "",
                )
                if not current() or result is None:
                    return
                tick()
                keys = list(result["traces"])
                comparison = (first, last, result["traces"])
                replay_policy.set_options(
                    {"actual": "실제 이력", **{k: POLICIES[k] for k in keys}},
                    value="actual",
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
                    saved = result["baseline"]["low"] - result["fixed"]["low"]
                    if spent:
                        ui.label(
                            f"1,000P당 부족 시간 감소 {1000 * saved / spent:,.1f} 대여소·분"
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
            else:
                selected = saved_key or date.fromisoformat(day.value or "")
                selected_policy = "saved" if saved_key else replay_policy.value
                trace = snapshot_day = None
                if not saved_key and selected_policy != "actual":
                    if (
                        comparison is None
                        or not comparison[0] <= selected <= comparison[1]
                    ):
                        raise ValueError(
                            "정책 재생은 마지막 비교 기간 안의 날짜를 선택하세요."
                        )
                    snapshot_day, _, traces = comparison
                    trace = traces[selected_policy]
                if saved_key:
                    status.set_text("저장한 사건과 차량 동선을 확인하는 중…")
                    result = await run.io_bound(
                        replay_validation, saved_key, city.region
                    )
                else:
                    status.set_text(
                        "대여 이력을 읽는 중… 처음 읽는 월은 로컬에 캐시합니다."
                    )
                    result = await run.io_bound(
                        replay,
                        drive,
                        selected,
                        CACHE,
                        trace,
                        snapshot_day,
                        region=city.region,
                    )
                if not current() or result is None:
                    return
                if result["region"] != city.region:
                    raise ValueError("선택 지역과 재생 결과의 지역이 다릅니다.")
                await map_view.initialized()
                if not current():
                    return
                offer_rows = result.pop("offers")
                caption = result.pop("caption", None)
                payload = json.dumps(
                    result, ensure_ascii=True, separators=(",", ":"), allow_nan=False
                )
                control_view = (
                    f",({SEOUL_OPERATIONS}),getHtmlElement({control_metrics.id})"
                    if operations
                    else ""
                )
                road_status.clear()
                road_view = ""
                if operations and result.get("road_routes"):
                    with road_status:
                        fallback = ui.label().classes("subtle text-xs empty:hidden")
                    road_view = f",({ROAD_RENDERER}),getHtmlElement({fallback.id})"
                installed = await ui.run_javascript(
                    f"({RENDERER})(getElement({map_view.id})?.map,{payload},"
                    f"{json.dumps(colors)},{request}{control_view}{road_view})",
                    timeout=60,
                )
                if not current() or not installed:
                    return
                ready = True
                saved_controls(bool(saved_key))
                update_travel_layers()
                slider.enable()
                play.enable()
                slider.set_value(slider.value if selected == loaded_day else 0)
                loaded_day = selected
                trucks.set_visibility(bool(result.get("trucks")))
                detour_legend.set_visibility(
                    selected_policy in ("fixed", "rl", "saved")
                    or operations
                    and any(
                        len(t) > 4 and t[4] == "rerouted"
                        for t in result.get("trips", ())
                    )
                )
                offer_details.clear()
                if trace is not None:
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
                road_caption = road_cache_caption(result)
                base_caption = caption or (
                    f"{selected} · {POLICIES.get(selected_policy, '실제 이력')} · 운행 {result['mapped_trips']:,}건"
                    f" · 시각·위치 미연결 {result['excluded']:,}건 제외"
                    f"　|　대여소 위치 기준 {result['snapshot_month']} (게시일 {result['snapshot_published_on']})"
                )
                day_caption.set_text(
                    f"{' · '.join(filter(None, (base_caption, road_caption)))} "
                    f"{result.get('warning', '')}".rstrip()
                )
                status.set_text("재생 준비 완료")
        except (
            ValueError,
            OSError,
            RuntimeError,
            BadZipFile,
            TypeError,
            KeyError,
            EOFError,
            TimeoutError,
        ) as exc:
            if current():
                status.set_text(f"실행할 수 없습니다. {exc}")
        finally:
            if current():
                set_busy(False)

    with ui.column().classes("simulation-layout"):
        with ui.row().classes("w-full items-center justify-between"):
            ui.label("서울 자전거 관제 지도" if operations else city.title).classes(
                "simulation-title font-bold"
            )
            mode = ui.toggle(
                modes,
                value="하루 재생",
                on_change=pause,
            )
        status = ui.label().classes("subtle").props('role="status"')
        with (
            ui.column()
            .classes("dashboard-card replay-card w-full")
            .bind_visibility_from(mode, "value", value="하루 재생")
        ) as replay_card:
            with ui.row().classes("items-center"):
                road_day = latest_road_day(CACHE) if operations else None
                day = ui.input(
                    "재생일 (KST)", value=(road_day or source.first_day).isoformat()
                ).props("type=date outlined dense")
                replay_policy = ui.select(
                    {"actual": "실제 이력"}, value="actual", label="재생할 정책"
                ).classes("w-40")
                load = ui.button("하루 불러오기", on_click=lambda: execute(False))
                actual = ui.button(
                    "다른 하루 불러오기", on_click=lambda: saved_controls(False)
                ).props("outline")
                actual.set_visibility(False)
                if not operations:
                    ui.button(
                        f"{city.label} 전체 보기",
                        icon="center_focus_strong",
                        on_click=fit_city,
                    ).props("outline")
                bikes = ui.switch(
                    "이동 자전거 표시", value=True, on_change=update_travel_layers
                )
                routes = ui.switch(
                    "추정 이동 경로", value=False, on_change=update_travel_layers
                )
                trucks = ui.switch(
                    "보라색 트럭·동선" if operations else "주황색 트럭·동선",
                    value=True,
                    on_change=update_travel_layers,
                )
                trucks.set_visibility(False)
                fullscreen_buttons()
            if city.region == DAEJEON:
                ui.label(
                    "타슈 실제 운행 이력 · 전월 기준판과 연결되는 시민 운행만 표시합니다. "
                    "과거 실측 재고와 거치대 수는 확인되지 않았습니다."
                ).classes("subtle")
            day_caption = ui.label().classes("font-semibold")
            road_status = ui.column().classes("w-full empty:hidden")
            with (
                ui.row()
                .classes("w-full items-center gap-x-4 gap-y-1 text-sm")
                .props('role="group" aria-label="지도 범례"')
            ):
                flows = (
                    (("empty", "재고 0대"), ("failure", "첫 대여 실패"))
                    if operations
                    else (
                        ("rental", "대여가 더 많음"),
                        ("return", "반납이 더 많음"),
                        ("equal", "대여·반납 같음 (0건 포함)"),
                    )
                )
                for key, label in (
                    (
                        "bike",
                        "일반 자전거 이동"
                        if operations
                        else "이동 중인 자전거 (추정 위치)",
                    ),
                    ("route", "대여소 간 추정 경로"),
                    ("detour", "대여소 변경·우회" if operations else "우회·재탐색"),
                    *flows,
                ):
                    if key == "rental":
                        ui.label("최근 5분 대여소").classes("font-semibold")
                    with ui.row().classes("items-center gap-1.5") as item:
                        if key == "detour":
                            detour_legend = item
                            detour_legend.set_visibility(False)
                        if key in ("bike", "detour"):
                            ui.element("span").classes("rounded-full").style(
                                f"width:13px;height:13px;background:{colors[key]};"
                                "border:2px solid white;box-shadow:0 0 0 1px #92a7c6"
                            ).props('aria-hidden="true"')
                        elif key == "route":
                            item.bind_visibility_from(routes, "value")
                            ui.element("span").style(
                                f"width:23px;border-top:2px dashed {colors[key]}"
                            ).props('aria-hidden="true"')
                        elif operations:
                            ui.element("span").classes(
                                f"control-key control-key-{key}"
                            ).props('aria-hidden="true"')
                        else:
                            ui.element("span").classes("station-pin legend-pin").props(
                                f'data-flow="{key}" aria-hidden="true"'
                            )
                        ui.label(label)
            with ui.row().classes("replay-controls items-center w-full"):
                play = (
                    ui.button("재생", icon="play_arrow", on_click=toggle)
                    .props("unelevated")
                    .disable()
                )
                clock = ui.label("00:00").classes("replay-clock font-mono")
                slider = (
                    ui.slider(min=0, max=1440, step=1, value=0, on_change=seek)
                    .classes("flex-1 min-w-32")
                    .disable()
                )
                speed = (
                    ui.select(
                        {1: "천천히", 5: "기본", 15: "빠르게"},
                        value=5,
                        label="재생 속도",
                    )
                    .props("outlined dense")
                    .classes("w-28")
                )
            if operations:
                with ui.row().classes("control-map-bar w-full items-center"):
                    with ui.row().classes("control-map-cues items-center gap-1"):
                        for name, icon, handler in (
                            ("서울 전체", "crop_free", fit_city),
                            ("여의도", "place", lambda: zoom_cue("여의도")),
                            (
                                "여의나루역",
                                "my_location",
                                lambda: zoom_cue("여의나루역"),
                            ),
                        ):
                            ui.button(
                                name, icon=icon, color=None, on_click=handler
                            ).props("flat dense")
                    control_metrics = ui.element("div").classes(
                        "control-map-metrics-slot"
                    )
            map_box = ui.column().classes("w-full replay-map-box")
            if operations:
                ui.label(
                    "도로망 캐시가 있는 운행은 도로를 따라 재생하며, 기록 시각으로 이동 위치를 추정합니다. "
                    "고갈과 첫 대여 실패는 재고·실패 사건이 있는 저장 결과에서 확인할 수 있습니다."
                ).classes("subtle replay-hint")
            ui.label(
                "자전거를 누르면 출발·도착 대여소와 추정 경로가 보입니다. 지도를 확대하면 이동 방향 화살표가 표시됩니다. "
                "대여소는 클릭하거나 Tab으로 선택한 뒤 Enter를 눌러 누적 이용량을 확인할 수 있습니다."
            ).classes("subtle replay-hint")
            offer_details = ui.column().classes("w-full").classes("empty:hidden")
        replay_card.on(
            "fullscreenchange",
            lambda: map_view and map_view.run_map_method("invalidateSize"),
        )
        if periods:
            with (
                ui.column()
                .classes("dashboard-card w-full")
                .bind_visibility_from(mode, "value", value="기간 비교")
            ):
                with ui.row().classes("items-center"):
                    start = ui.input(
                        "시작일 (KST)", value=source.first_day.isoformat()
                    ).props("type=date outlined dense")
                    end = ui.input(
                        "종료일 (포함)",
                        value=(source.first_day + timedelta(days=1)).isoformat(),
                    ).props("type=date outlined dense")
                    reward = ui.number(
                        "반납 1건 지급 (P)", value=500, min=1, precision=0
                    ).classes("w-36")
                    chance = ui.number(
                        "가정 수락률 (%)", value=30, min=0, max=100
                    ).classes("w-32")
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
                    evaluate = ui.button(
                        "정책 비교 실행", on_click=lambda: execute(True)
                    )
                ui.label(
                    "반납 후 15대 이상이 되는 곳에서 반경 내 가장 가까운 2대 이하 대여소로 반납을 제안합니다. 우회 속도는 10km/h로 가정하고 도착 시 지급합니다. 부족·과잉 시간과 미충족 대여는 이 조건에서 추정한 값입니다."
                ).classes("subtle")
                report = ui.column().classes("w-full")
            period_controls.extend(
                (start, end, reward, chance, radius, limit, budget, evaluate)
            )
        if validation:
            with (
                ui.column()
                .classes("w-full")
                .bind_visibility_from(mode, "value", value=validation_label)
            ):
                reset_validation = scenario_workspace(
                    get_drive, models_dir, open_saved, region=city.region
                )
            with (
                ui.column()
                .classes("w-full")
                .bind_visibility_from(mode, "value", value="비교·판정")
            ):
                pause_pair, clear_conditions = comparison_workspace(
                    mode,
                    city,
                    RENDERER,
                    colors,
                    get_drive,
                    operations=SEOUL_OPERATIONS if operations else None,
                    road_renderer=ROAD_RENDERER if operations else None,
                )
            mode.on_value_change(pause_pair)
    ui.timer(REPLAY_TICK_SECONDS, tick)

    def pause_all():
        pause()
        if validation:
            pause_pair()

    return enter, pause_all, reset
