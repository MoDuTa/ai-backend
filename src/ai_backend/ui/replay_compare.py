"""두 지도는 같은 하루를 보여준다. 채택 판정에는 별도의 일괄 검증만 사용한다."""

import json
from pathlib import Path

from nicegui import run, ui

from ai_backend.core.settings import SIMULATION_CACHE
from ai_backend.features.regions import SEOUL
from ai_backend.rebalancing.evaluation.holdout import blockers, history
from ai_backend.rebalancing.evaluation.recording import read_manifest, saved_options
from ai_backend.rebalancing.evaluation.replay_comparison import (
    check_replay_inputs,
    compare_replays,
    improvement,
)
from ai_backend.rebalancing.evaluation.replay_metrics import SEOUL_COST_PER_KM
from ai_backend.rebalancing.regions import get_region
from ai_backend.simulation.road_routes import attach_cached_roads

from .policy_condition_results import condition_workspace
from .replay_playback import (
    REPLAY_TICK_SECONDS,
    REPLAY_TRANSITION_MS,
    road_cache_caption,
)

LINK_MAPS = (
    Path(__file__).with_name("replay_compare_clock.js").read_text(encoding="utf-8")
)
REPLAY_CHUNK_SIZE = 256_000

CHECKS = {
    "fewer_failures": "첫 실패 감소",
    "rental_failure_rate": "대여 실패율 유지·감소",
    "return_failure_rate": "반납 실패율 유지·감소",
    "distance_m": "주행거리 유지·감소",
    "daily_budget": "일 예산 준수 (구판)",
    "monthly_budget": "월 잔액 준수",
    "forecast_ready": "예측·재고 기준 확보",
}
DIRECTIONS = {"": "전체", "rental": "대여", "return": "반납"}


def percent(value):
    return "산출 불가" if value is None else f"{value:.2%}"


def _improved(a, b):
    value = improvement(a, b)
    return "산출 불가" if value is None else f"{value:+.2%}"


def location_rows(groups, scope, direction, worse_only):
    left, right = (item[scope] for item in groups)
    count = direction or "attempts"
    failed = direction + "_failed" if direction else "failures"
    rate = direction + "_failure_rate" if direction else "failure_rate"
    rows = []
    for key, a in left.items():
        b = right[key]
        diff = b.get(failed, 0) - a.get(failed, 0)
        delta = (
            b[rate] - a[rate] if a[rate] is not None and b[rate] is not None else None
        )
        if worse_only and diff <= 0 and (delta is None or delta <= 0):
            continue
        rows.append(
            {
                "key": key,
                "left": f"{a.get(failed, 0):,} / {a.get(count, 0):,}",
                "right": f"{b.get(failed, 0):,} / {b.get(count, 0):,}",
                "rateA": percent(a[rate]),
                "rateB": percent(b[rate]),
                "diff": diff,
                "gain": _improved(a[rate], b[rate]),
            }
        )
    return sorted(rows, key=lambda r: (-r["diff"], r["key"]))


def _breakdown(groups, maps):
    def update():
        query = (search.value or "").strip().casefold()
        table.rows = [
            row
            for row in location_rows(groups, scope.value, kind.value, worse.value)
            if query in row["key"].casefold()
        ]
        table.pagination = {"rowsPerPage": 8, "page": 1}
        table.update()
        total.set_text(f"{len(table.rows):,}곳")

    with ui.row().classes("items-center w-full"):
        scope = ui.toggle(
            {"district": "자치구", "center": "센터", "station": "대여소"},
            value="district",
        )
        kind = ui.toggle(DIRECTIONS, value="")
        worse = ui.switch("실패 건수 또는 실패율 증가만")
        search = ui.input("이름·번호 검색").props("clearable dense")
        total = ui.label().classes("subtle")
    cols = [
        {
            "name": k,
            "field": k,
            "label": v,
            "align": "left" if k == "key" else "right",
            "sortable": k in ("diff", "key"),
        }
        for k, v in (
            ("key", "구분"),
            ("left", "기준 실패 / 요청"),
            ("rateA", "기준 실패율"),
            ("right", "비교 실패 / 요청"),
            ("rateB", "비교 실패율"),
            ("diff", "실패 증감(건)"),
            ("gain", "실패율 개선율"),
        )
    ]
    table = (
        ui.table(columns=cols, rows=[], row_key="key", pagination=8)
        .classes("w-full")
        .props("dense flat")
    )

    async def focus(event):
        if scope.value != "station" or len(maps) != 2:
            return
        key = event.args[1]["key"]
        if key not in groups[0]["station"]:
            return
        # 첫 지도에서만 이동하면 moveend로 둘째 지도가 따라온다.
        code = ",".join(
            f"getElement({m.id})?.map?.modutaReplay?.focusStation({json.dumps(key)}, {json.dumps(i == 0)})"
            for i, m in enumerate(maps)
        )
        try:
            if not await ui.run_javascript(f"[{code}].every(Boolean)", timeout=30):
                ui.notify("좌표가 없어 지도에 표시할 수 없는 대여소입니다.")
        except TimeoutError:
            ui.notify("지도 응답이 지연됩니다. 재생을 멈추고 다시 선택하세요.")

    table.on("rowClick", focus)
    for control in (scope, kind, worse, search):
        control.on_value_change(update)
    update()
    ui.label(
        "대여소 행을 누르면 두 지도에서 해당 시각의 모의 재고를 확인할 수 있습니다."
    ).classes("subtle")
    ui.label(
        "첫 시도만 집계합니다. 개선율은 (기준 실패율 − 비교 실패율) ÷ 기준 실패율입니다. 기준이 0이거나 요청이 없으면 산출하지 않습니다."
    ).classes("subtle")


def _totals(groups, costs, city_label):
    a, b = [v["city"][f"{city_label} 전체"] for v in groups]
    with ui.element("div").classes("w-full grid grid-cols-2 lg:grid-cols-4 gap-3"):
        for title, field in (
            ("첫 실패 건수", "failures"),
            ("전체 실패율", "failure_rate"),
            ("대여 실패율", "rental_failure_rate"),
            ("반납 실패율", "return_failure_rate"),
        ):
            x, y = a[field], b[field]
            with ui.column().classes("rounded-lg border p-3 gap-1"):
                ui.label(title).classes("subtle")
                ui.label(
                    f"{x:,} → {y:,}"
                    if field == "failures"
                    else f"{percent(x)} → {percent(y)}"
                ).classes("text-lg font-bold")
                ui.label(f"개선율 {_improved(x, y)}").classes("text-sm")
    x, y = costs
    with ui.row().classes("w-full gap-x-6 text-sm"):
        if x.get("above_racks") is not None and y.get("above_racks") is not None:
            ui.label(f"거치대 초과 반납  {x['above_racks']:,} → {y['above_racks']:,}건")
        for key, label, unit in (
            ("points", "승인액", "P"),
            ("distance", "주행거리", "km"),
            ("detour", "우회 시간", "분"),
            ("moves", "우회 후 거래", "건"),
        ):
            fmt = ",.1f" if key in ("distance", "detour") else ","
            ui.label(f"{label}  {x[key]:{fmt}} → {y[key]:{fmt}}{unit}")


def _policy_label(meta):
    kind = meta["policy"]["kind"]
    return {"rule": "규칙 정책", "none": "마일리지 없음"}.get(kind, "AI 정책")


def _default_pair(options, region):
    records = []
    for key in options:
        try:
            records.append((key, read_manifest(key, region)))
        except (KeyError, OSError, TypeError, ValueError):
            continue
    reference = [(k, m) for k, m in records if m["policy"]["kind"] == "rule"]
    candidates = [
        (k, m) for k, m in records if m["policy"]["kind"] not in ("rule", "none")
    ]
    fallback = None
    for key, first in reference:
        for target, second in candidates:
            if first["day"] != second["day"]:
                continue
            try:
                warnings = check_replay_inputs(first, second, region)
            except (KeyError, TypeError, ValueError):
                continue
            if not warnings:
                return key, target
            if fallback is None:
                fallback = key, target
    return fallback or (next(iter(options), None), None)


def _live_readouts(meta, regional_price):
    ids = []
    with ui.element("div").classes("w-full grid grid-cols-1 sm:grid-cols-3 gap-2"):
        for title, detail in (
            ("대여 실패율", "선택 시각까지 최초 실패 / 판정 가능한 요청"),
            ("고갈 대여소", "선택 시각에 재고 0대 / 재고 확인 운영 대여소"),
            (
                "운영비 추정" if regional_price else "운영량",
                "선택 시각까지 누적 승인액과 차량 주행거리",
            ),
        ):
            with ui.column().classes("rounded-lg border p-3 gap-1"):
                ui.label(title).classes("font-bold")
                ui.label(detail).classes("subtle text-xs")
                cells = []
                for label in [*map(_policy_label, meta), "비교 − 기준"]:
                    with ui.row().classes("w-full justify-between gap-1 text-sm"):
                        ui.label(label)
                        cells.append(
                            ui.label("—").classes("font-semibold tabular-nums").id
                        )
                ids.append(cells)
    return ids


async def _install_comparison_map(
    view, payload, renderer, colors, operations, roads, *, fallback_label=None
):
    """Keep large route and event payloads out of a single socket message."""
    await view.initialized()
    target = f"getElement({view.id})?.map"
    data = json.dumps(
        payload, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    )
    extras = f",({operations}),null" if operations else ""
    if extras and roads:
        extras += f",({roads})"
        if fallback_label is not None:
            extras += f",getHtmlElement({fallback_label.id})"
    if len(data) <= REPLAY_CHUNK_SIZE:
        command = f"({renderer})({target},{data},{json.dumps(colors)},1{extras})"
    else:
        for start in range(0, len(data), REPLAY_CHUNK_SIZE):
            chunk = json.dumps(data[start : start + REPLAY_CHUNK_SIZE])
            if not await ui.run_javascript(
                f"(() => {{const map={target}; if (!map) return false; "
                f"if ({start} === 0) map.modutaReplayPayload=[]; "
                f"map.modutaReplayPayload.push({chunk}); return true;}})()",
                timeout=30,
            ):
                raise RuntimeError("비교 지도 자료를 전달하지 못했습니다.")
        command = (
            f"(() => {{const map={target}; if (!map) return false; "
            "const parts=map.modutaReplayPayload; delete map.modutaReplayPayload; "
            f"return ({renderer})(map,JSON.parse(parts.join('')),{json.dumps(colors)},1{extras});"
            "})()"
        )
    if not await ui.run_javascript(command, timeout=90):
        raise RuntimeError("비교 지도 초기화에 실패했습니다.")


def _purpose_label(entry):
    return {"main": "본 실험", "development": "개발용 · 참고 전용"}.get(
        entry.get("purpose"), "용도 미기록 · 참고 전용"
    )


def _decision(entry):
    ui.label(_purpose_label(entry)).classes("font-bold")
    decision = entry["decision"]
    delta = entry["differences"]["F-E"]
    if entry.get("return_limit") == "unlimited":
        ui.label(
            f"시민 반납 상한 없음 · F − E 거치대 초과 반납 {delta['accepted_above_racks']:+,}건 · "
            f"초과 재고 합계 {delta['excess_bike_slots']:+,}대·10분"
        ).classes("subtle")
    ui.label(f"{decision['verdict']} · {decision['recommendation']}").classes(
        "font-bold text-lg"
    )
    ui.label(
        f"F − E 첫 실패 {delta['failures']:+,}건 · 악화 지점 사례 {decision['worsened_station_cases']:,}건 · 주행거리 {delta['distance_m'] / 1000:+,.1f}km"
    )
    with ui.row().classes("items-center"):
        for k, flag in decision["F_vs_E"].items():
            ui.badge(
                f"{CHECKS[k]} · "
                + {True: "충족", False: "미충족", None: "산출 불가"}[flag],
                color="teal" if flag else "deep-orange",
            )
    if entry["phase"] == "validation":
        reasons = blockers(entry)
        ui.label(
            "최종 시험 보류 · " + " / ".join(reasons)
            if reasons
            else "후보 요건 충족 · 최종 시험 명령에서 입력 판본과 날짜를 다시 확인합니다."
        )
    else:
        ui.label(
            f"고정한 검증 {entry['candidate']} · 시험일 {', '.join(entry['test_dates'])}"
        )
    ui.label(f"일괄 실행 ID {entry['run_id']}").classes("subtle")


def comparison_workspace(
    mode,
    city,
    renderer,
    colors,
    get_drive=lambda: None,
    *,
    operations=None,
    road_renderer=None,
):
    mileage_only = get_region(city.region).mileage_only
    playing = busy = False
    advancing = False
    maps = []
    records = {}
    slider = clock = play = None

    def set_playing(value):
        nonlocal playing
        playing = value
        if play is not None:
            play.set_text("일시정지" if playing else "재생")
            play.props("icon=pause" if playing else "icon=play_arrow")

    def pause():
        if playing and slider is not None:
            frame()
        set_playing(False)

    def tick():
        nonlocal advancing
        if playing and mode.value == "비교·판정":
            advancing = True
            try:
                slider.set_value(min(1440, slider.value + 5))
            finally:
                advancing = False
            frame(smooth=True)
            if slider.value >= 1440:
                set_playing(False)

    def frame(*, smooth=False):
        if maps:
            duration = REPLAY_TRANSITION_MS if smooth else 0
            ui.run_javascript(
                f"getElement({maps[0].id})?.map?.modutaReplayPair?.("
                f"{int(slider.value)},{duration},getHtmlElement({clock.id}))"
            )

    def seek():
        if not advancing:
            frame()

    def toggle():
        if playing:
            set_playing(False)
        else:
            if slider.value >= 1440:
                slider.set_value(0)
            set_playing(True)

    def show_decision():
        verdict.clear()
        if batch.value in records:
            with verdict:
                _decision(records[batch.value])

    def refresh():
        if busy:
            return
        try:
            options, errors = saved_options(city.region)
            keys = list(options)
            first, second = _default_pair(options, city.region)
            for control, default in ((left, first), (right, second)):
                control.set_options(
                    options,
                    value=control.value if control.value in options else default,
                )
            load.set_enabled(len(keys) > 1)
            if mileage_only:
                refresh_conditions({})
                status.set_text(f"하루 기록 {len(keys)}건 · 읽기 오류 {errors}건")
                return
            entries, invalid = history(city.region)
            records.clear()
            records.update({e["run_id"]: e for e in entries})
            refresh_conditions(records)
            labels = {
                k: f"{_purpose_label(e)} · {'일괄 검증' if e['phase'] == 'validation' else '최종 시험'} · {e['decision']['verdict']} · {k[:8]}"
                for k, e in records.items()
            }
            batch.set_options(labels, value=next(iter(labels), None))
            show_decision()
            status.set_text(
                f"하루 기록 {len(keys)}건 · 일괄 결과 {len(records)}건 · 읽기 오류 {errors + invalid}건"
            )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            status.set_text(f"목록 확인 실패 · {exc}")

    def reset_view():
        if maps:
            city.fit(maps[0])

    async def render(result):
        nonlocal slider, clock, play
        payloads = result.pop("maps")
        timeline = [payload.pop("comparison_frames") for payload in payloads]
        fallback_labels = []
        with body:
            if result["warnings"]:
                ui.label("참고 비교 · " + " / ".join(result["warnings"])).classes(
                    "text-amber-900 font-semibold"
                )
            ui.label(f"{city.label} 전체 · 선택 시각 비교").classes("font-bold")
            cell_ids = _live_readouts(result["meta"], city.region == SEOUL)
            if city.region == SEOUL:
                base_cost, comparison_cost = [
                    r["operating_krw"] for r in result["costs"]
                ]
                ui.label(
                    f"하루 운영비 추정(종료 정산 포함) · 기준 {base_cost:,.0f}원 · 비교 {comparison_cost:,.0f}원"
                    f" · 비교 − 기준 {comparison_cost - base_cost:+,.0f}원"
                ).classes("font-semibold text-sm")
                ui.label(
                    f"모의 운영비 = 승인 1P당 1원 + 주행거리 × {SEOUL_COST_PER_KM}원/km. "
                    "자정 이후 종료 정산은 하루 합계에 반영합니다. "
                    "비용 차이는 반올림 전 금액으로 계산합니다. "
                    "차량 거리는 직전 10분 마감 기준이며, 구간 거리가 없는 이전 기록은 하루 합계에서 확인할 수 있습니다."
                ).classes("subtle text-xs")
            with ui.row().classes("replay-controls w-full items-center"):
                play = (
                    ui.button("재생", icon="play_arrow", on_click=toggle)
                    .props("unelevated")
                    .disable()
                )
                clock = ui.label("00:00").classes("replay-clock font-mono")
                slider = (
                    ui.slider(min=0, max=1440, value=0, step=1, on_change=seek)
                    .classes("flex-1 min-w-40")
                    .disable()
                )
                ui.button(f"{city.label} 전체", on_click=reset_view).props("flat")
            if operations:
                with ui.row().classes("items-center gap-4 text-xs"):
                    for key, label in (
                        ("bike", "일반 자전거 이동"),
                        ("detour", "대여소 변경·우회"),
                    ):
                        with ui.row().classes("items-center gap-1.5"):
                            ui.element("span").classes("rounded-full").style(
                                f"width:9px;height:9px;background:{colors[key]}"
                            ).props('aria-hidden="true"')
                            ui.label(label)
            with (
                ui.element("div")
                .classes("w-full grid grid-cols-2 gap-3 overflow-x-auto")
                .style("grid-template-columns:repeat(2,minmax(310px,1fr))")
            ):
                for side, meta, payload in zip(
                    ("기준", "비교"), result["meta"], payloads, strict=True
                ):
                    with ui.column().classes("w-full min-w-0 gap-1"):
                        ui.label(
                            f"{side} · {_policy_label(meta)} · {meta['scenario']} · {meta['day']} · 시드 {meta['seed']}"
                        ).classes("font-bold")
                        caption = road_cache_caption(payload)
                        if caption:
                            ui.label(caption).classes("subtle text-xs")
                        fallback = None
                        if operations and road_renderer and payload.get("road_routes"):
                            fallback = ui.label().classes("subtle text-xs empty:hidden")
                        fallback_labels.append(fallback)
                        with (
                            ui.column()
                            .classes("replay-map-box w-full")
                            .style("height:46vh")
                        ):
                            maps.append(city.create(operations=bool(operations)))

            def layers():
                args = json.dumps([bikes.value, routes.value, trucks.value])
                ui.run_javascript(
                    ";".join(
                        f"getElement({m.id})?.map?.modutaReplay?.setTravelLayers(...{args})"
                        for m in maps
                    )
                )

            with ui.row().classes("items-center"):
                bikes = ui.switch("시민 이동", value=True, on_change=layers)
                routes = ui.switch(
                    "전체 추정 경로와 우회", value=False, on_change=layers
                )
                trucks = ui.switch("트럭 동선", value=True, on_change=layers)
                ui.label(
                    "자전거를 누르면 해당 이동의 출발·도착 대여소와 추정 경로가 표시됩니다."
                ).classes("subtle")
            with ui.expansion("실행 조건과 적용 범위").classes("w-full"):
                for name, payload in zip(("기준", "비교"), payloads, strict=True):
                    ui.label(f"{name} · {payload['caption']}")
            with ui.expansion(f"{city.label} 전체 · 하루 합계와 지역별 상세").classes(
                "w-full"
            ):
                _totals(result["groups"], result["costs"], city.label)
                _breakdown(result["groups"], maps)
        for view, payload, fallback in zip(
            maps, payloads, fallback_labels, strict=True
        ):
            await _install_comparison_map(
                view,
                payload,
                renderer,
                colors,
                operations,
                road_renderer,
                fallback_label=fallback,
            )
        await ui.run_javascript(
            f"({LINK_MAPS})([getElement({maps[0].id}).map,getElement({maps[1].id}).map],"
            f"{json.dumps(timeline, separators=(',', ':'))},"
            f"{json.dumps(cell_ids)}.map(row => row.map(id => getHtmlElement(id))),"
            f"{SEOUL_COST_PER_KM if city.region == SEOUL else 'null'})",
            timeout=30,
        )
        layers()
        slider.enable()
        play.enable()

    def read_local_pair(first, second, drive):
        result = compare_replays(
            first, second, city.region, road_cache=SIMULATION_CACHE
        )
        if city.region == SEOUL:
            attach_cached_roads(SIMULATION_CACHE, drive, result["maps"])
        return result

    async def load_pair():
        nonlocal busy, play
        if busy:
            return
        if not left.value or not right.value:
            status.set_text("같은 날의 기준과 비교 실행을 모두 선택하세요.")
            return
        busy = True
        pause()
        play = None
        body.clear()
        maps.clear()
        for c in (left, right, load, refresh_button):
            c.disable()
        try:
            status.set_text("두 실행의 입력과 사건을 확인하는 중…")
            result = await run.io_bound(
                read_local_pair, left.value, right.value, get_drive()
            )
            if result is None:
                return
            status.set_text(f"{city.label} 지도 두 개를 준비하는 중…")
            await render(result)
            status.set_text("동시 재생 준비 완료 · 시간은 두 지도에 함께 적용됩니다.")
        except (
            KeyError,
            TypeError,
            ValueError,
            OSError,
            RuntimeError,
            TimeoutError,
            EOFError,
        ) as exc:
            body.clear()
            maps.clear()
            play = None
            status.set_text(f"비교할 수 없습니다. {exc}")
        finally:
            busy = False
            for c in (left, right, load, refresh_button):
                c.enable()

    def enter():
        pause()
        if mode.value == "비교·판정":
            refresh()
            for m in maps:
                m.run_map_method("invalidateSize")

    def selection_changed():
        nonlocal play
        if maps and not busy:
            pause()
            play = None
            body.clear()
            maps.clear()
            status.set_text("선택한 두 기록을 불러오세요.")

    with ui.column().classes("dashboard-card w-full"):
        with ui.row().classes("items-center w-full"):
            left = ui.select({}, label="기준 실행").classes("flex-1 min-w-56")
            right = ui.select({}, label="비교 실행").classes("flex-1 min-w-56")
            left.on_value_change(selection_changed)
            right.on_value_change(selection_changed)
            load = ui.button("두 지도 비교", icon="compare", on_click=load_pair)
            refresh_button = ui.button("새로고침", on_click=refresh).props("outline")
        status = ui.label().classes("subtle").props('role="status"')
        body = ui.column().classes("w-full gap-3")
    if mileage_only:
        ui.label(
            "같은 날짜의 타슈 모의 실험을 비교합니다. 대전 실측 재고와 정책 효과는 확인되지 않았습니다."
        ).classes("subtle")
    else:
        with ui.column().classes("dashboard-card w-full"):
            ui.label("시연 판정 · A~G 일괄 결과").classes("text-lg font-bold")
            ui.label(
                "하루 지도 비교는 참고용입니다. 검증 후보는 동일 조건의 일괄 실험에서 E 대비 F로 판정합니다."
            ).classes("subtle")
            batch = ui.select(
                {}, label="일괄 검증 또는 최종 시험", on_change=show_decision
            ).classes("w-full")
            verdict = ui.column().classes("w-full gap-2")
    refresh_conditions, clear_conditions = condition_workspace(city.region, get_drive)
    mode.on_value_change(enter)
    ui.timer(REPLAY_TICK_SECONDS, tick)
    return pause, clear_conditions
