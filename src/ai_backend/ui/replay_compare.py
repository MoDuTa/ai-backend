"""두 지도는 같은 하루를 보여준다. 채택 판정에는 별도의 일괄 검증만 사용한다."""

import json

from nicegui import run, ui

from ai_backend.rebalancing.evaluation.holdout import blockers, history
from ai_backend.rebalancing.evaluation.recording import saved_options
from ai_backend.rebalancing.evaluation.replay_comparison import (
    compare_replays,
    improvement,
)
from ai_backend.rebalancing.regions import get_region

from .policy_condition_results import condition_workspace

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


def comparison_workspace(mode, city, renderer, colors, get_drive=lambda: None):
    mileage_only = get_region(city.region).mileage_only
    playing = busy = False
    maps = []
    records = {}
    slider = clock = play = None

    def pause():
        nonlocal playing
        playing = False
        if play is not None:
            play.set_text("재생")

    def tick():
        if playing and mode.value == "비교·판정":
            slider.set_value(min(1440, slider.value + 5))
            if slider.value >= 1440:
                pause()

    def frame():
        minute = int(slider.value)
        clock.set_text(f"{minute // 60:02d}:{minute % 60:02d}")
        ui.run_javascript(
            ";".join(
                f"getElement({m.id})?.map?.modutaReplay?.frame({minute})" for m in maps
            )
        )

    def toggle():
        nonlocal playing
        if playing:
            pause()
        else:
            if slider.value >= 1440:
                slider.set_value(0)
            playing = True
            play.set_text("일시정지")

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
            baseline, candidate = ("C", "E") if mileage_only else ("E", "F")
            first = next(
                (k for k in keys if f" · {baseline} · " in options[k]),
                next(iter(keys), None),
            )
            second = next(
                (k for k in keys if k != first and f" · {candidate} · " in options[k]),
                next((k for k in keys if k != first), None),
            )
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
        for m in maps:
            city.fit(m)

    async def render(result):
        nonlocal slider, clock, play
        payloads = result.pop("maps")
        with body:
            if result["warnings"]:
                ui.label("참고 비교 · " + " / ".join(result["warnings"])).classes(
                    "text-amber-900 font-semibold"
                )
            ui.label(f"{city.label} 전체 · 하루 합계 (기준 → 비교)").classes(
                "font-bold"
            )
            _totals(result["groups"], result["costs"], city.label)
            with ui.row().classes("w-full items-center"):
                play = ui.button("재생", on_click=toggle).props("outline").disable()
                clock = ui.label("00:00").classes("font-mono")
                slider = (
                    ui.slider(min=0, max=1440, value=0, step=1, on_change=frame)
                    .classes("flex-1 min-w-40")
                    .disable()
                )
                ui.button(f"{city.label} 전체", on_click=reset_view).props("flat")
            with ui.element("div").classes(
                "w-full grid grid-cols-1 lg:grid-cols-2 gap-3"
            ):
                for side, meta in zip(("기준", "비교"), result["meta"], strict=True):
                    with ui.column().classes("w-full min-w-0 gap-1"):
                        ui.label(
                            f"{side} · {meta['scenario']} · {meta['day']} · 시드 {meta['seed']}"
                        ).classes("font-bold")
                        with (
                            ui.column()
                            .classes("replay-map-box w-full")
                            .style("height:46vh")
                        ):
                            maps.append(city.create())

            def layers():
                args = json.dumps([bikes.value, routes.value, trucks.value])
                ui.run_javascript(
                    ";".join(
                        f"getElement({m.id})?.map?.modutaReplay?.setTravelLayers(...{args})"
                        for m in maps
                    )
                )

            with ui.row().classes("items-center"):
                bikes = ui.switch("파랑 · 자전거", value=True, on_change=layers)
                routes = ui.switch(
                    "이동 경로 / 자주색 우회", value=True, on_change=layers
                )
                trucks = ui.switch("주황 · 트럭 동선", value=True, on_change=layers)
                ui.label("실제 경로가 아닌 좌표 간 추정 위치").classes("subtle")
            with ui.expansion("실행 조건과 적용 범위").classes("w-full"):
                for name, payload in zip(("기준", "비교"), payloads, strict=True):
                    ui.label(f"{name} · {payload['caption']}")
            _breakdown(result["groups"], maps)
        for view, payload in zip(maps, payloads, strict=True):
            await view.initialized()
            data = json.dumps(
                payload, ensure_ascii=True, separators=(",", ":"), allow_nan=False
            )
            if not await ui.run_javascript(
                f"({renderer})(getElement({view.id})?.map,{data},{json.dumps(colors)},1)",
                timeout=90,
            ):
                raise RuntimeError("비교 지도 초기화에 실패했습니다.")
        # 같은 대여소를 살펴볼 때 두 지도의 중심과 확대 수준도 함께 옮긴다.
        await ui.run_javascript(
            f"""(() => {{
            const pair = [getElement({maps[0].id}).map, getElement({maps[1].id}).map];
            let moving = false;
            pair.forEach((m, i) => m.on('moveend', () => {{
                if (moving) return;
                moving = true;
                try {{ pair[1-i].setView(m.getCenter(), m.getZoom(), {{animate:false}}); }}
                finally {{ moving = false; }}
            }}));
            return true;
        }})()""",
            timeout=30,
        )
        layers()
        slider.enable()
        play.enable()

    async def load_pair():
        nonlocal busy, play
        if busy:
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
                compare_replays, left.value, right.value, city.region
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
    ui.timer(0.6, tick)
    return pause, clear_conditions
