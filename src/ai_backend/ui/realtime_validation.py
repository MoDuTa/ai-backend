"""Saved-model validation using the team's published live inventory observations."""

import os
from asyncio import shield
from datetime import date, datetime, timedelta
from functools import partial
from pathlib import Path

import duckdb
from lightgbm.basic import LightGBMError
from nicegui import run, ui

from ai_backend.collection.sources import KST
from ai_backend.features.realtime_holdout import limited_choices, shared_score
from ai_backend.training.realtime_inventory import (
    evaluate_realtime,
    evaluation_month,
    list_sets,
    prepare_realtime,
)


def realtime_validation_panel(
    model, get_drive, feature_locations, evaluation, can_start
):
    """Keep realtime score selection separate from ordinary month/target evaluation."""
    with ui.expansion("실시간 실측 재고 · 독립 검증", icon="inventory_2").classes(
        "w-full"
    ) as panel:
        ui.label(
            "공유 Drive의 실측 재고와 같은 월·같은 조합의 모델 피처를 사용합니다. "
            "대여·반납 건수 대신 재고 MAE와 동일 표본의 재고 유지 기준선을 비교합니다."
        ).classes("subtle")
        refresh = ui.button("공유 평가셋 새로고침", icon="refresh").props(
            "flat no-caps"
        )
        status = (
            ui.label().props('role="status" aria-live="polite"').classes("break-all")
        )
        body = ui.column().classes("w-full")
        with ui.expansion("자동 수집 원본에서 평가셋 만들어 공유", icon="cloud_upload"):
            yesterday = datetime.now(KST).date() - timedelta(days=1)
            with ui.row():
                start = ui.input("시작일(KST)", value=yesterday.isoformat()).props(
                    "type=date"
                )
                end = ui.input("종료일(KST)", value=yesterday.isoformat()).props(
                    "type=date"
                )
            ui.label(
                "같은 달의 완료된 날짜를 선택하세요. MODUTA_REALTIME_ROOT의 지역별 재고 원본을 읽습니다."
            ).classes("subtle")
            publish = ui.button("실측 평가셋 Drive 공유").props("outline no-caps")

    active = False

    async def reload():
        if panel.is_deleted or active:
            return
        body.clear()
        drive = get_drive()
        if drive is None:
            status.set_text("공유 Drive를 먼저 연결하세요.")
            return
        refresh.disable()
        try:
            sets = await run.io_bound(list_sets, drive, model.region)
        except (ValueError, OSError) as exc:
            if not panel.is_deleted:
                status.set_text(f"평가셋 목록 확인 실패 · {exc}")
            return
        finally:
            if not panel.is_deleted:
                refresh.enable()
        if panel.is_deleted or not panel.value or drive != get_drive():
            return
        if not sets:
            status.set_text("이 지역의 공유 실측 평가셋이 없습니다.")
            return
        status.set_text("")
        with body:
            options = {}
            for identifier, meta in sets.items():
                try:
                    evaluation_month(model, meta)
                except ValueError:
                    continue
                options[identifier] = (
                    f"{meta['start']} ~ {meta['end']} · {meta['slots']:,}회차 · {identifier}"
                )
            if not options:
                ui.label("모델 학습·검증·튜닝 종료 월 이후의 실측 평가셋이 필요합니다.")
                return
            pick = ui.select(
                options, value=next(iter(options)), label="공유 Drive 실측 평가셋"
            ).classes("w-full")
            features = ui.select({}, label="같은 조합의 월별 모델 피처").classes(
                "w-full"
            )
            button = ui.button("실측 재고 검증 실행", icon="play_arrow").props(
                "unelevated no-caps"
            )
            saved_button = ui.button("공유 결과 보기", icon="assessment").props(
                "outline no-caps"
            )
            saved_button.set_visibility(False)
            result = ui.column().classes("w-full")

        def show_scope():
            saved_button.set_visibility(False)
            if features.value in features.options:
                limited = features.options[features.value].startswith("제한 평가")
                saved_button.set_visibility(limited)
                status.set_text(
                    "제한 평가 · 미확보 이용량은 결측으로 유지합니다. 기상·기압은 확보된 시간만 사용합니다. "
                    "실시간 재고를 이용한 과거 재현 결과입니다."
                    if limited
                    else ""
                )
            result.clear()

        def select_features():
            month = sets[pick.value]["start"][:7]
            matches = feature_locations(month)
            matches.update(limited_choices(drive, model, sets[pick.value]))
            features.set_options(matches, value=next(iter(matches), None))
            button.set_enabled(bool(matches))
            if not matches:
                saved_button.set_visibility(False)
                status.set_text(
                    f"{month}의 해당 모델 피처가 필요합니다. 평가셋은 실측 정답을 제공합니다."
                )
            else:
                show_scope()
            result.clear()

        def display_report(report):
            label = (
                "제한 평가"
                if report.get("evaluation_kind") == "limited_retrospective"
                else "검증"
            )
            message = f"{label} 완료 · {report['evaluation_id']}"
            if "sharing_error" in report:
                message += f" · Drive 공유 실패 · {report['sharing_error']}"
            elif "previous_shared_id" in report:
                message += f" · 기존 공유 기록 유지 · {report['previous_shared_id']}"
            elif label == "제한 평가":
                message += " · Drive 저장 완료"
            status.set_text(message)
            columns = [
                {"name": key, "label": label, "field": key}
                for key, label in (
                    ("minutes", "예측 분"),
                    ("observed_pairs", "실측 쌍"),
                    ("scored", "채점 표본"),
                    ("coverage", "실측 쌍 채점률"),
                    ("mae", "재고 MAE(대)"),
                    ("unchanged_inventory_mae", "재고 유지 MAE(대)"),
                )
            ]
            rows = [row.copy() for row in report["metrics"]]
            for row in rows:
                for key in ("coverage", "mae", "unchanged_inventory_mae"):
                    value = row[key]
                    row[key] = (
                        "—"
                        if value is None
                        else format(value, ".2%" if key == "coverage" else ".3f")
                    )
            with result:
                if label == "제한 평가":
                    ui.label(
                        f"제한 평가 · 기준판 {report['station_snapshot']} · "
                        f"미확보 {len(report['unavailable_columns'])}개 열을 결측으로 처리했습니다."
                    )
                    with ui.expansion("피처별 결측 행 수와 비율"):
                        total = report["feature_rows"]
                        ui.label(
                            f"전체 피처 {total:,}행 기준 · 평일 등 공휴일이 아닌 날에는 공휴일명이 비어 있습니다."
                        )
                        for name, count in report["null_counts"].items():
                            ui.label(f"{name} · {count:,}행 ({count / total:.1%})")
                ui.table(columns=columns, rows=rows, row_key="minutes").classes(
                    "w-full"
                )

        async def load_score():
            if active or drive != get_drive() or not features.value:
                return
            key, selected = pick.value, features.value
            saved_button.disable()
            result.clear()
            try:
                report = await run.io_bound(
                    shared_score, drive, model, sets[key], Path(selected)
                )
                if (
                    not body.is_deleted
                    and not result.is_deleted
                    and not active
                    and drive == get_drive()
                    and (key, selected) == (pick.value, features.value)
                ):
                    display_report(report)
                    status.set_text(
                        f"공유 제한 평가 · {report['prediction_created_at']} · {report['evaluation_id']}"
                    )
            except (ValueError, OSError, TypeError, KeyError, AttributeError) as exc:
                if (
                    not result.is_deleted
                    and not active
                    and (key, selected) == (pick.value, features.value)
                ):
                    result.clear()
                    status.set_text(
                        f"공유 결과 확인 실패 · {exc}"
                        if isinstance(exc, ValueError)
                        else "공유 결과를 찾거나 읽을 수 없습니다. Drive 동기화 상태를 확인하세요."
                    )
            finally:
                if not saved_button.is_deleted and not active:
                    saved_button.enable()

        saved_button.on_click(load_score)

        async def score():
            nonlocal active
            if active or not can_start() or drive != get_drive() or not features.value:
                return
            month = sets[pick.value]["start"][:7]
            if features.value not in feature_locations(
                month
            ) and features.value not in limited_choices(drive, model, sets[pick.value]):
                return
            task = evaluation.start(
                model.label,
                partial(
                    evaluate_realtime, model, drive, pick.value, Path(features.value)
                ),
            )
            if task is None:
                return
            active = True
            for control in (refresh, publish, button, pick, features, saved_button):
                control.disable()
            result.clear()
            status.set_text("실측 재고 검증 중…")
            try:
                report = await shield(task)
                if panel.is_deleted:
                    return
                display_report(report)
            except (
                ValueError,
                OSError,
                RuntimeError,
                TypeError,
                ImportError,
                MemoryError,
                duckdb.Error,
                LightGBMError,
            ) as exc:
                if not panel.is_deleted:
                    status.set_text(f"실측 검증 실패 · {exc}")
            finally:
                active = False
                if not panel.is_deleted:
                    for control in (
                        refresh,
                        publish,
                        button,
                        pick,
                        features,
                        saved_button,
                    ):
                        control.enable()

        button.on_click(score)
        pick.on_value_change(select_features)
        features.on_value_change(show_scope)
        select_features()

    async def prepare():
        nonlocal active
        if active or not can_start():
            return
        drive = get_drive()
        raw = os.environ.get("MODUTA_REALTIME_ROOT", "").strip()
        if drive is None or not raw or not Path(raw).is_dir():
            status.set_text(
                "공유 Drive와 실시간 원본 동기화 폴더(MODUTA_REALTIME_ROOT)를 연결하세요."
            )
            return
        try:
            first, last = date.fromisoformat(start.value), date.fromisoformat(end.value)
        except (TypeError, ValueError):
            status.set_text("시작일과 종료일을 선택하세요.")
            return
        task = evaluation.start(
            f"{model.region} 실측 평가셋",
            partial(prepare_realtime, Path(raw), drive, model.region, first, last),
        )
        if task is None:
            return
        active = True
        for control in (refresh, publish, start, end):
            control.disable()
        status.set_text("실측 재고 정제 및 Drive 공유 중…")
        try:
            report = await shield(task)
            if not panel.is_deleted:
                await finish_publishing(report)
        except (ValueError, OSError, KeyError, TypeError, duckdb.Error) as exc:
            if not panel.is_deleted:
                status.set_text(f"실측 평가셋 생성 실패 · {exc}")
        finally:
            active = False
            if not panel.is_deleted:
                for control in (refresh, publish, start, end):
                    control.enable()

    async def finish_publishing(report):
        nonlocal active
        active = False
        await reload()
        if not panel.is_deleted:
            status.set_text(f"Drive 게시 완료 · {report['id']} · {report['rows']:,}행")

    panel.on_value_change(reload)
    refresh.on_click(reload)
    publish.on_click(prepare)
