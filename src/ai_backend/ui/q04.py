"""성능 검증 탭의 서울 Q04 고정 표본 생성·재채점·결과 조회."""

from asyncio import shield
from functools import partial
from pathlib import Path

import duckdb
from lightgbm.basic import LightGBMError
from nicegui import run, ui

from ai_backend.training.model_catalog import model_labels
from ai_backend.training.q04 import HORIZON, ROOT, build_q04, check_period
from ai_backend.training.q04_scoring import eligible_model, evaluate_q04
from ai_backend.training.q04_sharing import (
    cache_set,
    catalog,
    publish_score,
    publish_set,
)
from ai_backend.training.run_history import Operator

LABELS = {
    "inventory_60": "60분 재고",
    "inventory_120": "120분 재고",
    "inventory_common_60": "60분 재고 · B02 포함",
    "inventory_common_120": "120분 재고 · B02 포함",
    **HORIZON.model_labels,
    **{
        f"{key}_0_{m}": f"{m}분 누적 {label}"
        for m in (60, 120)
        for key, label in (("rental", "대여"), ("return", "반납"))
    },
    **{
        f"inventory_{m}_{key}": f"{m}분 재고 · {label}"
        for m in (60, 120)
        for key, label in (
            ("morning", "출근"),
            ("evening", "퇴근"),
            ("overnight", "심야"),
            ("low", "저이용"),
            ("normal", "일반"),
            ("high", "고이용"),
            ("unknown", "이력 없음"),
        )
    },
}


def share(folder, drive, score_id=None, *, progress):
    if score_id:
        publish_score(folder, score_id, drive, progress=progress)
    else:
        publish_set(folder, drive, progress=progress)
    return {"evaluation_id": score_id or folder.name}


def auto_share(folder, drive, progress, report=None):
    result = report or {"evaluation_id": folder.name}
    if report and report["local_only"]:
        result["record_warning"] = (
            "공유 제한 또는 출처 미확인으로 로컬에만 저장했습니다."
        )
    elif drive:
        try:
            share(folder, drive, report and report["evaluation_id"], progress=progress)
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            IndexError,
        ) as exc:
            result["record_warning"] = f"Drive 공유 실패 · {exc}"
    return result


def generate(drive, progress, **period):
    folder = build_q04(drive, output=ROOT, progress=progress, **period)
    return auto_share(folder, drive, progress)


def rescore(set_id, drive, selected, location, operator, *, progress):
    folder = cache_set(ROOT, set_id, drive, progress=progress)
    report = evaluate_q04(
        folder, selected, location, operator=operator, progress=progress
    )
    return auto_share(folder, drive, progress, report)


def result_table(report):
    ui.label(
        "B01 현재 재고 유지 · B02 과거 56일 순유입 평균 · 오차는 모두 예측한 공통 행 기준"
    ).classes("subtle")
    for name, m in report["models"].items():
        ui.label(
            f"{name} · {m['label']} · {m['run']} · {m['target_basis'] or '정답 기준 미기록'}"
        ).classes("text-sm break-all")
    periods = {"전체": report["overall"], **report["monthly"]}
    with ui.row().classes("w-full gap-2"):
        period = ui.select(list(periods), value="전체", label="채점 기간").classes(
            "w-32"
        )
        item = ui.select(LABELS, value="inventory_60", label="평가 항목").classes(
            "w-60"
        )
    body = ui.column().classes("w-full")

    def refresh():
        body.clear()
        row = periods[period.value][item.value]
        unit = "대" if item.value.startswith("inventory") else "건"
        with body:
            ui.label(f"평가 대상 {row['eligible']:,}건 · 오차 단위 {unit}")
            if not row["eligible"]:
                ui.label("실측 표본이 없습니다.")
                return
            if any(r["missing"] for r in row["methods"].values()):
                ui.label(
                    "일부 예측이 없습니다. 피처 키 누락과 예측값을 확인하세요. 다른 실행의 점수와 직접 비교하지 마세요."
                ).classes("text-amber-800")
            columns = {
                "model": "방법",
                "predicted": "예측 수",
                "missing": "누락",
                "coverage_pct": "예측률(%)",
                "samples": "공통 N",
                "mae": "MAE",
                "rmse": "RMSE",
                "bias": "편향",
            }
            if item.value.startswith("inventory"):
                columns.update(within_1_pct="±1대 이내(%)", within_2_pct="±2대 이내(%)")
            rows = [
                {
                    "model": key,
                    **{
                        k: round(values[k], 3) if values.get(k) is not None else "—"
                        for k in columns
                        if k != "model"
                    },
                }
                for key, values in row["methods"].items()
            ]
            ui.table(
                columns=[
                    {"name": k, "label": v, "field": k} for k, v in columns.items()
                ],
                rows=rows,
                row_key="model",
            ).props("dense flat bordered").classes("w-full")

    period.on_value_change(refresh)
    item.on_value_change(refresh)
    refresh()


def q04_panel(
    models,
    roots,
    get_drive,
    evaluation,
    operator=None,
    *,
    can_start=None,
    on_busy_change=None,
):
    with ui.expansion("서울 Q04 · 공통 평가", icon="fact_check").classes(
        "w-full dashboard-card"
    ) as panel:
        ui.label(
            "서울 120분 모델 전용 · 공유 Drive의 평가셋을 선택하면 첫 채점 때 이 PC에 저장합니다."
        ).classes("subtle")
        ui.label(
            "모델별 학습 정답과 무관하게 거래 실측과 정각 재고로 다시 채점합니다. 독립 테스트와 구분됩니다."
        ).classes("text-sm")
        with ui.row().classes("w-full gap-3"):
            fields = {
                key: ui.input(label, value=value).props('type=month outlined dense')
                .classes("grow").mark(f"q04-{key}")
                for key, label, value in (
                    ("train_start", "이용량 집계 시작 월", "2025-01"),
                    ("start", "평가 시작 월", "2025-07"),
                    ("end", "평가 종료 월", "2025-12"),
                )
            }
        ui.label("이용량 그룹은 평가 직전 월까지 집계합니다. 평가 종료 월도 포함합니다.").classes("subtle")
        create = (
            ui.button("Q04 평가셋 생성", icon="build")
            .props("outline no-caps")
            .mark("q04-create")
        )
        refresh = ui.button("평가셋·기록 새로고침", icon="refresh").props(
            "flat no-caps"
        )
        message = ui.label().classes("text-sm break-all")
        body = ui.column().classes("w-full")

    revision = 0

    async def reload(preferred=None):
        if body.is_deleted:
            return
        nonlocal revision
        revision += 1
        current = revision
        drive = get_drive()
        body.clear()
        with body:
            ui.label("평가셋과 재채점 기록을 확인하고 있습니다.")
        data = await run.io_bound(catalog, ROOT, drive)
        if current != revision or body.is_deleted or not panel.value or data is None:
            return
        entries, warnings = data
        body.clear()
        with body:
            for warning in warnings:
                ui.label(warning).classes("text-amber-800 break-all")
            folders = {
                key: f"{key} · {' + '.join(sorted(entry.locations))}"
                for key, entry in entries.items()
            }
            if not folders:
                ui.label(
                    "평가셋이 없습니다. 대여소 기준판, 과거·평가 기간 10분 실적과 평가 기간 정각 재고를 확인하세요."
                )
                return
            picker = ui.select(
                folders,
                value=preferred if preferred in folders else next(iter(folders)),
                label="Q04 공통 평가셋",
            ).classes("w-full")
            details = ui.column().classes("w-full")

        def show(last=None):
            details.clear()
            entry = entries[picker.value]
            folder = ROOT / picker.value
            with details:
                try:
                    meta = entry.meta
                    months = meta["months"]
                    stats = meta["files"]
                    counts = [stats[m]["counts"] for m in months]
                    if prior := meta.get("usage_months"):
                        ui.label(f"이용량 집계 {prior[0]} ~ {prior[-1]}").classes("subtle")
                    ui.label(
                        f"{months[0]} ~ {months[-1]} · 60분 재고 {sum(c['inventory_60'] for c in counts):,}건 · 120분 재고 {sum(c['inventory_120'] for c in counts):,}건"
                    )
                except (ValueError, KeyError, OSError, TypeError, IndexError):
                    ui.label("평가셋 명세를 읽지 못했습니다.")
                    return
                if drive and "Drive" not in entry.locations:
                    ui.button(
                        "평가셋을 Drive에 공유",
                        on_click=lambda: execute(partial(share, folder, drive)),
                    ).props("outline no-caps")
                places = {
                    k: v[0]
                    for k, v in roots.items()
                    if Path(k).name == HORIZON.dataset_folder
                }
                if places:
                    location = ui.select(
                        places, value=next(iter(places)), label="Q04 피처 위치"
                    ).classes("w-full")
                    candidates = (
                        ui.select({}, multiple=True, label="같이 채점할 모델")
                        .props("use-chips")
                        .classes("w-full")
                    )
                    score = ui.button("Q04 재채점", icon="play_arrow").mark("q04-score")

                    def choices():
                        available = roots[location.value][1]
                        usable = [
                            m
                            for m in models
                            if eligible_model(m)
                            and m.training_months
                            and max(m.training_months) < months[0]
                            and set(months) <= set(available.get(m.profile, {}))
                        ]
                        candidates.set_options(model_labels(usable), value=[])
                        score.set_enabled(bool(usable))

                    choices()
                    location.on_value_change(choices)

                    async def run_score():
                        selected = [m for m in models if m.identity in candidates.value]
                        if not selected:
                            ui.notify("채점할 모델을 선택하세요.", type="warning")
                            return
                        await execute(
                            partial(
                                rescore,
                                folder.name,
                                drive,
                                selected,
                                Path(location.value),
                                operator,
                            ),
                            folder.name,
                        )

                    score.on_click(run_score)
                ui.label(
                    "평가 시작 월 전에 학습을 끝냈고 선택한 위치에 같은 조합의 평가 월 피처가 모두 있는 모델만 표시됩니다."
                ).classes("subtle")
                history = {}
                for key, report in sorted(
                    entry.reports.items(),
                    key=lambda item: str(item[1].get("created_at")),
                    reverse=True,
                ):
                    source = "Drive" if key in entry.published else "로컬"
                    who = Operator.from_manifest(report).label
                    history[key] = (
                        f"{report.get('created_at', '')[:16]} · {who} · {key} · {source}"
                    )
                if not history:
                    return
                logs = ui.select(
                    history,
                    value=last if last in history else next(iter(history)),
                    label="Q04 재채점 기록",
                ).classes("w-full")
                table = ui.column().classes("w-full")

                def open_report():
                    table.clear()
                    key = logs.value
                    report = entry.reports[key]
                    with table:
                        if report.get("local_only") is not False:
                            ui.label("로컬 전용 · 공유 제한 또는 출처 미확인")
                        elif drive and key not in entry.published:
                            ui.button(
                                "결과를 Drive에 공유",
                                on_click=lambda: execute(
                                    partial(share, folder, drive, key), folder.name
                                ),
                            ).props("outline no-caps")
                        try:
                            result_table(report)
                        except (ValueError, TypeError, KeyError, AttributeError):
                            ui.label("평가셋과 기록을 확인하세요.")

                logs.on_value_change(open_report)
                open_report()

        picker.on_value_change(lambda: show())
        show(preferred_run[0])

    preferred_run = [None]

    async def execute(job, folder=None):
        if create.is_deleted or (can_start and not can_start()):
            ui.notify(
                "모델 목록 갱신 또는 검증이 끝난 뒤 다시 시도하세요.", type="warning"
            )
            return
        task = evaluation.start("서울 Q04", job)
        if task is None:
            ui.notify("기존 검증이 끝난 뒤 다시 시도하세요.", type="warning")
            return
        create.disable()
        if on_busy_change:
            on_busy_change(True)
        message.set_text("진행 상황은 모델 목록에서 확인하세요.")
        try:
            result = await shield(task)
            value = result["evaluation_id"]
            if message.is_deleted:
                return
            warning = result.get("record_warning", "")
            message.set_text(f"완료 · {value} · {warning or '저장됨'}")
            preferred_run[0] = value if folder else None
            await reload(folder or value)
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            RuntimeError,
            ImportError,
            duckdb.Error,
            LightGBMError,
        ) as exc:
            if not message.is_deleted:
                message.set_text(f"Q04 실패 · {exc}")
        finally:
            if not create.is_deleted:
                create.enable()
                if on_busy_change:
                    on_busy_change(False)

    async def generate_set():
        drive = get_drive()
        if not drive:
            ui.notify("Drive 경로를 먼저 연결하세요.", type="warning")
            return
        period = {key: field.value for key, field in fields.items()}
        try:
            check_period(**period)
        except ValueError as exc:
            message.set_text(str(exc))
            return
        await execute(partial(generate, drive, **period))

    create.on_click(generate_set)
    refresh.on_click(lambda: reload())
    panel.on_value_change(lambda e: reload() if e.value else body.clear())
