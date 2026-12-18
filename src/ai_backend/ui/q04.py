"""성능 검증 탭의 서울 Q04 고정 표본 생성·재채점·결과 조회."""

import json
from asyncio import shield
from functools import partial
from pathlib import Path

import duckdb
from lightgbm.basic import LightGBMError
from nicegui import ui

from ai_backend.training.model_catalog import model_labels
from ai_backend.training.q04 import HORIZON, ROOT, build_q04
from ai_backend.training.q04_scoring import evaluate_q04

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


def generate(drive, progress):
    result = build_q04(drive, progress=progress)
    return {"evaluation_id": result.name}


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
            rows = [
                {
                    "model": key,
                    **{
                        k: round(v, 3) if v is not None else "—"
                        for k, v in values.items()
                        if k in columns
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


def q04_panel(models, roots, get_drive, evaluation):
    with ui.expansion("서울 Q04 · 공통 평가", icon="fact_check").classes(
        "w-full dashboard-card"
    ) as panel:
        ui.label(
            "2025년 7~12월 검증용 · 서울 120분 모델 전용 · 이 PC에만 저장"
        ).classes("subtle")
        ui.label(
            "모델별 학습 정답과 무관하게 거래 실측과 정각 재고로 다시 채점합니다. 독립 테스트와 구분됩니다."
        ).classes("text-sm")
        create = (
            ui.button("Q04 평가셋 생성", icon="build")
            .props("outline no-caps")
            .mark("q04-create")
        )
        message = ui.label().classes("text-sm break-all")
        body = ui.column().classes("w-full")

    def draw(preferred=None):
        body.clear()
        folders = {
            p.name: p
            for p in sorted(ROOT.glob("seoul-q04-*"))
            if (p / "manifest.json").is_file()
        }
        with body:
            if not folders:
                ui.label(
                    "대여소 기준판과 2025년 10분 실적, 7~12월 정각 재고가 필요합니다."
                )
                return
            picker = ui.select(
                list(folders),
                value=preferred if preferred in folders else next(iter(folders)),
                label="로컬 공통 평가셋",
            ).classes("w-full")
            details = ui.column().classes("w-full")

        def show(last=None):
            details.clear()
            folder = folders[picker.value]
            with details:
                try:
                    meta = json.loads(
                        (folder / "manifest.json").read_text(encoding="utf8")
                    )
                    months = meta["months"]
                    stats = meta["files"]
                    counts = [stats[m]["counts"] for m in months]
                    ui.label(
                        f"{months[0]} ~ {months[-1]} · 60분 재고 {sum(c['inventory_60'] for c in counts):,}건 · 120분 재고 {sum(c['inventory_120'] for c in counts):,}건"
                    )
                except (ValueError, KeyError, OSError, TypeError, IndexError):
                    ui.label("평가셋 명세를 읽지 못했습니다.")
                    return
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
                            if m.horizon == HORIZON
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
                                evaluate_q04, folder, selected, Path(location.value)
                            ),
                            folder.name,
                        )

                    score.on_click(run_score)
                ui.label(
                    "평가 시작 월 전에 학습을 끝냈고 선택한 위치에 같은 조합의 평가 월 피처가 모두 있는 모델만 표시됩니다."
                ).classes("subtle")
                history = {
                    p.stem: p
                    for p in sorted(
                        (folder / "scores").glob("q04-*.json"),
                        key=lambda p: p.stat().st_mtime,
                        reverse=True,
                    )
                }
                if not history:
                    return
                logs = ui.select(
                    list(history),
                    value=last if last in history else next(iter(history)),
                    label="Q04 재채점 기록",
                ).classes("w-full")
                table = ui.column().classes("w-full")

                def open_report():
                    table.clear()
                    with table:
                        try:
                            report = json.loads(
                                history[logs.value].read_text(encoding="utf8")
                            )
                            if report["set_id"] != folder.name:
                                raise ValueError
                            result_table(report)
                        except (ValueError, TypeError, KeyError, OSError):
                            ui.label("평가셋과 기록을 확인하세요.")

                logs.on_value_change(open_report)
                open_report()

        picker.on_value_change(lambda: show())
        show(preferred_run[0])

    preferred_run = [None]

    async def execute(job, folder=None):
        task = evaluation.start("서울 Q04", job)
        if task is None:
            ui.notify("기존 검증이 끝난 뒤 다시 시도하세요.", type="warning")
            return
        create.disable()
        message.set_text("진행 상황은 모델 목록에서 확인하세요.")
        try:
            result = await shield(task)
            value = result["evaluation_id"]
            message.set_text(f"완료 · {value}")
            preferred_run[0] = value if folder else None
            draw(folder or value)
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
            message.set_text(f"Q04 실패 · {exc}")
        finally:
            create.enable()

    async def generate_set():
        drive = get_drive()
        if not drive:
            ui.notify("Drive 경로를 먼저 연결하세요.", type="warning")
            return
        await execute(partial(generate, drive))

    create.on_click(generate_set)
    panel.on_value_change(lambda e: draw() if e.value else body.clear())
