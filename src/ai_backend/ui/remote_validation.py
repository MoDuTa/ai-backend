"""공유 모델의 지표 조회와 별도 검증 요청."""

import json

from nicegui import ui

from ai_backend.drive.auth import DriveError
from ai_backend.drive.job_schema import Evaluate
from ai_backend.drive.platform_catalog import model_list, model_report
from ai_backend.ui.remote_data import months_field


def compare(reports):
    rows = []
    contexts = []
    for info, scores in reports:
        key = info["run_id"]
        label = info.get("run_title") or key
        averages = scores.get("target_averages", {}).get("overall", {})
        periods = info.get("validation_months", [])
        rows.append(
            {
                "실행": label,
                "버전": key,
                "알고리즘": info["algorithm"],
                "실행자": info.get("operator_id") or "미등록",
                "검증 월": ", ".join(periods),
                **{m.upper(): averages.get(m) for m in ("mae", "mse", "rmse")},
            }
        )
        contexts.append(scores.get("comparison_context"))
    if len(rows) > 1 and (not contexts[0] or any(x != contexts[0] for x in contexts)):
        ui.label(
            "검증 데이터 또는 기준이 다르거나 확인되지 않아 순위를 매기지 않습니다."
        ).classes("text-warning")
    ui.label("네 타깃의 평균 오차 · 낮을수록 좋음").classes("font-bold")
    ui.table(rows=rows, row_key="버전").classes("w-full")
    if len(rows) > 1 and all(x and x == contexts[0] for x in contexts):
        ui.echart(
            {
                "tooltip": {},
                "xAxis": {"type": "category", "data": [r["실행"] for r in rows]},
                "yAxis": {"type": "value", "name": "MAE"},
                "series": [
                    {
                        "type": "bar",
                        "data": [r["MAE"] for r in rows],
                        "color": "#087765",
                    }
                ],
            }
        ).classes("w-full h-64")
    for info, scores in reports:
        with ui.expansion(info["run_id"] + " · 모델 상세").classes("w-full"):
            ui.label(info.get("run_description") or "설명 없음")
            ui.label("학습 월 · " + ", ".join(info.get("training_months", [])))
            ui.label("피처 · " + ", ".join(info.get("feature_columns", [])))
            for key in [
                "training_settings",
                "overall",
                "monthly",
                "inventory_comparison",
            ]:
                value = info.get(key) if key == "training_settings" else scores.get(key)
                if value:
                    with ui.expansion(
                        {
                            "training_settings": "설정",
                            "overall": "타깃별 오차",
                            "monthly": "월별 성능",
                            "inventory_comparison": "재고 기준 모델 비교",
                        }[key]
                    ).classes("w-full"):
                        ui.code(
                            json.dumps(value, ensure_ascii=False, indent=2),
                            language="json",
                        )


def validation_panel(actions):
    async def load():
        if not refresh.enabled:
            return
        refresh.disable()
        options.set_options({}, value=[])
        detail.clear()
        try:
            items = await actions.io(model_list)
            options.set_options(items, value=[])
            status.set_text(f"공유 모델 {len(items)}개 · 최대 5개까지 선택")
        except (ValueError, DriveError) as exc:
            status.set_text(str(exc))
        finally:
            refresh.enable()

    async def show():
        keys = list(options.value or [])
        if not 1 <= len(keys) <= 5:
            status.set_text("모델을 1~5개 선택하세요.")
            return
        view.disable()
        detail.clear()
        try:
            reports = await actions.io(model_report, keys)
            if keys == options.value:
                with detail:
                    compare(reports)
                status.set_text("조회 완료")
        except (KeyError, TypeError, AttributeError, ValueError, DriveError):
            status.set_text("모델 버전 및 공유 결과 파일을 확인하세요.")
        finally:
            view.enable()

    def make():
        if not refresh.enabled or len(options.value or []) != 1:
            raise ValueError("검증할 모델 한 개를 선택하세요.")
        algorithm, run_id = options.value[0].split("/")
        return Evaluate(
            algorithm=algorithm,
            run_id=run_id,
            months=tuple(sorted(months.value or [])),
            kind=kind.value,
        )

    with ui.element("section").classes("remote-card w-full"):
        ui.label("공유 모델 비교").classes("font-bold text-lg")
        refresh = ui.button("모델 목록 새로고침", icon="refresh", on_click=load).props(
            "outline"
        )
        status = ui.label("Drive의 모델을 조회하세요.")
        options = ui.select(
            {},
            label="알고리즘 · 모델 버전",
            multiple=True,
            with_input=True,
            on_change=lambda: detail.clear(),
        ).props("outlined use-chips clearable")
        view = ui.button("상세 및 성능 비교", icon="analytics", on_click=show)
        detail = ui.column().classes("w-full")
        ui.separator()
        kind = ui.radio(
            {"revalidation": "재검증", "independent_test": "독립 테스트"},
            value="revalidation",
        ).props("inline")
        months = months_field("평가 월 · 연속 선택")
        ui.label(
            "독립 테스트는 학습·검증·튜닝에 사용한 모든 월 이후만 가능합니다."
        ).classes("remote-small")
        actions.button("선택 모델 평가 요청", make)
