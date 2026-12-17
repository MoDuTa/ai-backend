from nicegui import ui

from ai_backend.drive.auth import DriveError
from ai_backend.drive.job_schema import Pipeline, Resume
from ai_backend.drive.platform_catalog import sources
from ai_backend.ui.remote_data import months_field
from ai_backend.ui.training_settings_form import training_settings_form
from ai_backend.ui.training_settings_state import TrainingSettingsState


def workflow_panel(actions):
    async def load():
        try:
            _, labels = await actions.io(sources, "seoul")
            groups.set_options(
                labels, value=[x for x in groups.value or [] if x in labels]
            )
            message.set_text(f"서울 피처 {len(labels)}개")
        except (ValueError, DriveError) as exc:
            message.set_text(str(exc))

    def make():
        tune = state.mode == "optuna"
        return Pipeline(
            training_months=tuple(sorted(train.value or [])),
            validation_months=tuple(sorted(valid.value or [])),
            features=tuple(groups.value or ()),
            prepare_missing=prepare.value,
            algorithm=state.algorithm,
            metric=metric.value,
            trials=state.trial_count if tune else None,
            space=state.tuning_space().to_dict() if tune else None,
            settings=state.resolved() if state.mode == "custom" else None,
        )

    with ui.element("div").classes("remote-grid"):
        with ui.element("section").classes("remote-card"):
            ui.label("서울 · Prefect 통합 실행").classes("text-lg font-bold")
            ui.label("정제 → 월별 생성 → 품질 검사 → 공유 → 학습 → 검증 및 모델 게시")
            train = months_field("학습할 월")
            valid = months_field("검증할 월 · 연속 선택")
            prepare = ui.checkbox("누락된 정제 자료 준비", value=False)
            ui.button("피처 목록 불러오기", icon="refresh", on_click=load).props(
                "outline"
            )
            message = ui.label("선택하지 않으면 기본 피처만 사용합니다.").classes(
                "remote-small"
            )
            groups = ui.select(
                {}, label="선택 피처", multiple=True, with_input=True
            ).props("outlined use-chips clearable")
            metric = ui.select(
                ["mae", "mse", "rmse"], value="mae", label="평가 지표"
            ).props("outlined")
            actions.button("워크플로우 실행", make)
            ui.separator()
            ui.label(
                "본인이 요청한 첫 실행의 작업 ID를 입력하세요. 같은 PC에서 재개합니다. 계산이 끝났다면 게시본을 확인하고 누락 파일만 복구합니다."
            )
            job = ui.input("실패한 원본 작업 ID", placeholder="job-…")
            actions.button(
                "실패 단계부터 재개", lambda: Resume(job_id=job.value.strip())
            )
        with ui.element("section").classes("remote-card"):
            state = TrainingSettingsState()
            training_settings_form(state, lambda: None)
