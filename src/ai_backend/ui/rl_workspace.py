"""지역별 정책 학습과 로컬 체크포인트 조회. 지도 재생과 독립적으로 동작한다."""

from datetime import datetime
from functools import partial
from pathlib import Path
from uuid import uuid4

from nicegui import run, ui

from ai_backend.rebalancing.date_split import DateRole
from ai_backend.rebalancing.engine.mileage import DEFAULT_MONTHLY_BUDGET
from ai_backend.rebalancing.experiment_settings import TRUCK_EXPERIMENT, Experiment
from ai_backend.rebalancing.fieldops.routing_settings import DEFAULT_DISPATCH
from ai_backend.rebalancing.regions import SEOUL, get_region, supported
from ai_backend.rebalancing.truck_partner import (
    MileageReference,
    rule_name,
    truck_rules,
)

from .experiment_settings import (
    LABELS,
    PURPOSE_LABELS,
    RESPONSE_INTERCEPT,
    ExperimentPanel,
    describe,
    purpose_field,
    response_field,
)
from .rl_actions import action_panel
from .rl_calendar import LearningCalendar
from .rl_dispatch import DispatchPanel, dispatch_label
from .rl_runs import RunRequest, SavedRun, list_runs, prediction_models
from .rl_training import INSTALL, available
from .rl_trends import learning_dashboard
from .training_job import JOB_BUSY_MESSAGE
from .workspace_elements import workspace_heading

POLICIES = {
    "E0-A": "E0-A · 독립 마일리지",
    "T": "T · 독립 트럭",
    "E": "E · 마일리지",
    "F": "F · 마일리지 + 트럭 개입률",
}
DEVICE_OPTIONS = {"auto": "자동 감지", "cpu": "CPU", "cuda": "GPU (NVIDIA CUDA)"}


def _training_options(request, capacities, roster, conflict, saved=None):
    if request.region != "daejeon" or request.split_version == "v001":
        return {}
    from ai_backend.rebalancing.engine.operating import training_basis
    from ai_backend.rebalancing.regions import parse_tashu_capacities

    if saved is not None:
        roster, conflict, _ = training_basis(saved.spec["inputs"]["days"])
    if roster not in ("TRK-01", "TRK-02") or conflict not in ("I00", "I02"):
        raise ValueError("대전 선정 편성과 재고 충돌 방식을 선택하세요.")
    return {
        "capacities": parse_tashu_capacities(capacities),
        "roster": roster,
        "conflict": conflict,
    }


def _integer(value):
    if value is None or not float(value).is_integer():
        raise ValueError("시드, 목표 단계와 예산은 정수로 입력하세요.")
    return int(value)


def _metric(label, value="—"):
    with ui.column().classes("gap-1"):
        ui.label(label).classes("subtle")
        return ui.label(value).classes("text-lg font-bold text-primary tabular-nums")


def _details(saved: SavedRun):
    spec = saved.spec
    last = saved.updates[-1]
    with ui.element("div").classes("training-target-grid w-full"):
        _metric("대여소 합집합", f"{len(spec['policy']['station_ids']):,}곳")
        _metric("누적 단계", f"{saved.steps:,}")
        _metric("마지막 평균 보상", f"{saved.reward(last):,.2f}")
        _metric("정책 손실", f"{last['policy_loss']:.6f}")
        _metric("가치 손실", f"{last['value_loss']:.4f}")
    if len(saved.updates) > 1 and saved.policy not in ("E0-A", "T"):
        ui.label("갱신별 10분 평균 보상").classes("text-sm font-semibold")
        ui.echart(
            {
                "grid": {"left": 72, "right": 20, "top": 16, "bottom": 30},
                "tooltip": {"trigger": "axis"},
                "xAxis": {
                    "type": "category",
                    "data": [f"{i + 1}회" for i in range(len(saved.updates))],
                },
                "yAxis": {"type": "value", "scale": True},
                "series": [
                    {
                        "type": "line",
                        "data": [round(saved.reward(u), 3) for u in saved.updates],
                        "symbolSize": 8,
                        "color": "#087765",
                        "areaStyle": {"opacity": 0.08},
                    }
                ],
            }
        ).classes("w-full h-40")
    ui.label(
        f"시드 {spec['seed']}  ·  수집 {spec['ppo']['rollout_steps']}단계  ·  "
        f"학습률 {spec['ppo']['learning_rate']}  ·  예측기 {spec['predictor_version']}  ·  센터 {spec['mapping_version']}"
    ).classes("subtle")
    ui.label(f"마지막 학습 장치 · {saved.device_label}").classes("subtle")
    try:
        ui.label(dispatch_label(saved.dispatch)).classes("subtle")
        if spec.get("dispatch"):
            ui.label(f"OR-Tools · {spec['dispatch']['ortools_version']}").classes(
                "subtle"
            )
    except (KeyError, ValueError, TypeError):
        ui.label("저장된 배차 설정을 확인할 수 없습니다.").classes("text-amber-900")
    ui.label(saved.budget_label).classes("subtle")
    if saved.policy in ("E0-A", "T"):
        if spec.get("region") == SEOUL:
            from .seoul_ppo import diagnostics_panel

            diagnostics_panel(saved)
        info = spec["independent"]
        counterpart = "규칙 배차"
        if saved.policy == "E0-A" and spec["policy"].get("version") == 8:
            ui.label("서울 28열 실험 · 과거 평균 대여·반납 포함").classes("subtle")
        if saved.policy == "T":
            if spec.get("region") == "seoul":
                ui.label(
                    "서울 T 미니배치 · "
                    + (
                        "유효 시각 균등 분배"
                        if spec["ppo"].get("seoul_balanced_t")
                        else "무작위"
                    )
                ).classes("subtle")
            ref = MileageReference.parse(spec["mileage_partner"])
            counterpart = (
                f"고정 E0-A · {ref.run_id} · {ref.steps:,}단계"
                if ref
                else truck_rules(spec["region"])[rule_name(spec["mileage_partner"])]
            )
            forced = sum(row["forced_actions"] for row in saved.updates)
            choices = sum(sum(row["actions"]) for row in saved.updates) - forced
            ui.label(f"지점별 누적 선택 {choices:,}건 · 강제 {forced:,}건").classes(
                "subtle"
            )
            if not choices:
                ui.label(
                    "선택 가능한 지점이 없어 정책망은 갱신되지 않았습니다. 차량 근무 시간과 학습 길이를 확인하세요."
                ).classes("text-amber-900")
        ui.label(
            f"2분 전 마감 · R2 · {counterpart} · "
            + ("모의 권역" if info["simulated_fleet"] else "서울 권역표")
            + " · 기준선 "
            + info["preflight_sha256"][:12]
        ).classes("subtle")
    else:
        ui.label(describe(saved.experiment, saved.intercept)).classes("subtle")
    ui.label(
        "감점 · " + " · ".join(f"{LABELS[k]} {v:g}" for k, v in spec["rewards"].items())
    ).classes("subtle")
    if spec.get("assumptions"):
        ui.label(spec["assumptions"]).classes("subtle")
    with ui.expansion("실행 ID와 판본 확인", icon="fingerprint").classes("w-full"):
        execution = spec["execution"]
        for key, value in (
            ("실행", saved.run_id),
            ("용도", PURPOSE_LABELS[spec["purpose"]]),
            ("입력", spec["input_version"]),
            ("환경", execution["environment_version"]),
            ("관측", execution["observation_schema_version"]),
            ("행동", execution["action_schema_version"]),
            ("행동 마스크", execution["mask_version"]),
            ("보상", execution["reward_version"]),
            ("정규화", execution["normalization_version"]),
            ("예측기 SHA-256", execution["predictor_sha256"]),
            ("행동 번호표 SHA-256", execution["action_table_sha256"]),
            ("코드 SHA-256", spec["code_sha256"]),
            ("정책 SHA-256", saved.checksum),
        ):
            ui.label(f"{key} · {value}").classes("text-xs break-all")
        if saved.has_date_split:
            split = spec["date_split"]
            ui.label(
                f"날짜표 {split['version']} · 실제 학습일 {len(saved.days):,}일"
            ).classes("text-xs")
            ui.label(f"날짜표 SHA-256 · {split['split_id']}").classes(
                "text-xs break-all"
            )


def rl_workspace(
    slot,
    get_drive,
    visible,
    *,
    get_region_id=lambda: SEOUL,
    models_dir=Path("data/models"),
):
    ready = available()
    runs = {}
    partners = {}
    last_status = None
    last_saved = None
    displayed_region = None
    drafts = {}
    revision = 0

    def local_status():
        job = slot.policies.get(get_region_id())
        return job.status if job else None

    async def model_scope():
        # 첫 타이머보다 먼저 누른 조회도 지역 초기화로 결과가 사라지지 않게 한다.
        drive, region = get_drive(), get_region_id()
        if displayed_region != region and supported(region):
            await refresh()
        return drive, region, revision

    async def show_exclusions():
        from .rl_compatibility import excluded_models

        drive, region, current = await model_scope()
        if not drive:
            ui.notify("공유 Drive를 먼저 연결하세요.", type="warning")
            return
        if not inspect_exclusions.enabled:
            return
        inspect_exclusions.disable()
        exclusions.clear()
        try:
            reasons, skipped = await run.io_bound(
                excluded_models, models_dir, drive, region
            )
        except (OSError, ValueError, TypeError) as exc:
            ui.notify(str(exc), type="warning")
            return
        finally:
            if not inspect_exclusions.is_deleted:
                inspect_exclusions.enable()
        if (
            exclusions.is_deleted
            or current != revision
            or region != get_region_id()
            or drive != get_drive()
        ):
            return
        exclusions.clear()
        with exclusions:
            ui.label(f"제외된 모델 {len(reasons)}개 · 읽기 실패 {skipped}개").classes(
                "font-medium"
            )
            if skipped:
                ui.label("읽기 실패한 모델은 파일과 실행 명세를 확인하세요.").classes(
                    "subtle"
                )
            for name, reason in reasons:
                ui.label(name).classes("text-sm font-medium break-all")
                ui.label(reason).classes("subtle break-all")

    async def load_predictors():
        drive, region, current = await model_scope()
        if not drive:
            ui.notify("공유 Drive를 먼저 연결하세요.", type="warning")
            return
        try:
            labels, _ = await run.io_bound(prediction_models, models_dir, drive, region)
            if current != revision or region != get_region_id() or drive != get_drive():
                return
            exclusions.clear()
            old = predictor.value
            predictor.set_options(
                {"average": "과거 평균", **labels},
                value=old if old in labels or old == "average" else None,
            )
            ui.notify(f"120분 모델 C 후보 {len(labels)}개")
        except (OSError, ValueError, TypeError) as exc:
            ui.notify(str(exc), type="warning")

    def new_request(region, precompute=False):
        run_id = (
            f"{region}-{policy.value}-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:8]}"
        )
        independent = policy.value in ("E0-A", "T")
        reference = None
        if policy.value == "T" and partner.value not in truck_rules(region):
            reference = partners.get(partner.value)
            if not reference or runs[reference.run_id].spec["purpose"] != purpose.value:
                raise ValueError("같은 용도의 고정 E0-A 또는 규칙 지급 C를 선택하세요.")
        if policy.value != "E0-A" and not predictor.value:
            raise ValueError("예측기를 선택하세요.")
        split, rows = dates.selection()
        return RunRequest(
            run_id,
            policy.value,
            rows[0].day,
            rows[-1].day,
            _integer(seed.value),
            _integer(steps.value),
            region=region,
            budget=None if independent else _integer(budget.value),
            model_id=None
            if policy.value == "E0-A" or predictor.value == "average"
            else predictor.value,
            models_dir=models_dir,
            intercept=-1.5 if independent else RESPONSE_INTERCEPT[response.value],
            mileage_partner=reference,
            mileage_rule=partner.value
            if policy.value == "T" and not reference
            else "C1",
            seoul_balanced_t=region == "seoul"
            and policy.value == "T"
            and bool(balanced_t.value),
            amp_bf16=bool(amp_bf16.value) and not precompute,
            parallel_envs=2
            if parallel_envs.value and independent and not precompute
            else 1,
            mileage_history=region == "seoul"
            and policy.value == "E0-A"
            and bool(mileage_history.value),
            dispatch=dispatch.read(),
            experiment=TRUCK_EXPERIMENT
            if policy.value == "T"
            else Experiment(lead_minutes=2)
            if independent
            else panel.read(),
            device=device.value,
            purpose=purpose.value,
            split_version=split.version,
            selected_days=tuple(row.day for row in rows if row.role == DateRole.TRAIN),
            split_id=split.identity()["split_id"],
            precompute_only=precompute,
            share_statistics=share.value and share.enabled,
        )

    preview_scope = None

    def current_preview_scope():
        region, drive = get_region_id(), get_drive()
        if not drive or not dates.can_train or not ready or displayed_region != region:
            return None
        status = local_status()
        return (
            drive,
            region,
            mileage_history.value,
            dates.revision,
            dates.first.value,
            dates.last.value,
            *(field.value for field in fields),
            predictor.value,
            partner.value,
            status.attempt_id if status else None,
            # 로컬 저장 직후 중단되면 통계 메시지가 바뀌지 않아도 다시 조회한다.
            status.running if status else None,
            status.normalization if status else None,
        )

    async def preview_statistics(force=False):
        nonlocal preview_scope
        scope = current_preview_scope()
        if scope is None:
            preview_scope = None
            cache_hint.set_text("학습 기간과 실행 환경을 확인하세요.")
            return
        if scope == preview_scope and not force:
            return
        preview_scope = scope
        drive, region = scope[:2]
        cache_hint.set_text("표준화 캐시 확인 중")
        try:
            request = new_request(region)
            cache = request.statistics_cache(drive, None)
            message = await run.io_bound(cache.candidates)
        except (ValueError, TypeError, KeyError, OSError):
            message = "학습 조건을 확인하세요."
        # 같은 조건으로 강제 재조회해도 가장 최근에 시작한 조회만 표시한다.
        if cache_hint.is_deleted or preview_scope is not scope:
            return
        if current_preview_scope() != scope:
            preview_scope = None
            return
        cache_hint.set_text(message or "캐시 확인 실패")

    async def refresh_cache():
        await preview_statistics(force=True)

    def begin(resuming=False, precompute=False):
        region = get_region_id()
        drive = get_drive()
        if (
            displayed_region != region
            or not supported(region)
            or not ready
            or not drive
            or not visible()
        ):
            ui.notify(
                "지원 지역과 공유 Drive, 강화학습 환경을 확인하세요.", type="warning"
            )
            return
        try:
            if resuming:
                saved = runs.get(picker.value)
                if not saved or saved.spec.get("region", SEOUL) != region:
                    raise ValueError("저장한 모델을 선택하세요.")
                if saved.spec["purpose"] != purpose.value:
                    raise ValueError("저장 정책과 같은 실행 용도를 선택하세요.")
                request = saved.request(
                    _integer(target.value), models_dir=models_dir, device=device.value
                )
            else:
                request = new_request(region, precompute)
            options = _training_options(
                request,
                capacities.value,
                roster.value,
                conflict.value,
                saved if resuming else None,
            )
        except (ValueError, TypeError) as exc:
            ui.notify(str(exc), type="warning")
            return
        if slot.start_policy(drive, request, **options) is None:
            ui.notify(blocked_message(request.region), type="warning")
        controls()

    def pause(region, attempt_id):
        if visible():
            if not slot.policies[region].request_stop(attempt_id):
                ui.notify(
                    "실행 상태가 바뀌었습니다. 현재 작업을 확인하세요.", type="warning"
                )
            controls()

    def blocked_message(region):
        job = slot.policies.get(region)
        status = job.status if job else None
        if status and status.running:
            return f"{get_region(region).label}에서 정책 학습 또는 사전 계산이 진행 중입니다."
        return JOB_BUSY_MESSAGE

    def show_jobs():
        nonlocal shown_attempts
        statuses = [
            status
            for job in slot.policies.values()
            if (status := job.status) and status.running
        ]
        keys = tuple((status.attempt_id, status.stopping) for status in statuses)
        if keys != shown_attempts:
            shown_attempts = keys
            job_panel.clear()
            job_labels.clear()
            job_panel.set_visibility(bool(statuses))
            for status in statuses:
                request = status.request
                region = request.region
                with (
                    job_panel,
                    ui.column().classes("w-full gap-1").mark(f"rl-job-{region}"),
                ):
                    ui.label(
                        f"이 PC에서 {'사전 계산 중' if request.precompute_only else '학습 중'} · {get_region(region).label} · {request.policy} · {request.run_id}"
                    ).classes("text-sm font-semibold break-all")
                    ui.label(dispatch_label(request.dispatch)).classes("subtle")
                    ui.label(
                        f"실행 중인 설정 · {PURPOSE_LABELS[request.purpose]} · "
                        f"{request.first} ~ {request.last} · 시드 {request.seed} · 목표 {request.steps:,}단계"
                    ).classes("subtle")
                    job_labels[region] = (
                        ui.label().classes("subtle").mark(f"rl-job-progress-{region}")
                    )
                    if status.stopping:
                        ui.label(
                            "사전 계산 중단 요청을 받았습니다."
                            if request.precompute_only
                            else "중단 요청을 받았습니다. 준비 중이면 검사를 멈추고, 학습 중이면 갱신을 저장한 뒤 멈춥니다."
                        ).classes("subtle")
                    else:
                        ui.button(
                            "사전 계산 중단"
                            if request.precompute_only
                            else "저장 후 중단",
                            icon="pause",
                            on_click=partial(pause, region, status.attempt_id),
                        ).props("outline").mark(f"rl-stop-{region}")

        for status in statuses:
            request = status.request
            progress = (
                f"표준화 {status.calibration_steps:,}단계"
                if request.precompute_only
                else f"{status.collected:,} / {request.steps:,}단계 · 저장 {status.saved:,}단계"
            )
            job_labels[request.region].set_text(f"{status.stage} · {progress}")

    def controls():
        show_jobs()
        status = local_status()
        running = bool(status and status.running)
        enabled = (
            ready
            and supported(get_region_id())
            and bool(get_drive())
            and slot.can_start_policy(get_region_id())
        )
        for field in fields:
            field.set_enabled(not running)
        independent = policy.value in ("E0-A", "T")
        operating = get_region_id() == "daejeon" and dates.version.value != "v001"
        if operating and partner.value != "C1":
            partner.set_value("C1")
        if operating and predictor.value != "average":
            predictor.set_value("average")
        partner.set_visibility(policy.value == "T")
        partner.set_enabled(not running and policy.value == "T" and not operating)
        truck_hint.set_visibility(policy.value == "T")
        for elem in (
            budget,
            response,
            panel_box,
            policy_hint,
            legacy_hint,
        ):
            elem.set_visibility(not independent)
        independent_hint.set_visibility(policy.value == "E0-A")
        mileage_history.set_visibility(
            policy.value == "E0-A" and get_region_id() == "seoul"
        )
        mileage_history.set_enabled(not running)
        balanced_t.set_visibility(policy.value == "T" and get_region_id() == "seoul")
        balanced_t.set_enabled(not running)
        parallel_envs.set_visibility(policy.value in ("E0-A", "T"))
        parallel_envs.set_enabled(not running)
        amp_bf16.set_enabled(not running and device.value != "cpu")
        if device.value == "cpu":
            amp_bf16.set_value(False)
        selectable = policy.value != "E0-A" and not operating
        for elem in (
            predictor,
            load_models,
            inspect_exclusions,
            exclusions,
            model_hint,
        ):
            elem.set_visibility(selectable)
        forecast_hint.set_visibility(not independent)
        for elem in (predictor, load_models):
            elem.set_enabled(not running and selectable)
        dates.set_enabled(not running)
        start.set_enabled(enabled and dates.can_train)
        prepare.set_enabled(enabled and dates.can_train)
        check_cache.set_enabled(enabled and dates.can_train)
        can_share = (not selectable or predictor.value == "average") and (
            policy.value != "T" or partner.value in truck_rules(get_region_id())
        )
        if not can_share:
            share.set_value(False)
        share.set_enabled(not running and can_share)
        local_only.set_visibility(not can_share)
        saved = runs.get(picker.value)
        capacities.set_visibility(
            operating
            or bool(saved and (saved.spec.get("date_split") or {}).get("calendar"))
        )
        for field in (roster, conflict):
            field.set_visibility(operating)
        for field in (capacities, roster, conflict):
            field.set_enabled(not running)
        resume.set_enabled(
            enabled
            and saved is not None
            and (saved.policy == "E0-A" or saved.budget is not None)
            and saved.has_date_split
            and (saved.spec.get("dispatch") or {}).get("routing_preset") is not None
        )
        if not ready:
            message = f"강화학습 환경으로 다시 실행하세요. {INSTALL}"
        elif not get_drive():
            message = "데이터 목록·생성에서 공유 Drive를 연결하세요."
        elif running:
            message = "탭을 닫아도 서버가 실행 중이면 학습이 계속됩니다."
        else:
            message = (
                blocked_message(get_region_id())
                if not slot.can_start_policy(get_region_id())
                else (
                    "선택한 월에서 학습일만 사용합니다."
                    if dates.can_train
                    else "공유 날짜표에서 학습일이 있는 월을 선택하세요."
                )
            )
        hint.set_text(message)

    def select_run():
        saved = runs.get(picker.value)
        detail.clear()
        resume_row.set_visibility(bool(saved))
        if saved:
            status = local_status()
            goal = saved.steps + saved.spec["ppo"]["rollout_steps"]
            if (
                status
                and status.request.run_id == saved.run_id
                and status.request.steps > saved.steps
            ):
                goal = status.request.steps
            target.set_value(goal)
            with detail:
                if saved.policy in ("E0-A", "T"):
                    learning_dashboard(saved, list(runs.values()), picker.set_value)
                    action_panel(saved)
                if not saved.has_date_split:
                    ui.label(
                        "날짜표 판본이 없어 이어서 학습할 수 없습니다. 새 학습을 시작하세요."
                    ).classes("text-orange-900 text-sm")
                elif "dispatch" not in saved.spec:
                    ui.label(
                        "배차 판본을 기록하기 전의 모델입니다. 이어서 학습하려면 저장 당시 코드를 사용하세요."
                    ).classes("text-orange-900 text-sm")
                _details(saved)
        controls()

    async def refresh():
        nonlocal revision, displayed_region, last_status, last_saved
        revision += 1
        current = revision
        region = get_region_id()
        if not supported(region):
            await dates.refresh()
            controls()
            return
        area = get_region(region)
        if displayed_region != region:
            if displayed_region is not None:
                drafts[displayed_region] = tuple(field.value for field in fields)
            displayed_region = region
            exclusions.clear()
            predictor.set_options({"average": "과거 평균"}, value="average")
            values = drafts.get(
                region,
                (
                    "E",
                    "development",
                    42,
                    288,
                    DEFAULT_MONTHLY_BUDGET,
                    "R2",
                    "auto",
                    DEFAULT_DISPATCH.routing_preset,
                    DEFAULT_DISPATCH.cadence.value,
                    DEFAULT_DISPATCH.split_mode,
                    *(panel.defaults[key] for key in panel.controls),
                ),
            )
            mileage_history.set_value(False)
            balanced_t.set_value(False)
            parallel_envs.set_value(False)
            amp_bf16.set_value(False)
            policy.set_options(
                {k: POLICIES[k] for k in ("E", "E0-A", "T")}
                if area.mileage_only
                else POLICIES,
                value=values[0],
            )
            for field, value in zip(fields[1:], values[1:], strict=True):
                field.set_value(value)
            if region == "daejeon" and dates.version.value != "v001":
                update_dispatch()
            else:
                preview_dispatch()
            policy_hint.set_text(
                "대전 비교용 E는 미지급, 대여 100·200P, 반납 100·200P 중 하나를 고르고 규칙으로 배차합니다."
                if area.mileage_only
                else "E는 미지급, 대여 100·200P, 반납 100·200P 중 하나를 고르고 배차를 위임합니다. F는 트럭 개입률 0·50·100%를 조합한 15개 행동 중 하나를 고릅니다."
            )
            assumptions.set_visibility(bool(area.assumptions))
            forecast_hint.set_text(
                f"모의 센터 {area.centers}곳 · 정책 관측에 공휴일 미반영"
            )
            last_status = last_saved = None
            runs.clear()
            partners.clear()
            partner.set_options(truck_rules(get_region_id()), value="C1")
            picker.set_options({}, value=None)
            picker.set_visibility(False)
            warning.set_visibility(False)
            select_run()
            caption.set_text("모델과 학습 기간을 선택하세요.")
            phase.set_text("실행 대기")
            hardware.set_text("")
            progress.set_value(0)
            count.set_text("수집한 단계 없음")
            timestamp.set_text("관측 대기")
            resources.set_text("")
            cache_result.set_text("")
            for field in (active, missing, reward, mean):
                field.set_text("—")
        badge.set_text(f"{area.label} 전역")
        # 서버의 실행 슬롯은 브라우저보다 오래 산다. Drive 조회를 기다리지 않고
        # 현재 진행률과 동일 시도의 중단 버튼부터 복원한다.
        render_status()
        await dates.refresh()
        try:
            result = await run.io_bound(list_runs, region)
            if result is None:
                return
            saved, errors = result
        except (ValueError, OSError) as exc:
            saved, errors = [], [str(exc)]
        if current != revision or region != get_region_id():
            return
        runs.clear()
        runs.update((s.run_id, s) for s in saved)
        partners.clear()
        partners.update(
            {
                f"{s.run_id}:{s.steps}:{s.checksum}": MileageReference(
                    s.run_id, s.steps, s.checksum
                )
                for s in saved
                if s.policy == "E0-A" and s.has_date_split
            }
        )
        partner_options = truck_rules(get_region_id())
        for key, ref in partners.items():
            label = PURPOSE_LABELS[runs[ref.run_id].spec["purpose"]]
            partner_options[key] = (
                f"고정 E0-A · {label} · {ref.run_id} · {ref.steps:,}단계"
            )
        partner.set_options(
            partner_options,
            value=partner.value if partner.value in partner_options else None,
        )
        options = {
            s.run_id: f"{PURPOSE_LABELS[s.spec['purpose']]} · {s.policy}  ·  {s.days[0]} ~ {s.days[-1]}  ·  {s.steps:,}단계  ·  {s.run_id}"
            for s in saved
        }
        status = local_status()
        preferred = (
            status.request.run_id
            if status and status.request.run_id in runs
            else picker.value
        )
        picker.set_options(
            options, value=preferred if preferred in runs else next(iter(options), None)
        )
        picker.set_visibility(bool(saved))
        empty.set_visibility(not saved)
        warning.set_text(" / ".join(errors))
        warning.set_visibility(bool(errors))
        select_run()

    def render_status():
        nonlocal last_status
        controls()
        status = local_status()
        if status is None or status is last_status:
            return
        last_status = status
        request = status.request
        phase.set_text(status.stage)
        hardware.set_text(
            f"학습 장치 · {status.device_label}"
            if status.device_label
            else f"선택한 장치 · {DEVICE_OPTIONS[request.device]}"
        )
        caption.set_text(
            f"{POLICIES[request.policy]}  ·  {request.first} ~ {request.last}  ·  학습 {len(request.days):,}일  ·  시드 {request.seed}  ·  "
            + (
                ("28열 실험 · " if request.mileage_history else "")
                + "개인 한도 적용 · 지자체 예산 제한 없음"
                if request.policy == "E0-A"
                else ("유효 시각 균등 분배 · " if request.seoul_balanced_t else "")
                + "월 예산표"
                if request.policy == "T"
                else f"월 예산 {request.budget:,}P"
            )
        )
        cache_result.set_text(status.normalization)
        if status.diagnostic_fraction is not None:
            progress.set_value(status.diagnostic_fraction)
            count.set_text(
                f"검산 하루 진행률 {status.diagnostic_fraction:.1%} · PPO 학습 전"
            )
        elif request.precompute_only or status.stage == "표준화 통계 계산":
            total = len(request.days) * 144
            complete = status.stage == "표준화 통계 준비 완료"
            progress.set_value(1 if complete else status.calibration_steps / total)
            count.set_text(
                "통계 준비 완료 · 학습 단계 차감 없음"
                if complete
                else f"표준화 {status.calibration_steps:,} / {total:,}회 · 학습 전"
            )
        else:
            progress.set_value(status.collected / request.steps)
            count.set_text(
                f"{status.collected:,} / {request.steps:,}단계  ·  저장 {status.saved:,}단계"
            )
        resources.set_text(
            f"프로세스 메모리 {status.rss_bytes / 2**20:,.0f} MiB · 임시 캐시 {status.cache_bytes / 2**20:,.0f} MiB · 학습 {status.steps_per_second:.2f}단계/초"
            if status.rss_bytes
            else ""
        )
        timestamp.set_text(
            f"{status.at} KST"
            + (
                f" 구간 종료 잔액 {status.remaining:,}P"
                if status.remaining is not None
                else ""
            )
            if status.at
            else "지역 입력 확인 중"
            if status.running
            else "관측 없음"
        )
        active.set_text(
            f"{status.active:,} / {status.stations:,}곳" if status.stations else "—"
        )
        missing.set_text(
            f"{status.missing / status.stations:.1%}" if status.stations else "—"
        )
        reward.set_text(f"{status.reward:,.2f}" if status.reward is not None else "—")
        mean.set_text(
            f"{status.mean_reward:,.2f}" if status.mean_reward is not None else "—"
        )

    async def sync():
        nonlocal last_saved
        if not visible():
            return
        if displayed_region != get_region_id():
            await refresh()
            return
        render_status()
        await dates.refresh()
        status = local_status()
        if not status or displayed_region != get_region_id():
            return
        key = (status.request.region, status.request.run_id, status.saved)
        if status.saved and key != last_saved:
            last_saved = key
            await refresh()

    with ui.element("main").classes("catalog-layout training-layout").mark("rl-panel"):
        with ui.column().classes("w-full gap-5 min-w-0"):
            with ui.element("section").classes("dashboard-card w-full"):
                with ui.row().classes("panel-heading w-full items-center"):
                    workspace_heading("재배치 정책 학습", "psychology")
                    badge = ui.badge("지역 확인 중", color="primary").props("outline")
                policy = (
                    ui.toggle(POLICIES, value="E")
                    .props("no-caps unelevated")
                    .classes("w-full")
                )
                policy_hint = ui.label().classes("subtle")
                partner = (
                    ui.select(
                        truck_rules(get_region_id()),
                        value="C1",
                        label="T 학습 중 마일리지 정책",
                    )
                    .props("outlined dense")
                    .classes("w-full")
                )
                truck_hint = ui.label(
                    "T · 57열 · 개입률 0·50·100% · 적용 2분 전 마감 · 시민 반응 R2(서울·대전 01시 반납 M1, 대전 구판 M0). 대전 01시는 과거 평균 B v2와 C1(P11 A)으로 고정합니다. 서울·대전 구판은 과거 평균 또는 120분 모델 C를 선택합니다. 기본 지급은 C1이며 서울 C0만 별도 적립 기준을 사용합니다. 고정 E0-A는 같은 지역·용도·날짜표와 지점 구성이 필요하며 T 학습일 안에서 학습한 모델만 선택하세요."
                ).classes("subtle")
                assumptions = ui.label().classes("text-amber-900 font-semibold")
                purpose = purpose_field().classes("w-full")
                ui.label(
                    "대전 01시 판본은 00:58 마감으로 시작합니다. 자정 시작 과거 본 실험은 00:10부터 판단합니다. "
                    "전날 거래는 발생 즉시 수신했다고 가정하며 실제 수신 지연은 검증하지 않습니다."
                ).classes("subtle")
                dates = LearningCalendar(get_drive, get_region_id)
                with ui.element("div").classes("period-form"):
                    seed = ui.number("난수 시드", value=42, min=0, step=1).props(
                        "outlined dense"
                    )
                    steps = ui.number("목표 단계", value=288, min=1, step=1).props(
                        "outlined dense"
                    )
                    budget = ui.number(
                        "도시 월 예산 (P)", value=DEFAULT_MONTHLY_BUDGET, min=0, step=1
                    ).props("outlined dense")
                    response = response_field()
                capacities = ui.textarea(
                    "대전 01시 · 선정 지점별 K (JSON) · 재개 시에도 입력"
                ).classes("w-full")
                roster = ui.select(["TRK-01", "TRK-02"], label="신규 실행 · 선정 편성")
                conflict = ui.select(
                    ["I00", "I02"], label="신규 실행 · 선정 재고 충돌 처리"
                )
                dispatch = DispatchPanel()

                def preview_dispatch():
                    region = get_region_id()
                    operating = region == "daejeon" and dates.version.value != "v001"
                    from ai_backend.rebalancing.regions import TASHU_ASSUMPTIONS

                    if supported(region):
                        assumptions.set_text(
                            TASHU_ASSUMPTIONS
                            if operating
                            else get_region(region).assumptions
                        )
                    dispatch.preview(region, policy.value, operating)

                def update_dispatch():
                    if get_region_id() == "daejeon":
                        dispatch.algorithm.set_value(
                            "T08"
                            if dates.version.value != "v001"
                            else DEFAULT_DISPATCH.routing_preset
                        )
                        dispatch.split_mode.set_value(
                            "fixed"
                            if dates.version.value != "v001"
                            else DEFAULT_DISPATCH.split_mode
                        )
                    preview_dispatch()
                    controls()

                dates.version.on_value_change(update_dispatch)
                for field in (
                    dispatch.algorithm,
                    dispatch.cadence,
                    dispatch.split_mode,
                    policy,
                ):
                    field.on_value_change(preview_dispatch)
                device = (
                    ui.select(DEVICE_OPTIONS, label="학습 장치", value="auto")
                    .props("outlined dense")
                    .classes("w-full")
                    .mark("rl-device")
                )
                ui.label(
                    "새 학습과 이어서 학습에 적용합니다. 자동 감지는 CUDA를 사용할 수 있으면 GPU를, 그 외에는 CPU를 선택합니다."
                ).classes("subtle")
                with ui.expansion("GPU 실행 방법", icon="memory").classes("w-full"):
                    ui.label(
                        "NVIDIA 드라이버가 설치된 PC에서 아래 명령으로 대시보드를 실행하세요. 시뮬레이션은 CPU에서 처리합니다."
                    ).classes("subtle")
                    ui.code(
                        "uv run --locked --group rl-cuda python -m ai_backend.ui.dashboard",
                        language="powershell",
                    ).classes("w-full")
                with ui.column().classes("w-full") as panel_box:
                    panel = ExperimentPanel()
                balanced_t = (
                    ui.checkbox(
                        "서울 T 실험 · 선택 가능한 시각을 미니배치에 균등 분배 (새 학습)"
                    )
                    .props("dense")
                    .mark("rl-seoul-balanced")
                )
                balanced_t.set_visibility(False)
                amp_bf16 = ui.checkbox(
                    "GPU BF16 혼합 정밀도 · PPO 신경망 갱신 (새 학습)"
                ).props("dense")
                device.on_value_change(lambda: controls())
                parallel_envs = (
                    ui.checkbox("시뮬레이션 환경 2개 병렬 (새 학습 · 288단계 배수)")
                    .props("dense")
                    .set_visibility(False)
                )
                mileage_history = ui.checkbox(
                    "서울 28열 실험 · 0~30분과 30~60분 과거 평균 대여·반납 4열 추가 (새 학습)"
                ).props("dense")
                mileage_history.set_visibility(False)
                independent_hint = ui.label(
                    "E0-A · 기본 24열 · 예산 입력 없음 · 마일리지 5종 · 적용 2분 전 마감 · 시민 반응 R2(서울 반납 M1, 그 외 M0, 최대 효용) · 공휴일 반영 · 기본 24열에서는 규칙 배차와 기준선에만 과거 평균 사용. 학습은 개인·거래 한도와 지급 비용을 적용합니다. 제한 예산 검증에만 config/rebalancing/budgets의 월 예산표가 필요합니다. 서울 개발은 권역표가 없으면 11개 모의 센터를 사용합니다. 본 실험은 지역별 criteria.json과 서울 fleet.json이 필요합니다."
                ).classes("subtle")
                independent_hint.set_visibility(False)
                fields = (
                    policy,
                    purpose,
                    seed,
                    steps,
                    budget,
                    response,
                    device,
                    dispatch.algorithm,
                    dispatch.cadence,
                    dispatch.split_mode,
                    *panel.controls.values(),
                )
                legacy_hint = ui.label(
                    "모든 센터가 월 예산을 공유합니다. 기본 900,000P는 실험값이며 경과일에 비례해 기초 집행액을 가정합니다. "
                    "잔액은 AI에 제공하지 않고 반납 후 대여부터 심사합니다."
                ).classes("subtle")
                ui.label(
                    "10분마다 결정 · 하루 144단계 · 288단계마다 저장 · 마지막 구간도 저장"
                ).classes("text-sm font-medium")
                predictor = ui.select(
                    {"average": "과거 평균"},
                    value="average",
                    label="학습용 수요 예측기",
                ).classes("w-full")
                load_models = ui.button(
                    "120분 모델 C 불러오기", on_click=load_predictors
                ).props("outline")
                model_hint = ui.label(
                    "월별 고정·외부 자료를 읽고 최근 실적과 이웃 이용량은 모의 거래로 갱신합니다. "
                    "모델 선정 이후 날짜를 선택하세요. 시작 시 월별 자료와 관측 마감을 검사합니다."
                ).classes("subtle")
                inspect_exclusions = (
                    ui.button(
                        "제외 사유 확인", icon="info_outline", on_click=show_exclusions
                    )
                    .props("flat dense no-caps")
                    .mark("rl-exclusions")
                )
                exclusions = ui.column().classes(
                    "w-full gap-1 max-h-64 overflow-y-auto"
                )
                forecast_hint = ui.label().classes("subtle")
                policy.on_value_change(lambda: controls())
                predictor.on_value_change(lambda: controls())
                partner.on_value_change(lambda: controls())
                with ui.column().classes("w-full gap-1 rounded-lg border p-3"):
                    with ui.row().classes("w-full items-center justify-between"):
                        ui.label("표준화 통계").classes("font-semibold")
                        check_cache = ui.button(
                            "캐시 확인", icon="refresh", on_click=refresh_cache
                        ).props("flat dense")
                    cache_hint = (
                        ui.label()
                        .classes("text-sm text-primary")
                        .props('role="status"')
                        .mark("rl-cache-status")
                    )
                    ui.label(
                        "선택한 학습일 전체를 1회 모의 실행합니다. 같은 입력이면 새 학습에서 로컬, Drive 순으로 재사용합니다."
                    ).classes("subtle")
                    share = ui.checkbox("통계만 공유 Drive에 저장", value=False).mark(
                        "rl-cache-share"
                    )
                    local_only = ui.label(
                        "모델 C 또는 고정 E0-A를 사용하면 로컬에만 저장합니다."
                    ).classes("subtle")
                    prepare = (
                        ui.button(
                            "표준화 통계 사전 계산",
                            icon="calculate",
                            on_click=lambda: begin(precompute=True),
                        )
                        .props("outline no-caps")
                        .mark("rl-precompute")
                    )
                start = ui.button(
                    "새 정책 학습", icon="play_arrow", on_click=lambda: begin()
                ).props("unelevated no-caps")
                hint = ui.label().classes("subtle break-all")
            with ui.element("section").classes("dashboard-card w-full"):
                with ui.row().classes("panel-heading w-full items-center"):
                    workspace_heading("저장 모델", "folder_open")
                    ui.button("새로고침", icon="refresh", on_click=refresh).props(
                        "flat dense"
                    )
                empty = ui.label("이 PC에 저장된 정책이 없습니다.").classes("subtle")
                warning = ui.label().classes("text-orange-900 break-all text-sm")
                picker = (
                    ui.select(
                        {},
                        label="로컬 실행 · 최신 저장 단계",
                        on_change=lambda: select_run(),
                    )
                    .props("outlined dense")
                    .classes("w-full")
                )
                detail = ui.column().classes("w-full gap-3")
                with ui.row().classes("w-full items-center") as resume_row:
                    target = (
                        ui.number("재개 후 누적 목표", min=1, step=1)
                        .props("outlined dense")
                        .classes("flex-1")
                    )
                    resume = ui.button(
                        "이어서 학습", icon="resume", on_click=lambda: begin(True)
                    ).props("outline")
                for element in (picker, warning, resume_row):
                    element.set_visibility(False)
                ui.label(
                    "이 PC에만 저장됩니다. 재개 시 저장된 설정을 사용하고 입력 판본과 체크섬을 검사합니다."
                ).classes("subtle")
        with ui.element("aside").classes("dashboard-card training-aside"):
            with ui.row().classes("panel-heading items-center"):
                workspace_heading("학습 현황", "insights")
                ui.icon("monitor_heart", size="sm", color="primary")
            caption = ui.label("모델과 학습 기간을 선택하세요.").classes("subtle")
            hardware = ui.label().classes("text-sm font-semibold text-primary")
            with ui.column().classes("training-state w-full gap-2"):
                cache_result = ui.label().classes("subtle break-all")
                phase = ui.label("실행 대기").classes("font-bold break-all")
                progress = (
                    ui.linear_progress(value=0)
                    .props("rounded size=8px")
                    .classes("w-full")
                )
                count = ui.label("수집한 단계 없음").classes("subtle")
            timestamp = ui.label("관측 대기").classes("text-sm font-semibold")
            resources = ui.label().classes("subtle")
            with ui.element("div").classes("period-form"):
                active = _metric("적용 / 당일 대여소")
                missing = _metric("입력 결측률")
                reward = _metric("현재 10분 보상")
                mean = _metric("최근 갱신 평균 보상")
            ui.label(
                "결측률은 당일 대여소 중 재고·수요 예측 등 필수 입력이 없는 비율입니다. 미운영은 제외 사유로 따로 처리합니다."
            ).classes("subtle")
            shown_attempts = ()
            job_labels = {}
            job_panel = ui.column().classes("w-full gap-2")
            job_panel.set_visibility(False)
    dates.on_change = controls
    controls()

    async def refresh_preview():
        if visible():
            await preview_statistics()

    ui.timer(0.6, sync)
    ui.timer(0.8, refresh_preview)
    return refresh
