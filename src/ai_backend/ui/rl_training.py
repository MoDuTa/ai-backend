"""지역별 정책 학습을 별도 프로세스로 실행하고 대시보드에 최근 상태를 보관한다."""

import logging
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, field, replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock
from time import perf_counter
from uuid import uuid4

import psutil
from nicegui import run

from ai_backend.preprocessing.output_lock import output_lock
from ai_backend.rebalancing.regions import (
    TASHU_INPUT_VERSION,
    get_region,
)

from .rl_runs import RunRequest, prediction_models, read_latest
from .rl_worker import TrainingPaused as _Paused
from .rl_worker import run_in_process

INSTALL = "uv run --locked --group rl python -m ai_backend.ui.dashboard"
logger = logging.getLogger(__name__)


def available():
    return all(
        find_spec(name) is not None for name in ("gymnasium", "torch", "ortools")
    )


@dataclass(frozen=True)
class Status:
    request: RunRequest
    stage: str = "실행 준비"
    diagnostic_fraction: float | None = None
    running: bool = True
    collected: int = 0
    saved: int = 0
    at: str = ""
    stations: int = 0
    active: int = 0
    missing: int = 0
    reward: float | None = None
    remaining: int | None = None
    mean_reward: float | None = None
    loss: float | None = None
    cache_bytes: int = 0
    rss_bytes: int = 0
    steps_per_second: float = 0
    device_label: str = ""
    normalization: str = ""
    calibration_steps: int = 0
    # 같은 체크포인트를 같은 설정으로 재시도해도 이전 탭의 요청과 구별한다.
    attempt_id: str = field(default_factory=lambda: uuid4().hex)
    stopping: bool = False


def run_worker(drive, request, report, stop, **options):
    run_in_process(train_region, drive, request, report, stop, **options)


class PolicyJob:
    """한 지역의 학습 상태와 중단 요청을 보관한다."""

    def __init__(self):
        self._lock = Lock()
        self._status = None
        self._stop = Event()

    @property
    def status(self) -> Status | None:
        with self._lock:
            return self._status

    def request_stop(self, attempt_id: str) -> bool:
        with self._lock:
            current = self._status
            if (
                not current
                or not current.running
                or current.stopping
                or current.attempt_id != attempt_id
            ):
                return False
            self._status = replace(current, stopping=True)
            self._stop.set()
            return True

    def report(self, **values):
        with self._lock:
            self._status = replace(self._status, **values)

    def start(self, slot, drive: Path, request: RunRequest, **options):
        queued_at = perf_counter()
        task = slot.start_policy_task(
            request.region,
            lambda: run.io_bound(self._execute, drive, request, queued_at, **options),
        )
        if task is None:
            return None
        with self._lock:
            self._stop.clear()
            self._status = Status(
                request, collected=request.completed, saved=request.completed
            )
        return task

    def _execute(self, drive, request, queued_at=None, **options):
        try:
            timing = {"queued_at": queued_at} if request.policy in ("E0-A", "T") else {}
            self.report(stage="학습 프로세스 시작")
            run_worker(drive, request, self.report, self._stop, **timing, **options)
        except _Paused:
            if request.precompute_only:
                stage = "사전 계산 중단"
            elif self.status.saved > request.completed:
                stage = "저장 후 중단"
            else:
                stage = "학습 준비 중 중단"
            self.report(stage=stage, running=False, diagnostic_fraction=None)
        except Exception as exc:
            logger.exception("%s 정책 학습 실패", request.region)
            self.report(
                stage=f"학습 실패 · {exc}", running=False, diagnostic_fraction=None
            )
        else:
            # 자식 종료와 부모의 완료 표시 사이에 수락한 중단도 같은 잠금에서 반영한다.
            with self._lock:
                stage = "학습 완료"
                if request.precompute_only:
                    stage = (
                        "사전 계산 중단"
                        if self._status.stopping
                        else "표준화 통계 준비 완료"
                    )
                self._status = replace(
                    self._status, stage=stage, running=False, diagnostic_fraction=None
                )


def _watch_baseline(engine, fleet, policy, report, stop):
    """하루 검산의 10분 구간과 센터 탐색을 관찰한다. PPO 단계에는 합산하지 않는다."""
    from weakref import proxy

    from ai_backend.rebalancing.evaluation.day import STEPS

    city = proxy(engine)
    original = engine.measure
    centers = len(fleet.groups)
    finished = 0

    def measure(phase):
        nonlocal finished
        if phase == "dispatch":
            if stop.is_set():
                raise _Paused
            finished = 0
            at = city.snapshot.at
            step = (at.hour * 60 + at.minute) // 10
            report(
                at=f"{at:%Y-%m-%d %H:%M}",
                stage=f"정책 {policy} 검산 · {step + 1}/{STEPS}회차 · 배차 확인",
                diagnostic_fraction=step / STEPS,
            )
        elif phase == "settlement":
            report(stage=f"정책 {policy} 검산 · 하루 정산", diagnostic_fraction=1.0)
        return original(phase)

    def solved(case, *_):
        nonlocal finished
        if stop.is_set():
            raise _Paused
        finished += 1
        step = (case.at.hour * 60 + case.at.minute) // 10
        report(
            stage=(
                f"정책 {policy} 검산 · {step + 1}/{STEPS}회차 · "
                f"센터 {centers}곳 중 {finished}곳 탐색 완료 · {case.center}"
            )
        )

    engine.measure = measure
    fleet.measure = solved


def _inputs(drive, days, report, region, inputs, store, audit, model_c=None):
    from ai_backend.rebalancing.evaluation.dispatch import mock_network
    from ai_backend.rebalancing.evaluation.holdout import record_usage

    process = psutil.Process()
    cache = region.directory("cache")
    for i, day in enumerate(days, 1):
        audit.begin(day)
        report(stage=f"{region.label} 자료 준비 · {day} ({i}/{len(days)})")
        if model_c is None:
            record_usage([day], "training", region.id)
            forecast = inputs.load_average(drive, day)
        else:
            forecast = model_c(day, usage="training")
        raw = audit.load_day(inputs, drive, day, cache)
        audit.inspect(raw, selected=forecast)
        data = replace(
            raw, initial=mock_network(raw.initial, raw.locations, region.centers)
        )
        store.add(day, data, forecast)
        del forecast, raw, data
        report(cache_bytes=store.size, rss_bytes=process.memory_info().rss)


def _prepare(drive, request, report, region, inputs, store, audit):
    from ai_backend.rebalancing.evaluation.holdout import check_unused

    check_unused(request.days, region.id)
    audit.policy([day.isoformat() for day in request.days], [request.seed])
    if request.model_id is None:
        return _inputs(drive, request.days, report, region, inputs, store, audit)
    from ai_backend.rebalancing.evaluation.input_versions import check_feature_periods
    from ai_backend.rebalancing.evaluation.supervised import ModelCSource

    report(stage="모델 C와 월별 피처 판본 확인")
    _, paths = prediction_models(request.models_dir, drive, region.id)
    if request.model_id not in paths:
        raise ValueError("선택한 지역에서 동일한 모델 C를 찾지 못했습니다.")
    with TemporaryDirectory(prefix="rl-c-") as tmp:
        source = ModelCSource(
            paths[request.model_id],
            inputs.datasets(drive),
            Path(tmp),
            request.days,
            region=region.id,
            lead_minutes=audit.lead_minutes,
            dynamic=True,
            drive=drive,
        )
        if source.metadata["model"] != request.model_id:
            raise ValueError("선택 후 모델 C가 변경되었습니다.")
        audit.model(source.metadata, request.days[0], "정책 학습")
        check_feature_periods(source, request.days, request.purpose, label="학습일")
        return _inputs(
            drive, request.days, report, region, inputs, store, audit, source
        )


def train_region(
    drive,
    request,
    report,
    stop,
    *,
    queued_at=None,
    check_precompute=None,
    capacities=None,
    roster=None,
    conflict="I00",
):
    """입력 준비 실패, 일시 중단, 정상 완료 때 모두 이번 실행의 캐시를 해제한다."""
    from ai_backend.rebalancing.day_cache import DayCache

    diagnostics = nullcontext()
    if request.policy in ("E0-A", "T"):
        from ai_backend.rebalancing.training_diagnostics import TrainingDiagnostics

        diagnostics = TrainingDiagnostics(request, queued_at=queued_at)
    with ExitStack() as run_resources:
        if not request.precompute_only:
            folder = get_region(request.region).run_path(request.run_id)
            folder.parent.mkdir(parents=True, exist_ok=True)
            try:
                lock = folder.with_name(f".{folder.name}.lock")
                if lock.resolve() != lock:
                    raise ValueError("정책 학습 잠금에 외부 연결을 사용할 수 없습니다.")
                run_resources.enter_context(output_lock(lock))
            except FileExistsError as exc:
                raise ValueError(
                    "같은 지역·실행 ID로 정책 학습이 이미 진행 중입니다."
                ) from exc
        timing = run_resources.enter_context(diagnostics)
        store = run_resources.enter_context(DayCache(request.days))
        try:
            _train(
                drive,
                request,
                report,
                stop,
                store,
                timing,
                check_precompute,
                capacities=capacities,
                roster=roster,
                conflict=conflict,
            )
        except _Paused:
            if timing:
                timing.info["paused"] = True
            raise


def _train(
    drive,
    request,
    report,
    stop,
    store,
    timing=None,
    check_precompute=None,
    *,
    capacities=None,
    roster=None,
    conflict="I00",
):
    import ortools
    import torch

    from ai_backend.rebalancing.date_split import check_resume_dates
    from ai_backend.rebalancing.date_split_sharing import verify_registered_split
    from ai_backend.rebalancing.engine import CitizenResponse
    from ai_backend.rebalancing.engine.mileage import experiment_limits
    from ai_backend.rebalancing.evaluation.fleet import routed_engine
    from ai_backend.rebalancing.evaluation.preflight import Preflight
    from ai_backend.rebalancing.gym_env import RebalancingEnv
    from ai_backend.rebalancing.joint_policy import ActionSpace
    from ai_backend.rebalancing.mileage_training import (
        PPOSettings,
        train_joint,
        train_mileage,
        train_truck,
    )
    from ai_backend.rebalancing.policy_checkpoints import CheckpointRun, _code_hash
    from ai_backend.rebalancing.resume_compatibility import normalize_resume_code
    from ai_backend.rebalancing.training_device import (
        check_bf16,
        device_label,
        resolve_device,
    )
    from ai_backend.rebalancing.version import state_width_for

    region = get_region(request.region)
    measure = timing.measure if timing else nullcontext
    days = request.days
    saved = None
    settings = PPOSettings(
        seoul_balanced_t=request.seoul_balanced_t,
        parallel_envs=request.parallel_envs,
        amp_bf16=request.amp_bf16,
    )
    if request.completed:
        with measure("resume_manifest"):
            saved = read_latest(region.run_path(request.run_id), region=region.id)
        if not saved or saved.steps != request.completed:
            raise ValueError("저장 단계가 바뀌었습니다. 목록을 새로고침하세요.")
    report(stage="학습 장치 확인")
    device = resolve_device(request.device)
    if request.amp_bf16:
        check_bf16(device)
    report(device_label=device_label(device))
    if timing:
        timing.info.update(
            device=device, device_label=device_label(device), code_sha256=_code_hash()
        )
    report(stage="공유 날짜표와 학습일 확인")
    split = verify_registered_split(drive, region.id, request.split_version)
    identity = split.identity()
    if timing:
        timing.info["split_id"] = identity["split_id"]
        timing.info["precompute_only"] = request.precompute_only
    if request.split_id is not None and request.split_id != identity["split_id"]:
        raise ValueError("선택 후 공유 날짜표가 바뀌었습니다. 날짜표를 새로고침하세요.")
    split.require_training_days(days)
    if split.calendar:
        from ai_backend.rebalancing.date_split import DateRole
        from ai_backend.rebalancing.evaluation.periods import check_operating_dates

        check_operating_dates(split, days, DateRole.TRAIN)
    if saved:
        if (
            request.policy == "T"
            and request.model_id
            and not saved.spec.get("model_period_sha256")
        ):
            raise ValueError(
                "T 저장본에 모델 C 기간 근거 해시가 없습니다. 새 학습을 시작하세요."
            )
        check_resume_dates(saved.spec, identity, days)
        if saved.request(
            request.steps, models_dir=request.models_dir, device=request.device
        ) != replace(
            request,
            first=days[0],
            last=days[-1],
            selected_days=days,
            split_id=identity["split_id"],
        ):
            raise ValueError(
                "저장 단계의 학습 조건이 바뀌었습니다. 목록을 새로고침하세요."
            )
        # 요청이 저장 조건과 같음을 확인했다. 실제 입력은 환경 복원에서 다시 대조한다.
        normalize_resume_code(
            saved.spec.copy(),
            {
                **saved.spec,
                "code_sha256": timing.info["code_sha256"] if timing else _code_hash(),
                "training_sha256": _code_hash(training_only=True),
            },
        )
        if (saved.spec.get("dispatch") or {}).get(
            "ortools_version"
        ) != ortools.__version__:
            raise ValueError(
                "저장된 OR-Tools 버전을 확인할 수 없거나 현재 버전과 다릅니다. 저장 당시 환경을 사용하세요."
            )
        settings = PPOSettings(**saved.spec["ppo"])
    inputs = region.inputs()
    if split.calendar:
        inputs = inputs.for_operating_day(split, capacities)
    checkpoint = CheckpointRun(
        request.run_id,
        TASHU_INPUT_VERSION if split.calendar else region.input_version,
        f"model-c:{request.model_id}" if request.model_id else inputs.average_version,
        region.mapping_version,
        region.id,
        purpose=request.purpose,
        date_split=split,
        drive=drive,
        dispatch=request.dispatch,
    )
    independent = request.policy in ("E0-A", "T")
    partner = None
    resources = None
    if roster is not None or conflict != "I00":
        from ai_backend.rebalancing.resource_scenario import TashuResources

        if (
            not split.calendar
            or not independent
            or roster not in (None, "TRK-01", "TRK-02")
        ):
            raise ValueError("대전 운영일 선정 편성·충돌 설정을 확인하세요.")
        resources = TashuResources(region.id, tashu_roster=roster or "TRK-02")
    with Preflight(
        region,
        days,
        "training",
        request.purpose,
        request.run_id,
        lead_minutes=request.experiment.lead_minutes,
        historical=independent and request.purpose == "main",
    ) as audit:
        audit.report["date_split"] = identity
        if not independent:
            _prepare(drive, request, report, region, inputs, store, audit)
        else:
            from ai_backend.rebalancing.evaluation.holdout import check_unused
            from ai_backend.rebalancing.evaluation.supervised import (
                truck_forecast,
                truck_model_source,
            )
            from ai_backend.rebalancing.independent_run import (
                IndependentDays,
                diagnostic_days,
            )
            from ai_backend.simulation.archive_batch import archive_batch

            check_unused(days, region.id)
            audit.policy([d.isoformat() for d in days], [request.seed])
            report(stage="학습용 원장과 공휴일 확인")

            class TrainingDays(IndependentDays):
                def engine(self, day, seed, policy=None):
                    engine, fleet, _ = self.build(day, seed, policy)
                    if policy in ("B", "C"):
                        _watch_baseline(engine, fleet, policy, report, stop)
                    return engine

            with measure("budget_and_calendar"):
                prepared = TrainingDays(
                    drive,
                    region,
                    days,
                    request.purpose,
                    store,
                    request.experiment,
                    training=request.policy == "E0-A",
                    training_policy=request.policy,
                    resources=resources,
                    conflict=conflict,
                    date_split=split,
                    dispatch=request.dispatch,
                )
            if request.mileage_partner is not None:
                from ai_backend.rebalancing.truck_partner import FixedMileage

                report(stage="고정 E0-A 학습일과 가중치 확인")
                partner = FixedMileage.load(
                    request.mileage_partner,
                    region=region.id,
                    purpose=request.purpose,
                    split=identity,
                    days=days,
                    holidays=prepared.holidays,
                    device=device,
                )
            campaigns = {}
            if request.mileage_rule == "C0":
                from ai_backend.rebalancing.evaluation.campaign_comparison import (
                    CampaignComparison,
                )

                report(stage="서울 C0 전년도 거치율 명단 준비")
                campaigns = CampaignComparison(
                    drive, days, prepared.holidays, "estimate"
                ).campaigns
            with (
                archive_batch(),
                (
                    TemporaryDirectory(prefix="rl-t-")
                    if request.model_id
                    else nullcontext()
                ) as tmp,
            ):
                source = None
                if request.model_id:
                    report(stage="T 모델 C와 월별 피처 판본 확인")
                    _, paths = prediction_models(request.models_dir, drive, region.id)
                    if request.model_id not in paths:
                        raise ValueError(
                            "선택한 지역에서 동일한 모델 C를 찾지 못했습니다."
                        )
                    source = truck_model_source(
                        paths[request.model_id],
                        request.model_id,
                        drive,
                        region,
                        days,
                        request.purpose,
                        audit,
                        Path(tmp),
                        label="T 학습일",
                        expected_period_sha256=(
                            saved.spec["model_period_sha256"] if saved else None
                        ),
                    )
                    checkpoint = replace(
                        checkpoint,
                        model_period_sha256=source.metadata["model_period_sha256"],
                    )
                for day in days:
                    if stop.is_set():
                        raise _Paused
                    report(stage=f"{region.label} · {day} 자료와 권역 준비")
                    with measure("prepare_day"):
                        audit.begin(day)
                        with measure("read_files"):
                            forecast = truck_forecast(
                                source,
                                inputs,
                                drive,
                                region.id,
                                day,
                                "training",
                                split=split,
                                history=partner is not None
                                and partner.policy.historical_mileage,
                            )
                            data = audit.load_day(
                                inputs, drive, day, region.directory("cache")
                            )
                        audit.inspect(data, selected=forecast)
                        prepared.add(day, data, forecast)
                    timing.info["day_cache_bytes"] = store.size
                    report(cache_bytes=store.size)

            if partner and partner.layout != store.layout:
                raise ValueError("고정 E0-A와 T의 지점·센터 구성이 다릅니다.")
            before = perf_counter()

            def diagnostic(done, total):
                nonlocal before
                timing.baseline_day(done, perf_counter() - before)
                report(
                    stage=f"B·C 학습일 보상 검산 {done}/{total}",
                    diagnostic_fraction=None,
                    at="",
                )
                if stop.is_set():
                    raise _Paused
                before = perf_counter()

            if stop.is_set():
                raise _Paused
            if saved:
                report(stage="저장된 B·C 검산 기록 확인")
            else:
                # 등록 콜백은 첫 하루가 끝난 뒤에만 온다. 시작은 소요 시간 표본에서 제외한다.
                total = 2 * (
                    len(diagnostic_days(days)) if request.purpose == "main" else 1
                )
                report(stage=f"B·C 학습일 보상 검산 0/{total}")
            with measure("baseline_registration"):
                checkpoint = replace(
                    checkpoint,
                    independent=prepared.register(request, diagnostic, saved),
                )
                timing.info.update(
                    input_sha256=checkpoint.independent["input_sha256"],
                    preflight_sha256=checkpoint.independent["preflight_sha256"],
                )
            timing.publish()
    layout = store.layout
    process = psutil.Process()
    started = None
    limits = None if independent else experiment_limits(request.budget)
    report(stage="입력 판본 대조" if request.completed else "관측 통계 준비")

    def build(day, seed):
        if independent:
            with measure("build_day"):
                if campaigns:
                    engine = prepared.build(
                        day, seed, "C0", comparison_campaign=campaigns[day]
                    )[0]
                else:
                    engine = prepared.engine(day, seed)
                engine.measure = measure
                return engine
        data, forecast = store.get(day)
        return routed_engine(
            data,
            forecast,
            response=CitizenResponse(seed=seed, intercept=request.intercept),
            experiment=request.experiment,
            dispatch=request.dispatch,
            mileage_seed=seed,
            mileage_limits=limits,
        )[0]

    saved_steps = collected = request.completed
    replay = request.completed % 144

    def statistics_report(*, normalization):
        report(normalization=normalization)
        if timing:
            timing.info["normalization"] = normalization

    cache = None
    if saved:
        statistics_report(normalization="체크포인트 통계 복원")
    else:
        cache = request.statistics_cache(drive, statistics_report)
        if request.precompute_only:

            def check_stop():
                if stop.is_set():
                    raise _Paused
                if check_precompute is not None:
                    check_precompute()

            cache = replace(cache, check_stop=check_stop)

    class Monitor(RebalancingEnv):
        calibration_steps = 0

        def _observe(self, engine):
            with measure("observation"):
                return super()._observe(engine)

        # 표준화와 당일 복원도 같은 step을 사용하므로 실제 학습 진도에서 분리한다.
        def reset(self, *, seed=None, options=None):
            self.calibrating = bool(options and "day" in options)
            return super().reset(seed=seed, options=options)

        def after_step(self, city, result):
            nonlocal collected, replay, started
            if not self.calibrating and not replay and started is None:
                started = perf_counter()
            if self.calibrating:
                if request.precompute_only and stop.is_set():
                    raise _Paused
                self.calibration_steps += 1
                stage = "표준화 통계 계산"
            elif replay:
                replay -= 1
                stage = "당일 행동 복원"
            else:
                collected += 1
                updating = (
                    collected == request.steps
                    or collected - saved_steps == settings.rollout_steps
                )
                stage = "정책 갱신·저장" if updating else "행동 수집"
            report(
                stage=stage,
                collected=collected,
                calibration_steps=self.calibration_steps,
                at=city.at.strftime("%Y-%m-%d %H:%M"),
                stations=len(city.active) - city.inactive_reason.count("absent"),
                active=int(city.active.sum()),
                missing=sum(
                    bool(r and r.startswith("missing_")) for r in city.inactive_reason
                ),
                reward=result[1] if collected > saved_steps else None,
                remaining=self.last_monthly_remaining,
                rss_bytes=process.memory_info().rss,
                steps_per_second=(collected - request.completed)
                / max(1e-6, perf_counter() - started)
                if started is not None
                else 0,
            )

    def update(row):
        nonlocal saved_steps
        # 첫 행동 전에는 저장을 미루므로 이번 저장에 여러 갱신이 포함될 수 있다.
        saved_steps = collected
        if timing:
            timing.info["saved_step"] = saved_steps
            timing.publish()
        report(
            saved=saved_steps,
            mean_reward=row.seoul.score(weights=request.experiment.weights) / row.steps,
            loss=row.policy_loss,
        )
        if stop.is_set() and saved_steps < request.steps:
            raise _Paused

    train = {"F": train_joint, "T": train_truck}.get(request.policy, train_mileage)
    original = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        if timing:
            timing.hardware(torch, device, device_label(device))
        with Monitor(
            days,
            layout,
            build,
            space=ActionSpace.MILEAGE
            if request.policy == "E0-A"
            else ActionSpace(request.policy),
            fixed_mileage=partner,
            mileage_rule=request.mileage_rule,
            state_width=state_width_for(
                request.purpose, request.policy, history=request.mileage_history
            ),
            holidays=prepared.holidays if independent else (),
            experiment=request.experiment,
        ) as env:
            train(
                env,
                steps=request.steps,
                seed=request.seed,
                settings=settings,
                on_update=update,
                checkpoint=checkpoint,
                normalization=cache,
                resume=bool(request.completed),
                device=device,
                **({"measure": measure} if timing else {}),
            )
    finally:
        torch.set_num_threads(original)
