"""학습과 독립된 지역별 하루 검증. 저장 시점에 선택한 입력과 정책을 고정한다."""

import gzip
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import ortools

from ..engine import CitizenResponse
from ..engine.mileage import DEFAULT_MONTHLY_BUDGET, experiment_limits
from ..experiment_settings import DEFAULT_EXPERIMENT, Experiment
from ..fieldops.dispatch_checkpoint import (
    dispatch_record,
    evaluation_dispatch,
    recorded_dispatch,
)
from ..fieldops.routing_settings import (
    DEFAULT_DISPATCH,
    DispatchCadence,
    DispatchSettings,
)
from ..policies import ForecastMileage, NoMileage
from ..regions import SEOUL, get_region
from ..version import DEVELOPMENT, check_purpose, code_hash, execution_version
from .day import run_day
from .diagnostics import PolicyDiagnostics
from .dispatch import mock_network
from .holdout import check_unused, record_usage
from .periods import (
    check_baseline_validation,
    check_model_period,
    check_policy_evaluation,
)
from .preflight import Preflight
from .recording import Recorder, publish, root
from .request_samples import RequestIndex, RequestSample
from .scenarios import regional_presets, scenario_engine


@dataclass(frozen=True)
class Settings:
    preset: str
    day: date
    predictor: str
    minutes: int
    seed: int = 42
    intercept: float | None = -1.5
    budget: int = DEFAULT_MONTHLY_BUDGET
    region: str = SEOUL
    experiment: Experiment = DEFAULT_EXPERIMENT
    purpose: str = DEVELOPMENT

    def __post_init__(self):
        check_purpose(self.purpose)
        area = get_region(self.region)
        presets = regional_presets(area)
        if self.preset not in presets or self.predictor not in ("average", "model-c"):
            raise ValueError("기본 시나리오와 예측기를 확인하세요.")
        if area.mileage_only and self.minutes != presets[self.preset][2]:
            raise ValueError("대전은 시나리오별 배차 사용 여부를 유지합니다.")
        if self.minutes not in (0, 5, 10) or self.preset == "F" and self.minutes != 10:
            raise ValueError("공동 정책 F는 저장된 정기 배차 설정이 필요합니다.")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("시드는 0~4,294,967,295 사이의 정수여야 합니다.")
        CitizenResponse(self.seed, self.intercept)
        experiment_limits(self.budget)

    @property
    def preset_config(self):
        return regional_presets(get_region(self.region))[self.preset]

    @property
    def label(self):
        predictor, _, minutes = self.preset_config
        changed = (self.predictor, self.minutes, self.intercept, self.budget) != (
            predictor,
            minutes,
            -1.5,
            DEFAULT_MONTHLY_BUDGET,
        )
        return (
            f"사용자 설정 ({self.preset} 기반)"
            if changed or self.experiment != DEFAULT_EXPERIMENT
            else self.preset
        )


def _policy(drive, settings, checkpoint, *, routing=False):
    kind = settings.preset_config[1]
    if kind in ("none", "rule"):
        date_split = check_baseline_validation(
            drive,
            settings.region,
            settings.day,
            settings.purpose,
            routing_rule=routing and kind == "rule",
        )
        return (NoMileage() if kind == "none" else ForecastMileage()), {
            "kind": kind,
            **({"date_split": date_split} if date_split is not None else {}),
        }
    if not checkpoint:
        raise ValueError(f"저장된 정책 {kind}를 선택하세요.")
    from ..policy_checkpoints import load_recorded_policy

    run_id, step, checksum = checkpoint
    model, record = load_recorded_policy(
        run_id, step=step, region=settings.region, purpose=settings.purpose
    )
    spec = record["spec"]
    if (
        spec.get("experiment", {}).get("lead_minutes", 0)
        != settings.experiment.lead_minutes
    ):
        raise ValueError("정책 학습과 검증의 관측 선행 시간이 다릅니다.")
    if spec["policy"]["policy"] != kind or record["sha256"]["policy.pt"] != checksum:
        raise ValueError("선택한 정책의 종류 또는 저장 판본이 다릅니다.")
    area = get_region(settings.region)
    if (
        spec.get("input_version") != area.input_version
        or spec.get("mapping_version") != area.mapping_version
        or (
            not spec["predictor_version"].startswith("model-c:")
            and spec["predictor_version"] != area.inputs().average_version
        )
    ):
        raise ValueError("학습과 검증의 지역 입력 또는 예측기 판본이 다릅니다.")
    date_split = check_policy_evaluation(
        drive, settings.region, spec, validation_days=(settings.day,)
    )
    dispatch = {}
    if not routing and settings.minutes:
        _, dispatch["training_dispatch"] = evaluation_dispatch(spec)
    return model, {
        **dispatch,
        "kind": kind,
        "execution": spec["execution"],
        "run_id": run_id,
        "steps": step,
        "sha256": checksum,
        "training_days": spec["inputs"]["days"],
        **({"date_split": date_split} if date_split is not None else {}),
        "predictor_version": spec["predictor_version"],
        "code_sha256": spec["code_sha256"],
    }


def validate_day(
    drive: Path,
    settings: Settings,
    model=None,
    checkpoint=None,
    progress=print,
    *,
    routing_trial=None,
    baseline_dispatch: DispatchSettings | None = None,
):
    """model은 목록에서 확인한 (폴더, 모델 식별자), checkpoint는 (ID, 단계, 체크섬)이다."""
    area = get_region(settings.region)
    if baseline_dispatch is not None and (
        routing_trial is not None
        or not settings.minutes
        or settings.preset_config[1] not in ("none", "rule")
    ):
        raise ValueError("규칙 배차 설정은 트럭을 사용하는 기준 정책에만 지정하세요.")
    inputs = area.inputs()
    base = root(area.id)
    base.mkdir(parents=True, exist_ok=True)
    key = uuid4().hex
    day = settings.day
    with (
        TemporaryDirectory(dir=base, prefix=".pending-") as tmp,
        Preflight(
            area,
            [day],
            "validation",
            settings.purpose,
            key,
            lead_minutes=settings.experiment.lead_minutes,
        ) as audit,
    ):
        audit.begin(day)
        check_unused([day], area.id)
        progress("정책과 수요 예측 자료 확인")
        policy, version = _policy(
            drive, settings, checkpoint, routing=routing_trial is not None
        )
        dispatch = None
        minutes = settings.minutes
        label = settings.label
        if minutes and routing_trial is None:
            dispatch = (
                recorded_dispatch(version["training_dispatch"])
                if "training_dispatch" in version
                else baseline_dispatch or DEFAULT_DISPATCH
            )
            if minutes == 5 and dispatch.cadence != DispatchCadence.R1:
                raise ValueError("5분 중간 점검은 R1에서만 가능합니다.")
            if minutes == 10:
                minutes = dispatch.cadence.minutes
            if dispatch != DEFAULT_DISPATCH:
                label = f"사용자 설정 ({settings.preset} 기반)"
        trained = version.get("predictor_version", "")
        if (
            trained
            and not trained.startswith("model-c:")
            and settings.predictor != "average"
        ):
            raise ValueError("정책 학습에 사용한 동일한 과거 평균 예측기를 선택하세요.")
        if trained.startswith("model-c:") and (
            settings.predictor != "model-c"
            or not model
            or trained != f"model-c:{model[1]}"
        ):
            raise ValueError("정책 학습에 사용한 동일한 모델 C를 선택하세요.")
        audit.policy(version.get("training_days", ()), [settings.seed])
        if settings.predictor == "average":
            record_usage([day], "validation", area.id)
            predictor = inputs.load_average(drive, day)
            forecast = {
                "version": inputs.average_version,
                "sha256": predictor.profiles_sha256,
            }
        else:
            if not model:
                raise ValueError("120분 모델 C를 선택하세요.")
            from .input_versions import check_feature_periods
            from .supervised import ModelCSource

            source = ModelCSource(
                model[0],
                inputs.datasets(drive),
                Path(tmp),
                (day,),
                region=area.id,
                lead_minutes=audit.lead_minutes,
                dynamic=True,
                drive=drive,
            )
            if source.metadata["model"] != model[1]:
                raise ValueError("모델 판본이 바뀌었습니다. 목록을 새로고침하세요.")
            audit.model(source.metadata, day, "정책 검증")
            if "training_days" in version:
                check_model_period(
                    source.metadata,
                    date.fromisoformat(min(version["training_days"])),
                    "정책 학습",
                    lead_minutes=audit.lead_minutes,
                )
            check_feature_periods(source, [day], settings.purpose, label="검증일")
            predictor = source(day, usage="validation")
            forecast = predictor.metadata
        progress(f"{area.label} 전체 재고와 운행 이력 준비")
        data = audit.load_day(inputs, drive, day, area.directory("cache"))
        inspection = audit.inspect(data, selected=predictor)
        network = mock_network(data.initial, data.locations, area.centers)
        data = replace(data, initial=network)
        engine, fleet = scenario_engine(
            data,
            predictor,
            policy,
            settings.minutes,
            CitizenResponse(settings.seed, settings.intercept),
            experiment_limits(settings.budget),
            settings.experiment,
            dispatch=dispatch,
            routing_override=routing_trial.settings
            if routing_trial is not None
            else None,
        )
        meta = {
            **asdict(settings),
            "day": day.isoformat(),
            "id": key,
            "scenario": label,
            "minutes": minutes,
            "created": datetime.now(timezone(timedelta(hours=9))).isoformat(
                timespec="seconds"
            ),
            "local_only": True,
            "phase": "validation",
            "schema": 2,
            "execution": execution_version(
                area.id,
                settings.purpose,
                f"model-c:{forecast['model']}"
                if "model" in forecast
                else forecast["version"],
                version["kind"],
            ),
            "policy": version,
            "forecast": forecast,
            "code_sha256": code_hash(),
            "ortools": ortools.__version__,
            "inputs": data.summary(),
            "preflight": inspection,
            "input_version": area.input_version,
            "assumptions": area.assumptions,
            "mapping_version": area.mapping_version,
            "signature": engine.input_signature(),
        }
        if routing_trial is not None:
            # 배차 실험은 같은 검증 가드를 통과하지만 표준 정책 평가·재생 목록에 게시하지 않는다.
            return routing_trial.run(meta, data, engine, fleet, settings, progress)
        if dispatch is not None:
            meta["dispatch"] = dispatch_record(
                {day.isoformat(): meta["signature"]}, dispatch
            )
            if (
                "training_dispatch" in version
                and meta["dispatch"] != version["training_dispatch"]
            ):
                raise ValueError(
                    "학습과 검증의 실제 배차 조건이 다릅니다. 차량 속도와 대당 상하차 시간을 확인하세요."
                )
        stage = Path(tmp) / "recording"
        stage.mkdir()
        with gzip.open(
            stage / "timeline.jsonl.gz", "wt", encoding="utf-8", compresslevel=2
        ) as stream:
            recorder = Recorder(stream, data, fleet)
            diagnostics = PolicyDiagnostics()
            requests = RequestSample(RequestIndex(data))

            def collect(step):
                requests.collect(step)
                diagnostics.collect(step)
                recorder(step)

            progress(f"{area.label} 전역 검증 0/144")
            report = run_day(
                engine,
                mock=False,
                include_stations=True,
                on_step=collect,
                weights=settings.experiment.weights,
                progress=lambda n: progress(f"{area.label} 전역 검증 {n}/144"),
            )
        report["requests"] = requests.summary(report)
        report["policy_diagnostics"] = diagnostics.report()
        report["scenario"] = label
        if fleet:
            report["dispatch_rounds"] = dict(fleet.dispatch_rounds)
        report["shifts"] = fleet.shift_report() if fleet else None
        report["issues"] = {
            k: v for k, v in data.issues.items() if k != "missing_center"
        }
        report["issues"]["missing_center"] = [
            s.station_no for s in network.stations if s.center_id is None
        ]
        meta["inputs"]["issues"]["missing_center"] = len(
            report["issues"]["missing_center"]
        )
        meters = fleet.metrics["distance_m"] if fleet else 0
        if (
            report["balance_error"]
            or round(report["reward"]["seoul"]["distance_km"] * 1000) != meters
        ):
            raise RuntimeError("하루 자전거 수량 또는 차량 거리 불일치")
        publish(stage, meta, report)
        audit.published = True
    return key
