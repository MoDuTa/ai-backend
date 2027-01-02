"""지역별 강화학습 탭의 로컬 실행 목록. 모델 텐서나 학습 의존성을 읽지 않는다."""

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from hashlib import sha256
from pathlib import Path

from ai_backend.features.data_versions import checksum
from ai_backend.rebalancing.date_split import check_split_version
from ai_backend.rebalancing.engine import CitizenResponse
from ai_backend.rebalancing.engine.mileage import (
    DEFAULT_MONTHLY_BUDGET,
    experiment_limits,
)
from ai_backend.rebalancing.experiment_settings import (
    DEFAULT_EXPERIMENT,
    TRUCK_EXPERIMENT,
    Experiment,
)
from ai_backend.rebalancing.fieldops.dispatch_checkpoint import saved_dispatch
from ai_backend.rebalancing.fieldops.routing_settings import (
    DEFAULT_DISPATCH,
    TASHU_DISPATCH,
    DispatchSettings,
)
from ai_backend.rebalancing.normalization_cache import NormalizationCache
from ai_backend.rebalancing.regions import SEOUL, get_region
from ai_backend.rebalancing.training_device import DEVICES
from ai_backend.rebalancing.truck_partner import (
    MileageReference,
    rule_name,
    truck_rules,
)
from ai_backend.rebalancing.version import DEVELOPMENT, check_checkpoint, check_purpose


@dataclass(frozen=True)
class RunRequest:
    run_id: str
    policy: str
    first: date
    last: date
    seed: int
    steps: int
    completed: int = 0
    region: str = SEOUL
    budget: int | None = DEFAULT_MONTHLY_BUDGET
    model_id: str | None = None
    models_dir: Path = Path("data/models")
    intercept: float | None = -1.5
    experiment: Experiment = DEFAULT_EXPERIMENT
    device: str = "auto"
    purpose: str = DEVELOPMENT
    split_version: str = "v001"
    selected_days: tuple[date, ...] | None = None
    split_id: str | None = None
    mileage_partner: MileageReference | None = None
    mileage_rule: str = "C1"
    dispatch: DispatchSettings | None = None
    precompute_only: bool = False
    share_statistics: bool = False
    mileage_history: bool = False
    seoul_balanced_t: bool = False
    parallel_envs: int = 1
    amp_bf16: bool = False

    def __post_init__(self):
        if type(self.amp_bf16) is not bool or (
            self.amp_bf16 and (self.device == "cpu" or self.precompute_only)
        ):
            raise ValueError("BF16 혼합 정밀도는 학습 장치 GPU에서 선택하세요.")
        if type(self.parallel_envs) is not int or self.parallel_envs not in (1, 2):
            raise ValueError("병렬 학습 환경은 1개 또는 2개입니다.")
        if self.parallel_envs == 2 and (
            self.policy not in ("E0-A", "T")
            or self.mileage_partner
            or self.precompute_only
            or self.model_id
            or self.steps % 288
            or len(self.days) < 2
        ):
            raise ValueError(
                "병렬 환경은 과거 평균 E0-A 또는 규칙 지급 T, 2일 이상, 288단계 배수가 필요합니다."
            )
        if self.completed and (self.precompute_only or self.share_statistics):
            raise ValueError("재개 시에는 체크포인트의 통계를 사용합니다.")
        if type(self.seoul_balanced_t) is not bool or (
            self.seoul_balanced_t and (self.policy != "T" or self.region != SEOUL)
        ):
            raise ValueError("균등 분배는 서울 T 전용입니다.")
        check_purpose(self.purpose)
        if type(self.mileage_history) is not bool or (
            self.mileage_history and (self.policy != "E0-A" or self.region != SEOUL)
        ):
            raise ValueError("과거 평균 28열은 서울 E0-A 전용입니다.")
        check_split_version(self.split_version)
        if (
            self.region == "daejeon"
            and self.split_version != "v001"
            and self.policy not in ("E0-A", "T")
        ):
            raise ValueError("대전 신규 날짜표는 E0-A·T 전용입니다.")
        operating = self.region == "daejeon" and self.split_version != "v001"
        if operating and self.model_id is not None:
            raise ValueError("대전 01시 운영일은 과거 평균 B v2를 사용하세요.")
        if self.dispatch is None:
            object.__setattr__(
                self, "dispatch", TASHU_DISPATCH if operating else DEFAULT_DISPATCH
            )
        if (
            operating
            and isinstance(self.dispatch, DispatchSettings)
            and self.dispatch.routing_preset != "T08"
        ):
            raise ValueError("대전 운영일 학습은 T08 고정 분할을 사용하세요.")
        if self.split_id is not None and not re.fullmatch(
            r"[0-9a-f]{64}", self.split_id
        ):
            raise ValueError("날짜표 내용 식별자를 확인하세요.")
        if self.device not in DEVICES:
            raise ValueError("학습 장치를 확인하세요.")
        if (
            not isinstance(self.dispatch, DispatchSettings)
            or self.dispatch.routing_override is not None
        ):
            raise ValueError(
                "학습 화면에서 지원하는 배차 알고리즘과 주기를 선택하세요."
            )
        area = get_region(self.region)
        area.run_path(self.run_id)
        if self.mileage_rule not in truck_rules(self.region) or (
            self.mileage_rule != "C1"
            and (self.policy != "T" or self.mileage_partner is not None)
        ):
            raise ValueError(
                "선택한 지역·학습 정책에서 지원하지 않는 T 마일리지 규칙입니다."
            )
        if self.mileage_partner is not None:
            if operating:
                raise ValueError("대전 운영일 T 학습은 규칙 지급 C만 지원합니다.")
            if self.policy != "T" or not isinstance(
                self.mileage_partner, MileageReference
            ):
                raise ValueError("고정 E0-A는 T에서만 선택할 수 있습니다.")
            area.run_path(self.mileage_partner.run_id)
        if area.mileage_only and self.policy not in ("E", "E0-A", "T"):
            raise ValueError(
                f"{area.label}은 마일리지 정책 E와 독립형 E0-A·T를 지원합니다."
            )
        if self.policy in ("E0-A", "T"):
            baseline = TRUCK_EXPERIMENT if self.policy == "T" else DEFAULT_EXPERIMENT
            if (
                (self.policy == "E0-A" and self.model_id is not None)
                or self.intercept != -1.5
                or self.experiment.lead_minutes != 2
                or self.experiment.weights != baseline.weights
                or self.experiment.trucks_per_center != 1
            ):
                raise ValueError(
                    f"{self.policy}의 2분 마감·R2·기준 보상·차량·예측기 설정을 확인하세요."
                )
            object.__setattr__(self, "budget", None if self.policy == "E0-A" else 0)
        else:
            experiment_limits(self.budget)
        CitizenResponse(self.seed, self.intercept)
        if self.model_id is not None and not re.fullmatch(
            r"model-[0-9a-f]{64}", self.model_id
        ):
            raise ValueError("120분 모델 C의 식별자를 확인하세요.")
        if (
            self.policy not in ("E", "F", "E0-A", "T")
            or type(self.first) is not date
            or type(self.last) is not date
            or self.first > self.last
        ):
            raise ValueError("모델과 학습 날짜 순서를 확인하세요.")
        if self.selected_days is not None:
            days = tuple(self.selected_days)
            if (
                not days
                or any(
                    type(day) is not date or not self.first <= day <= self.last
                    for day in days
                )
                or len(set(days)) != len(days)
            ):
                raise ValueError("선택한 학습일의 범위와 중복 여부를 확인하세요.")
            object.__setattr__(self, "selected_days", tuple(sorted(days)))
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("시드는 0~4,294,967,295 사이의 정수로 입력하세요.")
        if type(self.steps) is not int or self.steps <= self.completed:
            raise ValueError(
                f"누적 목표는 {self.completed:,}단계보다 큰 정수여야 합니다."
            )

    @property
    def shared_statistics_allowed(self):
        # 모델 C의 지역별 입력과 로컬 전용 고정 정책은 공유 범위를 보장할 수 없다.
        return self.model_id is None and self.mileage_partner is None

    def statistics_cache(self, drive: Path, report) -> NormalizationCache:
        # 화면에서 알 수 있는 설정으로 후보만 좁힌다. 실제 판정은 준비된 일별 입력으로 한다.
        selection = {
            "region": self.region,
            "policy": self.policy,
            "purpose": self.purpose,
            "days": [d.isoformat() for d in self.days],
            "split": self.split_version,
            "seed": self.seed,
            "model": self.model_id,
            **(
                {"mileage_rule": self.mileage_rule} if self.mileage_rule != "C1" else {}
            ),
            "partner": self.mileage_partner.metadata()
            if self.mileage_partner
            else None,
            "experiment": asdict(self.experiment),
            "intercept": self.intercept,
            "budget": self.budget,
            "dispatch": asdict(self.dispatch),
        }
        if self.region == "daejeon" and self.split_version != "v001":
            selection["split_id"] = self.split_id
        if self.mileage_history:
            selection["mileage_history"] = True
        key = sha256(json.dumps(selection, sort_keys=True).encode()).hexdigest()
        return NormalizationCache(
            get_region(self.region).directory("cache") / "normalization" / self.policy,
            # 설정한 Drive 루트만 해석하고 하위 경로의 링크는 캐시에서 검사한다.
            Path(drive).resolve()
            / "experiments"
            / "reinforcement"
            / self.region
            / "normalization"
            / self.policy
            if self.shared_statistics_allowed
            else None,
            key,
            self.share_statistics,
            self.precompute_only,
            report,
        )

    @property
    def days(self):
        if self.selected_days is not None:
            return self.selected_days
        return tuple(
            self.first + timedelta(days=i)
            for i in range((self.last - self.first).days + 1)
        )


@dataclass(frozen=True)
class SavedRun:
    run_id: str
    steps: int
    spec: dict
    updates: list[dict]
    checksum: str
    modified: float
    device_label: str = "CPU"
    manifest_sha256: str = field(default="", compare=False, kw_only=True)

    @property
    def policy(self):
        return self.spec["policy"]["policy"]

    @property
    def days(self):
        return sorted(self.spec["inputs"]["days"])

    @property
    def budget(self) -> int | None:
        days = self.spec["inputs"]["days"]
        if not isinstance(days, dict):
            raise TypeError("날짜별 입력 명세가 없습니다.")
        if self.policy == "E0-A":
            return None
        if self.policy == "T":
            return 0
        limits = {day["limits"].get("city_monthly") for day in days.values()}
        if len(limits) != 1:
            raise ValueError("날짜별 도시 월 예산이 서로 다릅니다.")
        return limits.pop()

    @property
    def has_date_split(self) -> bool:
        split = self.spec.get("date_split")
        return (
            isinstance(split, dict)
            and isinstance(split.get("version"), str)
            and isinstance(split.get("split_id"), str)
            and bool(re.fullmatch(r"[0-9a-f]{64}", split["split_id"]))
        )

    @property
    def budget_label(self) -> str:
        if self.policy == "E0-A":
            return "학습 · 지자체 예산 제한 없음 · 개인 한도 적용"
        if self.policy == "T":
            if self.spec.get("mileage_partner") == {"policy": "C0"}:
                return "서울 C0 · 별도 적립 한도 · 지자체 월 예산 미적용"
            return "월 예산표 · " + ", ".join(
                f"{m} {a:,}P"
                for m, a in sorted(
                    {
                        (d[:7], row["limits"]["city_monthly"])
                        for d, row in self.spec["inputs"]["days"].items()
                    }
                )
            )
        budget = self.budget
        return (
            f"월 예산 {budget:,}P"
            if budget is not None
            else "월 예산 미설정 · 이전 학습"
        )

    @property
    def experiment(self):
        return Experiment(**self.spec.get("experiment", {}))

    @property
    def intercept(self):
        return self.spec["inputs"]["days"][self.days[0]].get("citizen_intercept", -1.5)

    @property
    def dispatch(self) -> DispatchSettings:
        days = self.spec["inputs"]["days"]
        if (
            self.policy not in ("E0-A", "T")
            and days
            and all(day.get("routes") is None for day in days.values())
        ):
            return DEFAULT_DISPATCH
        choice = saved_dispatch(self.spec)
        if choice is None or choice.routing_override is not None:
            raise ValueError("학습 화면에서 복원할 수 있는 배차 프리셋이 없습니다.")
        return choice

    def request(
        self, target: int, *, models_dir=Path("data/models"), device="auto"
    ) -> RunRequest:
        budget = self.budget
        if budget is None and self.policy != "E0-A":
            raise ValueError(
                "도시 예산 없이 학습한 이전 기록입니다. 새 학습을 시작하세요."
            )
        if not self.has_date_split:
            raise TypeError("날짜표 판본이 없는 이전 기록입니다. 새 학습을 시작하세요.")
        split = self.spec["date_split"]
        if self.spec["inputs"]["max_steps"] != 144:
            raise ValueError(
                "하루 144단계로 저장한 실행만 화면에서 재개할 수 있습니다."
            )
        days = tuple(date.fromisoformat(day) for day in self.days)
        return RunRequest(
            self.run_id,
            self.policy,
            days[0],
            days[-1],
            self.spec["seed"],
            target,
            self.steps,
            self.spec.get("region", SEOUL),
            budget,
            self.spec["predictor_version"].removeprefix("model-c:")
            if self.spec["predictor_version"].startswith("model-c:")
            else None,
            models_dir,
            self.intercept,
            self.experiment,
            device=device,
            purpose=self.spec["purpose"],
            split_version=split.get("version"),
            selected_days=days,
            split_id=split.get("split_id"),
            dispatch=self.dispatch,
            seoul_balanced_t=self.spec.get("ppo", {}).get("seoul_balanced_t", False),
            parallel_envs=self.spec.get("ppo", {}).get("parallel_envs", 1),
            amp_bf16=self.spec.get("ppo", {}).get("amp_bf16", False),
            mileage_history=self.policy == "E0-A"
            and self.spec["policy"].get("version") == 8,
            mileage_rule=rule_name(self.spec["mileage_partner"])
            if self.policy == "T"
            else "C1",
            mileage_partner=MileageReference.parse(self.spec["mileage_partner"])
            if self.policy == "T"
            else None,
        )

    def reward(self, update):
        # 모델을 만들 당시의 가중치를 사용한다. 표시 단위는 전역 10분당 평균이다.
        return (
            -sum(
                update["seoul"][key] * weight
                for key, weight in self.spec["rewards"].items()
            )
            / update["steps"]
        )


def checkpoint_steps(folder: Path, *, region: str = SEOUL) -> list[int]:
    if folder != get_region(region).run_path(folder.name):
        raise ValueError("잘못된 실행 경로")
    return sorted(
        (
            int(p.name[5:])
            for p in folder.iterdir()
            if re.fullmatch(r"step-[0-9]{9,}", p.name)
        ),
        reverse=True,
    )


def read_latest(folder: Path, *, region: str = SEOUL) -> SavedRun | None:
    """미완성 임시 폴더를 제외한다. 손상된 최신 단계를 이전 것으로 대체하지 않는다."""
    steps = checkpoint_steps(folder, region=region)
    if not steps:
        return None
    return read_step(folder, steps[0], region=region)


def read_step(
    folder: Path, steps: int, *, region: str, verify_policy: bool = False
) -> SavedRun:
    """지정 단계의 기록을 읽고, 검증 요청 시 가중치 파일도 대조한다."""
    if (
        folder != get_region(region).run_path(folder.name)
        or type(steps) is not int
        or steps <= 0
    ):
        raise ValueError("잘못된 실행 경로 또는 단계")
    path = folder / f"step-{steps:09d}"
    manifest = path / "manifest.json"
    marker = path / "COMPLETE"
    policy = path / "policy.pt"
    for file in (manifest, marker, policy, path / "resume.pt"):
        if file.resolve() != file or not file.is_file():
            raise ValueError("저장 파일 누락 또는 경로 오류")
    data = manifest.read_bytes()
    manifest_digest = sha256(data).hexdigest()
    if manifest_digest != marker.read_text(encoding="ascii"):
        raise ValueError("명세 체크섬 불일치")
    record = json.loads(data)
    check_checkpoint(record, region)
    if (
        record["local_only"] is not True
        or record["run_id"] != folder.name
        or record["steps"] != steps
    ):
        raise ValueError("실행 기록 불일치")
    policy_checksum = record["sha256"]["policy.pt"]
    if verify_policy and checksum(policy) != policy_checksum:
        raise ValueError("체크포인트 체크섬 불일치: policy.pt")
    saved = SavedRun(
        folder.name,
        steps,
        record["spec"],
        record["updates"],
        policy_checksum,
        manifest.stat().st_mtime,
        device_label=record.get("device_label", "CPU"),
        manifest_sha256=manifest_digest,
    )
    if saved.policy not in ("E", "F", "E0-A", "T") or not saved.days:
        raise ValueError("지원하지 않는 정책 또는 학습 날짜")
    if saved.budget is not None:
        experiment_limits(saved.budget)
    return saved


def prediction_models(models_dir, drive, region):
    from ai_backend.training.model_catalog import list_model_runs, model_labels

    from .rl_compatibility import saved_model

    rows, _ = list_model_runs(models_dir, drive, region=region)
    rows = [row for row in rows if saved_model(row).compatible]
    return model_labels(rows), {r.identity: r.folder for r in rows}


def list_runs(region: str = SEOUL) -> tuple[list[SavedRun], list[str]]:
    root = get_region(region).directory("runs")
    if not root.exists():
        return [], []
    runs, errors = [], []
    for path in root.iterdir():
        if not path.is_dir() or path.name.startswith("."):
            continue
        try:
            if saved := read_latest(path, region=region):
                runs.append(saved)
        except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
            errors.append(f"{path.name} · {exc}")
    return sorted(runs, key=lambda r: r.modified, reverse=True), errors
