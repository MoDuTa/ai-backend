"""E/F 학습의 로컬 체크포인트. 완성된 갱신 단위로만 읽고 쓴다."""

import io
import json
import re
from dataclasses import asdict, dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ai_backend.core.settings import drive_root
from ai_backend.features.publish_directory import publish_directory

from .date_split import DateSplit, check_resume_dates
from .date_split_sharing import verify_registered_split
from .fieldops.dispatch_checkpoint import dispatch_record
from .fieldops.routing_settings import DispatchSettings
from .gym_env import DATE_SAMPLING, RebalancingEnv, policy_spec
from .joint_policy import ActionSpace
from .mileage_model import JointModel, MileageModel, StationPolicy, TruckModel
from .normalization_cache import numeric_statistics
from .observations import SlotLayout
from .regions import SEOUL, get_region
from .resume_compatibility import normalize_resume_code
from .training_device import device_label, resolve_device
from .version import (
    CHECKPOINT_SCHEMA,
    DEVELOPMENT,
    check_checkpoint,
    check_purpose,
    execution_version,
    state_width_for,
)
from .version import code_hash as _code_hash


def _latest(root: Path) -> int:
    if not root.exists():
        return 0
    return max(
        (
            int(p.name[5:])
            for p in root.iterdir()
            if re.fullmatch(r"step-[0-9]{9,}", p.name)
        ),
        default=0,
    )


def _stats(model: StationPolicy) -> dict:
    return {
        name: value.tolist() for name, value in model.normalization_buffers().items()
    }


def _observation(env: RebalancingEnv) -> str:
    h = sha256(env.current.joined().tobytes())
    h.update(env.current.center_index.tobytes())
    h.update(env.current.city_stats.tobytes())
    h.update(env.action_masks().tobytes())
    return h.hexdigest()


def _check_progress(spec, steps, prefix, env, schedule):
    env.check_policy(spec["policy"])
    days = tuple(sorted(spec["inputs"]["days"]))
    if (
        not isinstance(schedule, dict)
        or schedule.get("position")
        != ((steps // 144 - 1) % len(days) + 1 if steps >= 144 else 0)
        or days != tuple(map(str, env.days))
        or len(prefix) != steps % spec["inputs"]["max_steps"]
        or (
            len(prefix)
            and tuple(np.shape(prefix)) != (len(prefix), len(env.layout.station_ids))
        )
    ):
        raise ValueError("대전 재개 학습일·단계·행동 수가 일치하지 않습니다.")


def _verified(path: Path, expected: str) -> bytes:
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"체크포인트 파일 경로 오류: {path.name}")
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"체크포인트 체크섬 불일치: {path.name}")
    return data


def _read(
    root: Path, step: int | None, *, resume: bool, region: str, purpose: str
) -> tuple[dict, dict, dict]:
    if step is None:
        step = _latest(root)
    if type(step) is not int or step <= 0:
        raise ValueError("저장된 학습 단계가 없습니다.")
    folder = root / f"step-{step:09d}"
    marker = folder / "COMPLETE"
    if marker.resolve() != marker or not marker.is_file():
        raise ValueError("완료된 체크포인트가 아닙니다.")
    manifest = json.loads(
        _verified(folder / "manifest.json", marker.read_text(encoding="ascii"))
    )
    check_purpose(purpose)
    check_checkpoint(manifest, region, purpose)
    if (
        manifest["local_only"] is not True
        or manifest["run_id"] != root.name
        or manifest["steps"] != step
    ):
        raise ValueError("체크포인트의 실행 ID 또는 학습 기록이 올바르지 않습니다.")

    def load(name):
        data = _verified(folder / name, manifest["sha256"][name])
        return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)

    return manifest, load("policy.pt"), load("resume.pt") if resume else {}


def _restore_policy(model: StationPolicy, manifest: dict, state: dict) -> None:
    tashu = bool(manifest["spec"]["execution"].get("calendar"))
    if tashu:
        from .normalization_cache import coverage_notes

    # strict=True도 dtype을 자동 변환한다. 모델에 쓰기 전에 CPU로 읽은 원본을 대조한다.
    expected = model.state_dict()
    if (
        not isinstance(state, dict)
        or state.keys() != expected.keys()
        or any(
            not isinstance(tensor, torch.Tensor)
            or tensor.dtype != expected[key].dtype
            or tensor.shape != expected[key].shape
            or tensor.layout != torch.strided
            or tensor.device.type != "cpu"
            for key, tensor in state.items()
        )
    ):
        raise ValueError("정책 텐서의 항목·자료형·크기 또는 저장 형식이 다릅니다.")
    model.load_state_dict(state, strict=True)
    model.check_training_coverage(tashu=tashu)
    if tashu and manifest.get("optional_missing") != coverage_notes(model):
        raise ValueError("대전 정규화 선택 열 근거가 다릅니다.")
    if (
        (model.scale <= 0).any()
        or (model.valid_count < 0).any()
        or (model.city_scale <= 0).any()
        or (model.city_count < 0).any()
        or model.reward_scale < 1
        or not numeric_statistics(manifest.get("normalization"))
        or manifest["normalization"] != _stats(model)
        or not all(torch.isfinite(value).all() for value in model.state_dict().values())
    ):
        raise ValueError("정책의 표준화 통계 또는 가중치가 잘못되었습니다.")


def load_policy(
    run_id: str,
    *,
    step: int | None = None,
    env: RebalancingEnv | None = None,
    region: str = SEOUL,
    device: str = "cpu",
    purpose: str = DEVELOPMENT,
) -> StationPolicy:
    """평가 날짜는 달라도 된다. 재개용 Adam과 난수 상태는 읽지 않는다."""
    return load_recorded_policy(
        run_id, step=step, env=env, region=region, device=device, purpose=purpose
    )[0]


def load_recorded_policy(
    run_id: str,
    *,
    step: int | None = None,
    env: RebalancingEnv | None = None,
    region: str = SEOUL,
    device: str = "cpu",
    purpose: str = DEVELOPMENT,
) -> tuple[StationPolicy, dict]:
    """실험 도중 최신 단계가 바뀌어도 실제로 읽은 정책과 같은 명세를 반환한다."""
    manifest, state, _ = _read(
        get_region(region).run_path(run_id),
        step,
        resume=False,
        region=region,
        purpose=purpose,
    )
    spec = manifest["spec"]
    policy = spec["policy"]
    if env is not None:
        env.check_policy(policy)
    layout = SlotLayout(tuple(policy["station_ids"]), tuple(policy["center_ids"]))
    kind = policy["policy"]
    space = ActionSpace.MILEAGE if kind == "E0-A" else ActionSpace(kind)
    width = state_width_for(
        spec["purpose"], kind, history=policy["version"] == 8 and kind == "E0-A"
    )
    if policy_spec(layout, space, width) != policy:
        raise ValueError("저장된 관측 열 또는 행동 형식이 현재 정책과 다릅니다.")
    model_type = {m.space: m for m in (MileageModel, JointModel, TruckModel)}[space]
    with torch.random.fork_rng(devices=[]):
        model = model_type(
            layout, [date.fromisoformat(d) for d in spec["holidays"]], state_width=width
        )
    _restore_policy(model, manifest, state)
    return model.to(resolve_device(device)).eval(), manifest


@dataclass(frozen=True)
class CheckpointRun:
    run_id: str
    input_version: str
    predictor_version: str
    mapping_version: str
    region: str = SEOUL
    purpose: str = DEVELOPMENT
    date_split: DateSplit | None = None
    drive: Path | None = None
    independent: dict | None = None
    dispatch: DispatchSettings | None = None
    model_period_sha256: str | None = None

    def __post_init__(self):
        check_purpose(self.purpose)
        get_region(self.region).run_path(self.run_id)
        versions = (self.input_version, self.predictor_version, self.mapping_version)
        if not all(isinstance(v, str) and v.strip() for v in versions):
            raise ValueError("입력·예측기·센터 매핑 판본이 필요합니다.")
        if self.date_split is not None and self.date_split.region != self.region:
            raise ValueError("학습 지역과 날짜표 지역이 다릅니다.")

    def prepare(self, env: RebalancingEnv, settings, seed: int, resume: bool) -> dict:
        if not resume and _latest(get_region(self.region).run_path(self.run_id)):
            raise FileExistsError("기존 실행입니다. 재개하거나 새 ID를 사용하세요.")
        kind = env.policy_spec()["policy"]
        history = kind == "E0-A" and env.policy_spec()["version"] == 8
        if env.state_width != state_width_for(self.purpose, kind, history=history):
            raise ValueError(
                "체크포인트 용도와 관측 열이 다릅니다. E0-A는 24열 또는 서울 실험 28열, T는 57열, E/F 개발은 56열, 본 학습은 77열입니다."
            )
        assumptions = get_region(self.region).assumptions
        # 화면에서 고른 날짜표도 학습 준비 중에 공유본이 바뀔 수 있다.
        drive = drive_root(self.drive)
        if drive is None:
            raise ValueError(
                "공유 날짜표 확인을 위해 drive 또는 MODUTA_DRIVE_ROOT를 지정하세요."
            )
        if self.date_split is None:
            split = verify_registered_split(drive, self.region)
        else:
            split = verify_registered_split(drive, self.region, self.date_split.version)
            if split != self.date_split:
                raise ValueError("선택한 날짜표와 공유 날짜표의 내용이 다릅니다.")
        split.require_training_days(env.days)
        if split.calendar:
            from .date_split import DateRole
            from .evaluation.periods import check_operating_dates

            check_operating_dates(split, env.days, DateRole.TRAIN)
        spec = {
            "run_id": self.run_id,
            "input_version": self.input_version,
            "predictor_version": self.predictor_version,
            **(
                {"model_period_sha256": self.model_period_sha256}
                if self.model_period_sha256 is not None
                else {}
            ),
            "mapping_version": self.mapping_version,
            "region": self.region,
            "purpose": self.purpose,
            "date_split": split.identity(),
            "execution": execution_version(
                self.region,
                self.purpose,
                self.predictor_version,
                kind,
                history=history,
                split=split.identity(),
            ),
            **({"assumptions": assumptions} if assumptions else {}),
            "code_sha256": _code_hash(),
            "training_sha256": _code_hash(training_only=True),
            "torch": str(torch.__version__),
            "threads": torch.get_num_threads(),
            "seed": seed,
            "date_sampling": DATE_SAMPLING,
            "ppo": asdict(settings),
            "policy": env.policy_spec(),
            "rewards": env.experiment.weights,
            "experiment": asdict(env.experiment),
            "holidays": sorted(d.isoformat() for d in env.holidays),
            "inputs": env.training_inputs(),
        }
        if not spec["ppo"].get("seoul_balanced_t"):
            spec["ppo"].pop("seoul_balanced_t", None)
        if spec["ppo"]["parallel_envs"] == 1:
            del spec["ppo"]["parallel_envs"]
        if not spec["ppo"]["amp_bf16"]:
            del spec["ppo"]["amp_bf16"]
        spec["dispatch"] = dispatch_record(spec["inputs"]["days"], self.dispatch)
        if kind in ("E0-A", "T"):
            spec["independent"] = self.independent or {}
            spec["mapping_version"] = spec["execution"]["dispatch"]
            if split.calendar:
                from .regions import TASHU_ASSUMPTIONS

                spec["assumptions"] = TASHU_ASSUMPTIONS
        if kind == "T":
            spec["mileage_partner"] = (
                env.fixed_mileage.reference.metadata()
                if env.fixed_mileage
                else {"policy": "C" if env.mileage_rule == "C1" else env.mileage_rule}
            )
        check_checkpoint(
            {"schema": CHECKPOINT_SCHEMA, "spec": spec}, self.region, self.purpose
        )
        return spec

    def save(self, spec, env, model, optimizer, rng, prefix, reports):
        root = get_region(self.region).run_path(self.run_id)
        root.mkdir(parents=True, exist_ok=True)
        steps = sum(r.steps for r in reports)
        # 하루 경계에서는 다음 날짜를 선택하고, 진행 중이면 기존 날짜와 행동을 재현한다.
        manifest = {
            "schema": CHECKPOINT_SCHEMA,
            "local_only": True,
            "run_id": self.run_id,
            "steps": steps,
            "spec": spec,
            "device": model.mean.device.type,
            "device_label": device_label(model.mean.device.type),
            "normalization": _stats(model),
            "updates": [
                {
                    k: v
                    for k, v in asdict(r).items()
                    if k != "seoul_ppo" or v is not None
                }
                for r in reports
            ],
            "date_schedule": env.episode_schedule if prefix else env.date_schedule(),
            "observation_sha256": _observation(env) if prefix else None,
        }
        if spec["execution"].get("calendar"):
            from .normalization_cache import coverage_notes

            model.check_training_coverage(tashu=True)
            _check_progress(spec, steps, prefix, env, manifest["date_schedule"])
            manifest["optional_missing"] = coverage_notes(model)
            manifest["replay_proof"] = env.replay_proof() if prefix else None
            if prefix and manifest["replay_proof"]["position"] != len(prefix):
                raise ValueError("재생할 행동 수가 진행 단계와 다릅니다.")
        with TemporaryDirectory(dir=root, prefix=".pending-") as tmp:
            stage = Path(tmp) / "checkpoint"
            stage.mkdir()
            torch.save(model.state_dict(), stage / "policy.pt")
            torch.save(
                {
                    "optimizer": optimizer.state_dict(),
                    "rng": rng.get_state(),
                    "actions": torch.from_numpy(np.asarray(prefix, dtype=np.uint8)),
                    "dispatch": env.dispatch_history.records if prefix else [],
                },
                stage / "resume.pt",
            )
            manifest["sha256"] = {
                p.name: sha256(p.read_bytes()).hexdigest() for p in stage.iterdir()
            }
            data = json.dumps(
                manifest, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2
            ).encode()
            (stage / "manifest.json").write_bytes(data)
            (stage / "COMPLETE").write_text(sha256(data).hexdigest(), encoding="ascii")
            publish_directory(stage, root / f"step-{steps:09d}")

    def restore(self, spec, env, model, optimizer, rng, steps):
        manifest, state, saved = _read(
            get_region(self.region).run_path(self.run_id),
            None,
            resume=True,
            region=self.region,
            purpose=self.purpose,
        )
        check_resume_dates(manifest["spec"], spec["date_split"], env.days)
        # +cpu와 +cu132 같은 빌드 표기만 허용한다. 코드·학습 조건·PyTorch 버전은 그대로 검증한다.
        previous = manifest["spec"].copy()
        normalize_resume_code(previous, spec)
        if previous.get("dispatch") != spec["dispatch"]:
            raise ValueError(
                "재개 조건이 다릅니다. 배차 알고리즘·주기·탐색 조건과 OR-Tools 버전을 확인하세요."
            )
        if re.sub(r"\+(cpu|cu[0-9]+)$", "", previous["torch"]) == re.sub(
            r"\+(cpu|cu[0-9]+)$", "", spec["torch"]
        ):
            previous["torch"] = spec["torch"]
        changed = sorted(
            key
            for key in spec.keys() | previous.keys()
            if previous.get(key) != spec.get(key)
        )
        if changed:
            raise ValueError(f"재개 조건이 다릅니다: {', '.join(changed)}")
        if steps < manifest["steps"]:
            raise ValueError("목표 단계가 완료한 단계보다 작습니다.")
        tashu = bool(spec["execution"].get("calendar"))
        if tashu:
            if (
                "training_sha256" not in manifest["spec"]
                or "replay_proof" not in manifest
            ):
                raise ValueError("대전 학습 코드 또는 재생 근거가 없습니다.")
            actions = saved.get("actions")
            if (
                not isinstance(actions, torch.Tensor)
                or actions.dtype != torch.uint8
                or actions.ndim not in (1, 2)
                or not isinstance(saved.get("dispatch"), list)
                or (
                    not len(actions)
                    and (
                        saved["dispatch"]
                        or manifest["replay_proof"] is not None
                        or manifest["observation_sha256"] is not None
                    )
                )
            ):
                raise ValueError("대전 재개 행동·배차 기록이 잘못되었습니다.")
            _check_progress(
                spec, manifest["steps"], actions, env, manifest.get("date_schedule")
            )
        _restore_policy(model, manifest, state)
        optimizer.load_state_dict(saved["optimizer"])
        if tashu:
            for group in optimizer.param_groups:
                if group["lr"] != spec["ppo"]["learning_rate"]:
                    raise ValueError("저장된 최적화기 학습률이 다릅니다.")
                for parameter in group["params"]:
                    state = optimizer.state.get(parameter)
                    # 유효 선택이 없었던 정책망은 아직 모멘트가 없을 수 있다.
                    if state is not None and (
                        not {"exp_avg", "exp_avg_sq", "step"} <= state.keys()
                        or any(
                            state[key].shape != parameter.shape
                            for key in ("exp_avg", "exp_avg_sq")
                        )
                        or not all(
                            torch.isfinite(value).all() for value in state.values()
                        )
                        or (state["exp_avg_sq"] < 0).any()
                    ):
                        raise ValueError("저장된 Adam 갱신 상태가 잘못되었습니다.")
        rng.set_state(saved["rng"])
        prefix = list(saved["actions"].numpy())
        env.restore_date_schedule(manifest.get("date_schedule"))
        if steps > manifest["steps"] or prefix:
            env.reset()
        if prefix:
            # 시드로 복원되지 않는 시간 제한 배차는 저장한 결정으로만 재생한다.
            with env.dispatch_history.replay(saved.get("dispatch", [])):
                for action in prefix:
                    _, _, done, truncated, info = env.step(action.astype(np.int64))
                    if done or truncated or info["blocked_actions"]:
                        raise ValueError("재개 시 기존 행동을 재현할 수 없습니다.")
        if prefix and _observation(env) != manifest["observation_sha256"]:
            raise ValueError("재개 시 관측 또는 행동 마스크가 달라졌습니다.")
        if tashu and prefix and env.replay_proof() != manifest["replay_proof"]:
            raise ValueError(
                "재생한 운영일의 원장·시민·재고·차량 또는 날짜 순열이 다릅니다."
            )
        return prefix, manifest["updates"]
