"""모델 E/F의 단일 환경 PPO. 시뮬레이션은 CPU, 신경망은 CPU 또는 CUDA에서 실행한다."""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite, sqrt

import numpy as np
import torch
from torch import Tensor

from .city_value import CITY_COLUMNS, CITY_TRANSFORMS
from .engine import RewardTerms
from .fieldops.workload import TruckWork
from .gym_env import RebalancingEnv
from .mileage_model import ActiveRows, JointModel, MileageModel, StationPolicy
from .policy_checkpoints import CheckpointRun
from .training_device import resolve_device


@dataclass(frozen=True)
class PPOSettings:
    rollout_steps: int = 288
    batch_size: int = 48
    epochs: int = 5
    learning_rate: float = 0.0003
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2

    def __post_init__(self):
        for size in (self.rollout_steps, self.batch_size, self.epochs):
            if type(size) is not int or size < 1:
                raise ValueError(
                    "수집 단계·묶음 크기·갱신 횟수는 양의 정수여야 합니다."
                )
        if not (
            0 <= self.gamma <= 1 and 0 <= self.gae_lambda <= 1 and 0 < self.clip < 1
        ):
            raise ValueError("할인율·GAE 계수·확률비 제한 범위를 확인하세요.")
        if not isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("학습률은 유한한 양수여야 합니다.")


@dataclass(frozen=True)
class Update:
    steps: int
    # 활성 지점의 행동 번호별 횟수. E는 5개, F는 15개다.
    actions: tuple[int, ...]
    seoul: RewardTerms
    policy_loss: float
    value_loss: float
    clip_fraction: float
    joint_log_ratio_min: float
    joint_log_ratio_max: float
    truck_work: TruckWork


@dataclass
class _Step:
    rows: ActiveRows
    actions: Tensor
    old_log_probs: Tensor
    value: float
    reward: float
    # None이면 같은 날이 이어진다. 종료 시 0, 조기 중단 시 마지막 관측의 가치다.
    boundary_value: float | None
    terms: RewardTerms
    truck_work: TruckWork


@torch.no_grad()
def _calibrate(env: RebalancingEnv, model: StationPolicy, seed: int) -> None:
    """지급 없는 학습일만 한 번 돌며 통계를 고정한다. 비활성 슬롯과 평가일은 제외한다."""
    sums = np.zeros(model.width, dtype=np.float64)
    squares = np.zeros_like(sums)
    count = np.zeros(model.width, dtype=np.int64)
    steps = 0
    city_sums = np.zeros(len(CITY_COLUMNS), dtype=np.float64)
    city_squares = np.zeros_like(city_sums)
    city_count = np.zeros(len(CITY_COLUMNS), dtype=np.int64)
    reward_squares = 0.0
    zeros = np.zeros(len(env.layout.station_ids), dtype=np.int64)
    for i, day in enumerate(env.days):
        obs, _ = env.reset(seed=seed + i, options={"day": day})
        while True:
            features = torch.from_numpy(obs[env.current.active]).to(model.mean.device)
            values, valid = model.transform(features)
            count += valid.sum(dim=0).cpu().numpy()
            x = values.masked_fill(~valid, 0.0).cpu().numpy().astype(np.float64)
            sums += x.sum(axis=0)
            squares += np.square(x).sum(axis=0)
            # 도시의 통계 표본 수는 대여소 수가 아니라 결정 시각 수다.
            stats = env.current.city_stats
            valid_city = (
                model.city_valid(torch.tensor(stats, device=model.mean.device))
                .cpu()
                .numpy()
            )
            values_city = np.where(valid_city, stats, 0).astype(np.float64)
            city_count += valid_city
            city_sums += values_city
            city_squares += np.square(values_city)
            obs, reward, done, truncated, _ = env.step(zeros)
            reward_squares += reward**2
            steps += 1
            if done or truncated:
                break
    if not count[0]:
        raise ValueError("학습일에 정책을 적용할 수 있는 지점이 없습니다.")

    def freeze(
        total, square, counts, transforms, mean_buffer, scale_buffer, count_buffer
    ):
        denominator = np.maximum(counts, 1)
        mean = total / denominator
        std = np.sqrt(np.maximum(square / denominator - mean**2, 0))
        raw = np.array([t == "raw" for t in transforms])
        mean[raw] = 0
        std[raw] = 1
        count_buffer.copy_(torch.from_numpy(counts))
        mean_buffer.copy_(torch.from_numpy(mean))
        scale_buffer.copy_(torch.from_numpy(np.where(std < 1e-6, 1, std)))

    freeze(
        sums,
        squares,
        count,
        model.transforms,
        model.mean,
        model.scale,
        model.valid_count,
    )
    freeze(
        city_sums,
        city_squares,
        city_count,
        CITY_TRANSFORMS,
        model.city_mean,
        model.city_scale,
        model.city_count,
    )
    model.reward_scale.fill_(max(1.0, sqrt(reward_squares / steps)))


@torch.no_grad()
def _collect(
    env: RebalancingEnv,
    model: StationPolicy,
    rng: torch.Generator,
    prefix: list[np.ndarray] | None = None,
) -> _Step:
    city = env.current
    rows = model.active_rows(city)
    vector = np.zeros(len(city.active), dtype=np.int64)
    if len(rows.features):
        logs = model.log_probs(rows)
        # 환경과 추첨·셔플 난수는 CPU에서 유지해 장치 전환 후에도 같은 난수 상태를 복원한다.
        sampled = torch.multinomial(logs.exp().cpu(), 1, generator=rng).squeeze(1)
        vector[city.active] = sampled.numpy()
        actions = sampled.to(logs.device)
        chosen = logs.gather(1, actions[:, None]).squeeze(1)
    else:
        actions = rows.centers.new_empty(0)
        chosen = rows.features.new_empty(0)
    value = model.value(rows).item()
    _, reward, done, truncated, info = env.step(vector)
    if info["blocked_actions"]:
        raise RuntimeError("모델이 허용되지 않은 행동을 선택했습니다.")
    if prefix is not None:
        if done or truncated:
            prefix.clear()
        else:
            prefix.append(vector.astype(np.uint8))
    boundary = 0.0 if done else None
    if truncated:
        # 다음 시각의 센터 연결과 도시 통계까지 함께 복원한다.
        boundary = model.value(model.active_rows(env.truncated_city)).item()
    return _Step(
        rows,
        actions,
        chosen,
        value,
        reward / model.reward_scale.item(),
        boundary,
        RewardTerms(**info["seoul"]),
        TruckWork(**info["truck_work"]),
    )


def _advantages(
    steps: list[_Step], next_value: float, settings: PPOSettings
) -> tuple[Tensor, Tensor]:
    """할인 보상에는 중단 시점의 잔여 가치를 반영하되 다음 날의 이점은 넘기지 않는다."""
    values = torch.tensor([s.value for s in steps], dtype=torch.float32)
    advantages = torch.empty_like(values)
    running = 0.0
    for i in reversed(range(len(steps))):
        step = steps[i]
        if step.boundary_value is not None:
            running, next_value = 0.0, step.boundary_value
        delta = step.reward + settings.gamma * next_value - step.value
        running = delta + settings.gamma * settings.gae_lambda * running
        advantages[i] = running
        next_value = step.value
    targets = values + advantages
    active = torch.tensor([bool(len(s.actions)) for s in steps])
    valid = advantages[active]
    if len(valid) > 1 and valid.std(unbiased=False) > 1e-8:
        advantages = (advantages - valid.mean()) / valid.std(unbiased=False)
    return advantages, targets


def _surrogate(log_ratio: Tensor, advantage: Tensor, clip: float) -> tuple[Tensor, int]:
    # 서울 전역의 확률을 곱하지 않는다. 시각별로 활성 지점의 PPO 손실을 평균한다.
    ratios = log_ratio.exp()
    if not torch.isfinite(ratios).all():
        raise FloatingPointError("지점별 행동 확률비가 유한하지 않습니다.")
    bounded = ratios.clamp(1 - clip, 1 + clip)
    loss = -torch.minimum(ratios * advantage, bounded * advantage).mean()
    return loss, int((ratios != bounded).sum())


def _update(
    model: StationPolicy,
    optimizer: torch.optim.Optimizer,
    steps: list[_Step],
    next_value: float,
    settings: PPOSettings,
    rng: torch.Generator,
) -> Update:
    advantages, targets = _advantages(steps, next_value, settings)
    advantages = advantages.to(model.mean.device)
    targets = targets.to(model.mean.device)
    policy_losses, value_losses, joint = [], [], []
    clipped = 0
    counts = torch.bincount(
        torch.cat([s.actions for s in steps]), minlength=model.space.width
    )
    for _ in range(settings.epochs):
        order = torch.randperm(len(steps), generator=rng).tolist()
        for start in range(0, len(order), settings.batch_size):
            # 지점 대신 결정 시각을 섞어 각 센터의 동시 관측을 온전히 보존한다.
            actor, critic = [], []
            for i in order[start : start + settings.batch_size]:
                step = steps[i]
                critic.append((model.value(step.rows) - targets[i]).square())
                if not len(step.actions):
                    continue
                logs = model.log_probs(step.rows)
                chosen = logs.gather(1, step.actions[:, None]).squeeze(1)
                delta = chosen - step.old_log_probs
                term, blocked = _surrogate(delta, advantages[i], settings.clip)
                actor.append(term)
                clipped += blocked
                joint.append(delta.detach().double().sum().item())
            value_loss = torch.stack(critic).mean()
            policy_loss = (
                torch.stack(actor).mean() if actor else value_loss.new_zeros(())
            )
            loss = policy_loss + 0.5 * value_loss
            if not torch.isfinite(loss):
                raise FloatingPointError("모델 손실이 유한하지 않습니다.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 0.5, error_if_nonfinite=True
            )
            optimizer.step()
            if actor:
                policy_losses.append(policy_loss.item())
            value_losses.append(value_loss.item())
    return Update(
        len(steps),
        tuple(counts.tolist()),
        RewardTerms.total(s.terms for s in steps),
        float(np.mean(policy_losses)) if policy_losses else 0.0,
        float(np.mean(value_losses)),
        clipped / max(1, int(counts.sum()) * settings.epochs),
        min(joint, default=0.0),
        max(joint, default=0.0),
        TruckWork.total(s.truck_work for s in steps),
    )


def train_mileage(
    env: RebalancingEnv,
    *,
    steps: int = 288,
    seed: int = 42,
    settings: PPOSettings = PPOSettings(),
    on_update: Callable[[Update], None] | None = None,
    checkpoint: CheckpointRun | None = None,
    resume: bool = False,
    device: str = "cpu",
) -> tuple[MileageModel, list[Update]]:
    """학습 날짜만 담은 E 환경을 받는다. 결과 모델은 엔진의 policy로 바로 쓸 수 있다."""
    if env.space is not MileageModel.space:
        raise ValueError("모델 E는 마일리지 전용 환경에서만 학습합니다.")
    return _train(
        env, MileageModel, steps, seed, settings, on_update, checkpoint, resume, device
    )


def train_joint(
    env: RebalancingEnv,
    *,
    steps: int = 288,
    seed: int = 42,
    settings: PPOSettings = PPOSettings(),
    on_update: Callable[[Update], None] | None = None,
    checkpoint: CheckpointRun | None = None,
    resume: bool = False,
    device: str = "cpu",
) -> tuple[JointModel, list[Update]]:
    """모델 F의 전역 결정을 수집한다. 차량 노선과 실제 작업은 FieldOps가 처리한다."""
    if env.space is not JointModel.space:
        raise ValueError("모델 F는 공동 행동 환경에서만 학습합니다.")
    return _train(
        env, JointModel, steps, seed, settings, on_update, checkpoint, resume, device
    )


def _train[T: StationPolicy](
    env: RebalancingEnv,
    model_type: type[T],
    steps: int,
    seed: int,
    settings: PPOSettings,
    on_update: Callable[[Update], None] | None,
    checkpoint: CheckpointRun | None,
    resume: bool,
    device: str,
) -> tuple[T, list[Update]]:
    if type(steps) is not int or steps < 1 or type(seed) is not int or seed < 0:
        raise ValueError("학습 단계는 양의 정수, 시드는 음이 아닌 정수여야 합니다.")
    device = resolve_device(device)
    rng = torch.Generator().manual_seed(seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = model_type(env.layout, env.holidays, state_width=env.state_width).to(
            device
        )
    optimizer = torch.optim.Adam(model.parameters(), lr=settings.learning_rate)
    reports: list[Update] = []
    prefix = [] if checkpoint else None
    spec = checkpoint.prepare(env, settings, seed, resume) if checkpoint else None
    if resume:
        if checkpoint is None:
            raise ValueError("재개하려면 체크포인트 실행을 지정하세요.")
        prefix, updates = checkpoint.restore(spec, env, model, optimizer, rng, steps)
        for row in updates:
            reports.append(
                Update(
                    **{
                        **row,
                        "actions": tuple(row["actions"]),
                        "seoul": RewardTerms(**row["seoul"]),
                        "truck_work": TruckWork(**row["truck_work"]),
                    }
                )
            )
    else:
        _calibrate(env, model, seed)
        model.check_training_coverage()
        env.reset(seed=seed)
    remaining = steps - sum(report.steps for report in reports)
    has_actions = any(sum(row.actions) for row in reports)
    while remaining:
        samples = []
        count = min(settings.rollout_steps, remaining)
        for i in range(count):
            sample = _collect(env, model, rng, prefix)
            samples.append(sample)
            remaining -= 1
            if sample.boundary_value is not None and i + 1 < count:
                env.reset()
        next_value = samples[-1].boundary_value
        if next_value is None:
            with torch.no_grad():
                current = model.active_rows(env.current)
                next_value = model.value(current).item()
        report = _update(model, optimizer, samples, next_value, settings, rng)
        reports.append(report)
        # 타슈의 자정 직후처럼 직전 실적이 부족하면 첫 행동이 나올 때까지 저장을 미룬다.
        has_actions = has_actions or any(report.actions)
        if not remaining and not has_actions:
            raise ValueError(
                "수집한 단계에 활성 지점이 없습니다. 학습 구간을 늘리세요."
            )
        if has_actions and checkpoint is not None:
            checkpoint.save(spec, env, model, optimizer, rng, prefix, reports)
        if has_actions and on_update is not None:
            on_update(report)
        if remaining and samples[-1].boundary_value is not None:
            env.reset()
    return model.eval(), reports
