"""모델 E/F의 단일 환경 PPO. 시뮬레이션은 CPU, 신경망은 CPU 또는 CUDA에서 실행한다."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import nullcontext
from copy import copy
from dataclasses import dataclass
from math import isfinite, sqrt

import numpy as np
import torch
from torch import Tensor

from .city_value import CITY_TRANSFORMS
from .engine import RewardTerms
from .fieldops.workload import TruckWork
from .gym_env import RebalancingEnv
from .mileage_model import (
    ActiveRows,
    JointModel,
    MileageModel,
    StationPolicy,
    TruckModel,
)
from .normalization_cache import NormalizationCache
from .observations import MILEAGE_WIDTHS, TRUCK_WIDTH, SlotLayout
from .policy_checkpoints import CheckpointRun
from .ppo_objective import (
    AdvantageStats,
    PolicyEpoch,
    check_support,
    clipped_surrogate,
    exact_kl,
    normalize_advantages,
    normalized_entropy,
    summarize_kl,
)
from .training_device import check_bf16, resolve_device


@dataclass(frozen=True)
class PPOSettings:
    rollout_steps: int = 288
    batch_size: int = 48
    epochs: int = 5
    learning_rate: float = 0.0003
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    entropy_coef: float = 0.0
    target_kl: float | None = None
    seoul_balanced_t: bool = False
    parallel_envs: int = 1
    amp_bf16: bool = False

    def __post_init__(self):
        if type(self.amp_bf16) is not bool:
            raise ValueError("BF16 혼합 정밀도 설정은 참 또는 거짓이어야 합니다.")
        if type(self.parallel_envs) is not int or self.parallel_envs not in (1, 2):
            raise ValueError("병렬 학습 환경은 1개 또는 2개입니다.")
        if type(self.seoul_balanced_t) is not bool:
            raise ValueError("서울 T 균등 분배 설정을 확인하세요.")
        for size in (self.rollout_steps, self.batch_size, self.epochs):
            if type(size) is not int or size < 1:
                raise ValueError(
                    "수집 단계·묶음 크기·갱신 횟수는 양의 정수여야 합니다."
                )
        if not (
            0 <= self.gamma <= 1 and 0 <= self.gae_lambda <= 1 and 0 < self.clip < 1
        ):
            raise ValueError("할인율·GAE 계수·확률비 제한 범위를 확인하세요.")
        if not isfinite(self.entropy_coef) or self.entropy_coef < 0:
            raise ValueError("엔트로피 계수는 0 이상의 유한한 값이어야 합니다.")
        if self.target_kl is not None and (
            not isfinite(self.target_kl) or self.target_kl <= 0
        ):
            raise ValueError("KL 제한은 유한한 양수여야 합니다.")
        if not isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("학습률은 유한한 양수여야 합니다.")


@dataclass(frozen=True)
class Update:
    steps: int
    # 활성 지점의 행동 번호별 횟수. E는 5개, T는 3개, F는 15개다.
    actions: tuple[int, ...]
    seoul: RewardTerms
    policy_loss: float
    value_loss: float
    clip_fraction: float
    joint_log_ratio_min: float
    joint_log_ratio_max: float
    truck_work: TruckWork
    forced_actions: int
    effective_clip_fraction: float
    entropy: float | None
    advantages: AdvantageStats
    policy_epochs: tuple[PolicyEpoch, ...]
    terminated: int
    truncated: int
    seoul_ppo: dict | None = None


@dataclass(frozen=True)
class _Step:
    rows: ActiveRows
    actions: Tensor
    old_log_probs: Tensor
    old_distribution: Tensor  # 전체 로그 확률. 허용되지 않는 열만 -inf.
    layout: SlotLayout
    active_slots: np.ndarray
    normalization: Tensor
    truck_operating: bool
    terminated: bool
    truncated: bool
    value: float
    reward: float
    # None이면 같은 날이 이어진다. 종료 시 0, 조기 중단 시 마지막 관측의 가치다.
    boundary_value: float | None
    terms: RewardTerms
    truck_work: TruckWork
    seoul_independent: bool = False
    day: str = ""
    requests: int = 0


def _normalization(model: StationPolicy) -> Tensor:
    # 학습 중 고정해야 하는 변환 통계만 복사한다. 갱신되는 가중치는 포함하지 않는다.
    return torch.cat(
        [
            b.reshape(-1).view(torch.uint8)
            for b in model.normalization_buffers().values()
        ]
    )


@torch.no_grad()
def _calibrate(
    env: RebalancingEnv, model: StationPolicy, seed: int, *, spec=None
) -> None:
    """학습일의 0번 행동으로 통계를 고정한다. T는 규칙 지급을 유지한다."""
    tashu = bool(spec and spec["execution"].get("calendar"))
    if tashu:
        from .date_split import check_calendar_inputs

        check_calendar_inputs(spec)
        if tuple(sorted(spec["inputs"]["days"])) != tuple(map(str, env.days)):
            raise ValueError("정규화 대상과 등록한 학습일이 다릅니다.")
        env.check_policy(spec["policy"])
    sums = np.zeros(model.width, dtype=np.float64)
    squares = np.zeros_like(sums)
    count = np.zeros(model.width, dtype=np.int64)
    steps = 0
    city_sums = np.zeros(model.city_mean.numel(), dtype=np.float64)
    city_squares = np.zeros_like(city_sums)
    city_count = np.zeros_like(city_sums, dtype=np.int64)
    reward_squares = 0.0
    zeros = np.zeros(len(env.layout.station_ids), dtype=np.int64)
    for i, day in enumerate(env.days):
        obs, _ = env.reset(seed=seed + i, options={"day": day})
        if env.current.tashu_operating != tashu:
            raise ValueError("대전 운영일 정규화에는 등록한 학습일 명세가 필요합니다.")
        while True:
            features = torch.from_numpy(obs[env.current.active]).to(model.mean.device)
            values, valid = model.transform(features)
            if tashu:
                if not torch.isfinite(values[valid]).all():
                    raise ValueError("학습일 관측에 비유한 값이 있습니다.")
                if model.width == 24:
                    valid[:, 22:24] &= features[:, 22:24] >= 0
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
            if tashu and (truncated or not np.isfinite(reward)):
                raise ValueError("대전 학습일 정산 또는 보상 통계를 확인하세요.")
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
    if city_count.size:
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
def _sample(model: StationPolicy, city, rng):
    if city.layout != model.layout:
        raise ValueError("수집 환경과 정책의 대여소·센터 배치가 다릅니다.")
    rows = model.active_rows(city)
    slots = np.flatnonzero(city.active)
    vector = np.zeros(len(city.active), dtype=np.int64)
    value = model.value(rows)
    if len(rows.features):
        logs = model.log_probs(rows)
        check_support(logs, rows.allowed)
        # 환경과 추첨·셔플 난수는 CPU에서 유지해 장치 전환 후에도 같은 난수 상태를 복원한다.
        # 확률과 가치를 한 번에 가져와 장치 동기화를 줄인다.
        snapshot = torch.cat((logs.exp().flatten(), value.reshape(1))).cpu()
        sampled = torch.multinomial(
            snapshot[:-1].view_as(logs), 1, generator=rng
        ).squeeze(1)
        value = snapshot[-1]
        vector[city.active] = sampled.numpy()
        actions = sampled.to(logs.device)
        chosen = logs.gather(1, actions[:, None]).squeeze(1)
    else:
        actions = rows.centers.new_empty(0)
        chosen = rows.features.new_empty(0)
        logs = rows.features.new_empty((0, model.space.width))
    return vector, rows, slots, actions, chosen, logs, value.item()


@torch.no_grad()
def _finish_step(env, model, city, sample, transition, prefix=None):
    vector, rows, slots, actions, chosen, logs, value = sample
    _, reward, done, truncated, info = transition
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
        rows=rows,
        actions=actions,
        old_log_probs=chosen,
        old_distribution=logs,
        layout=city.layout,
        active_slots=slots,
        normalization=_normalization(model),
        truck_operating=city.truck_operating,
        terminated=done,
        truncated=truncated,
        value=value,
        reward=reward / model.reward_scale.item(),
        boundary_value=boundary,
        day=info["day"],
        requests=info.get("seoul_requests", 0),
        seoul_independent=model.width in (*MILEAGE_WIDTHS, TRUCK_WIDTH)
        and env.observation_region == "seoul",
        terms=RewardTerms(**info["seoul"]),
        truck_work=TruckWork(**info["truck_work"]),
    )


def _collect(env, model, rng, prefix=None):
    city = env.current
    sample = _sample(model, city, rng)
    transition = env.simulate_step(sample[0], training=True)
    env.after_step(city, transition)
    return _finish_step(env, model, city, sample, transition, prefix)


def _parallel_rollout(env, model, rng, count, executor, measure):
    # 날짜·시드는 기존 순열에서 한 번씩만 꺼낸다. 각 엔진은 독립 상태를 소유한다.
    samples = []
    for _ in range(count // (2 * env.episode_steps)):
        first = copy(env)
        env.reset()
        second = copy(env)
        lanes = (first, second)
        histories = ([], [])
        futures = []
        try:
            for _ in range(env.episode_steps):
                cities = [lane.current for lane in lanes]
                actions = [_sample(model, city, rng) for city in cities]
                futures = [
                    executor.submit(lane.simulate_step, action[0], training=True)
                    for lane, action in zip(lanes, actions, strict=True)
                ]
                for lane, city, action, future, history in zip(
                    lanes, cities, actions, futures, histories, strict=True
                ):
                    with measure("parallel_collect"):
                        transition = future.result()
                        lane.after_step(city, transition)
                        history.append(
                            _finish_step(lane, model, city, action, transition)
                        )
            # GAE는 에피소드가 섞이지 않도록 날짜별 순서로 읽는다.
            for history in histories:
                samples.extend(history)
        finally:
            # 한 엔진이 실패해도 형제 작업이 정리되기 전에 저장·재개하지 않는다.
            wait(futures)
            for lane in lanes:
                lane.close()
        env.close()
        if len(samples) < count:
            env.reset()
    return samples


def _advantages(
    steps: list[_Step], next_value: float, settings: PPOSettings, valid: Tensor
) -> tuple[Tensor, Tensor, AdvantageStats]:
    """할인 보상에는 중단 시점의 잔여 가치를 반영하되 다음 날의 이점은 넘기지 않는다."""
    values = torch.tensor([s.value for s in steps], dtype=torch.float32)
    advantages = torch.empty_like(values)
    running = 0.0
    for i in reversed(range(len(steps))):
        step = steps[i]
        if (
            (step.terminated and step.truncated)
            or (step.terminated and step.boundary_value != 0)
            or (step.terminated or step.truncated) != (step.boundary_value is not None)
        ):
            raise ValueError("종료·중단 상태와 잔여 가치가 일치하지 않습니다.")
        if step.boundary_value is not None:
            running, next_value = 0.0, step.boundary_value
        delta = step.reward + settings.gamma * next_value - step.value
        running = delta + settings.gamma * settings.gae_lambda * running
        advantages[i] = running
        next_value = step.value
    targets = values + advantages
    if not torch.isfinite(targets).all() or not torch.isfinite(advantages).all():
        raise FloatingPointError("GAE 또는 도시 가치 목표가 유한하지 않습니다.")
    normalized, stats = normalize_advantages(advantages, valid)
    return normalized, targets, stats


def _selection_masks(model: StationPolicy, steps: list[_Step]) -> list[Tensor]:
    """수집한 순서와 허용 분포를 확인한 뒤 Actor 계산 대상만 고른다."""
    stats = _normalization(model)
    for step in steps:
        rows, slots = step.rows, step.active_slots
        if (
            model.layout != step.layout
            or len(slots) != len(rows.features)
            or len(slots) != len(rows.centers)
            or len(slots) != len(step.actions)
            or (
                len(slots)
                and (slots[0] < 0 or slots[-1] >= len(model.layout.station_ids))
            )
            or (np.diff(slots) <= 0).any()
            or rows.allowed.shape != (len(slots), model.space.width)
        ):
            raise ValueError("수집 시점의 활성 대여소 행과 행동이 일치하지 않습니다.")
    if not (torch.stack([step.normalization for step in steps]) == stats).all():
        raise ValueError("수집 후 정규화 통계가 변경되었습니다.")
    allowed = torch.cat([step.rows.allowed for step in steps])
    logs = torch.cat([step.old_distribution for step in steps])
    check_support(logs, allowed)
    actions = torch.cat([step.actions for step in steps])
    chosen = logs.gather(1, actions[:, None]).squeeze(1)
    if not torch.isfinite(chosen).all() or not torch.equal(
        chosen, torch.cat([step.old_log_probs for step in steps])
    ):
        raise ValueError("수집 행동과 이전 로그 확률이 일치하지 않습니다.")
    return list((allowed.sum(dim=1) > 1).split([len(s.active_slots) for s in steps]))


@torch.no_grad()
def _policy_epoch(
    model: StationPolicy,
    steps: list[_Step],
    masks: list[Tensor],
    indices: list[int],
    batch_size: int,
) -> PolicyEpoch:
    divergences, centers, operating = [], [], []
    for start in range(0, len(indices), batch_size):
        batch = indices[start : start + batch_size]
        rows = [steps[i].rows for i in batch]
        allowed = torch.cat([row.allowed for row in rows])
        old = torch.cat([steps[i].old_distribution for i in batch])
        logs = model.batch_log_probs(rows)
        kl = exact_kl(old, logs, allowed)
        for i, values in zip(
            batch, kl.split([len(row.features) for row in rows]), strict=True
        ):
            mask = masks[i]
            divergences.append(values[mask])
            centers.append(steps[i].rows.centers[mask])
            operating.append(steps[i].truck_operating)
    return summarize_kl(divergences, centers, operating, model.layout.center_ids)


def _explained_variance(values: Tensor, targets: Tensor) -> float | None:
    # 갱신 전 가치 예측과 GAE 기반 목표를 같은 척도에서 비교한다.
    y = targets.double()
    variance = y.var(unbiased=False).item()
    if variance == 0:
        return None
    return 1 - (y - values.double()).var(unbiased=False).item() / variance


def _choice_distribution(sampled, greedy, ratios, width):
    """동일한 관측에서 추첨과 최빈 행동을 비교한다. 원장 승인·배차 실적은 별개다."""
    result = {}
    for name, mask in (
        ("all", np.ones(len(ratios), dtype=bool)),
        ("empty", ratios == 0),
        ("middle", (ratios > 0) & (ratios < 2)),
        ("excess", ratios >= 2),
    ):
        result[name] = {
            "sampled": np.bincount(sampled[mask], minlength=width).tolist(),
            "greedy": np.bincount(greedy[mask], minlength=width).tolist(),
        }
    return result


@torch.no_grad()
def _seoul_diagnostics(model, steps, masks, targets):
    # 수집 시점의 분포만 사용한다. 추가 추론이나 난수 추첨 없이 강제 행동을 제외한다.
    valid = torch.cat(masks).cpu().numpy()
    index = model.columns.index("inventory_ratio")

    def collect(parts):
        return torch.cat(parts).cpu().numpy()[valid]

    sampled = collect([s.actions for s in steps])
    greedy = collect([s.old_distribution.argmax(dim=1) for s in steps])
    ratios = collect([s.rows.features[:, index] for s in steps])
    return {
        "explained_variance": _explained_variance(
            torch.tensor([s.value for s in steps]), targets
        ),
        "distribution": _choice_distribution(
            sampled, greedy, ratios, model.space.width
        ),
    }


def _experience(steps, sizes):
    # 날짜별 기록은 PPO 반복 전에 집계한다. 중간 저장은 완료한 하루로 세지 않는다.
    days = {}
    for step, size in zip(steps, sizes, strict=True):
        row = days.setdefault(
            step.day,
            {"steps": 0, "episodes": 0, "requests": 0, "choice_times": 0, "choices": 0},
        )
        row["steps"] += 1
        row["episodes"] += int(step.terminated)
        row["requests"] += step.requests
        row["choice_times"] += int(size > 0)
        row["choices"] += size
    return days


def _epoch_order(sizes: list[int], rng: torch.Generator, balanced: bool) -> list[int]:
    """유효 시각을 균등 간격에 배치한다. 시각별 대여소와 센터 묶음은 그대로 둔다."""
    n = len(sizes)
    order = torch.randperm(n, generator=rng).tolist()
    if not balanced:
        return order
    choices = [i for i in order if sizes[i]]
    count = len(choices)
    if count == 0 or count == n:
        return order
    # 마지막 짧은 배치도 길이에 비례하도록 등분한 구간의 중앙에 하나씩 넣는다.
    other = iter(i for i in order if not sizes[i])
    positions = {(2 * j + 1) * n // (2 * count): i for j, i in enumerate(choices)}
    return [positions[j] if j in positions else next(other) for j in range(n)]


def _network_precision(model: StationPolicy, settings: PPOSettings):
    if settings.amp_bf16:
        return torch.autocast(device_type=model.mean.device.type, dtype=torch.bfloat16)
    return nullcontext()


def _diagnostic_mean(values: list[Tensor]) -> float:
    return torch.cat(values).double().mean().item()


def _update(
    model: StationPolicy,
    optimizer: torch.optim.Optimizer,
    steps: list[_Step],
    next_value: float,
    settings: PPOSettings,
    rng: torch.Generator,
) -> Update:
    seoul = all(s.seoul_independent for s in steps)
    if settings.seoul_balanced_t and (not seoul or model.width != TRUCK_WIDTH):
        raise ValueError("균등 분배는 서울 T 전용입니다.")
    masks = _selection_masks(model, steps)
    sizes = torch.stack([mask.sum() for mask in masks]).tolist()
    indices = [i for i, size in enumerate(sizes) if size]
    advantages, targets, stats = _advantages(
        steps, next_value, settings, torch.tensor(sizes) > 0
    )
    diagnostics = _seoul_diagnostics(model, steps, masks, targets) if seoul else None
    advantages = advantages.to(model.mean.device)
    targets = targets.to(model.mean.device)
    policy_losses, value_losses, joint, entropies = [], [], [], []
    epochs = []
    update_actor = bool(indices)
    clip_counts = []
    actor_batches = empty_batches = skipped_batches = 0
    counts = torch.bincount(
        torch.cat([s.actions for s in steps]), minlength=model.space.width
    )
    for _ in range(settings.epochs):
        order = _epoch_order(sizes, rng, settings.seoul_balanced_t)
        for start in range(0, len(order), settings.batch_size):
            # 센터 문맥과 도시 가치는 강제 선택 행도 사용한다. 행동 비교 직전에만 거른다.
            batch = order[start : start + settings.batch_size]
            if seoul:
                if not any(sizes[i] for i in batch):
                    empty_batches += 1
                elif not update_actor:
                    skipped_batches += 1
            with _network_precision(model, settings):
                values = model.batch_values([steps[i].rows for i in batch])
            critic_values = (values - targets[batch]).square()
            loss = 0.5 * critic_values.mean()
            actor_batch = [i for i in batch if sizes[i]] if update_actor else []
            if actor_batch:
                rows = [steps[i].rows for i in actor_batch]
                choice_counts = [sizes[i] for i in actor_batch]
                lengths = torch.tensor(choice_counts, device=advantages.device)
                times = torch.arange(
                    len(rows), device=advantages.device
                ).repeat_interleave(lengths, output_size=sum(choice_counts))
                mask = torch.cat([masks[i] for i in actor_batch])
                allowed = torch.cat([row.allowed for row in rows])[mask]
                with _network_precision(model, settings):
                    logs = model.batch_log_probs(rows)
                logs = logs[mask]
                actions = torch.cat([steps[i].actions for i in actor_batch])[mask]
                old = torch.cat([steps[i].old_log_probs for i in actor_batch])[mask]
                delta = logs.gather(1, actions[:, None]).squeeze(1) - old
                losses, outside, effective = clipped_surrogate(
                    delta, advantages[actor_batch][times], settings.clip
                )
                entropy = normalized_entropy(logs, allowed)
                # 원래 목적함수와 같이 지점 평균을 구한 뒤 시각별로 같은 비중을 준다.
                actor_values = (
                    losses.new_zeros(len(rows)).index_add(0, times, losses) / lengths
                )
                entropy_values = (
                    entropy.new_zeros(len(rows)).index_add(0, times, entropy) / lengths
                )
                clip_counts.append(torch.stack((outside.sum(), effective.sum())))
                log_sums = delta.new_zeros(len(rows), dtype=torch.float64).index_add(
                    0, times, delta.detach().double()
                )
                joint.append(log_sums)
                policy_loss = actor_values.mean()
                exploration = entropy_values.mean()
                loss = loss + policy_loss - settings.entropy_coef * exploration
                policy_losses.append(actor_values.detach())
                entropies.append(entropy_values.detach())
            value_losses.append(critic_values.detach())
            if not torch.isfinite(loss):
                raise FloatingPointError("모델 손실이 유한하지 않습니다.")
            # Actor를 건너뛴 묶음에서 Adam의 이전 모멘텀도 적용되지 않게 한다.
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 0.5, error_if_nonfinite=True
            )
            optimizer.step()
            actor_batches += bool(actor_batch)
        if update_actor:
            epoch = _policy_epoch(model, steps, masks, indices, settings.batch_size)
            epochs.append(epoch)
            if settings.target_kl is not None and epoch.mean > settings.target_kl:
                update_actor = False

    comparisons = max(1, sum(sizes) * len(epochs))
    clipped, limited = (
        torch.stack(clip_counts).sum(0).tolist() if clip_counts else (0, 0)
    )
    joint = torch.cat(joint).tolist() if joint else []
    return Update(
        steps=len(steps),
        actions=tuple(counts.tolist()),
        seoul=RewardTerms.total(s.terms for s in steps),
        policy_loss=_diagnostic_mean(policy_losses) if policy_losses else 0.0,
        value_loss=_diagnostic_mean(value_losses),
        clip_fraction=clipped / comparisons,
        joint_log_ratio_min=min(joint, default=0.0),
        joint_log_ratio_max=max(joint, default=0.0),
        truck_work=TruckWork.total(s.truck_work for s in steps),
        forced_actions=int(counts.sum()) - sum(sizes),
        seoul_ppo={
            **diagnostics,
            "days": _experience(steps, sizes),
            "actor_batches": actor_batches,
            "empty_batches": empty_batches,
            "kl_skipped_batches": skipped_batches,
            "choice_times": len(indices),
            "station_choices": sum(sizes),
        }
        if seoul
        else None,
        effective_clip_fraction=limited / comparisons,
        entropy=_diagnostic_mean(entropies) if entropies else None,
        advantages=stats,
        policy_epochs=tuple(epochs),
        terminated=sum(s.terminated for s in steps),
        truncated=sum(s.truncated for s in steps),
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
    measure: Callable = nullcontext,
    normalization: NormalizationCache | None = None,
) -> tuple[MileageModel, list[Update]]:
    """학습 날짜만 담은 E 환경을 받는다. 결과 모델은 엔진의 policy로 바로 쓸 수 있다."""
    if env.space is not MileageModel.space:
        raise ValueError("모델 E는 마일리지 전용 환경에서만 학습합니다.")
    return _train(
        env,
        MileageModel,
        steps,
        seed,
        settings,
        on_update,
        checkpoint,
        resume,
        device,
        measure,
        normalization,
    )


def train_truck(
    env: RebalancingEnv,
    *,
    steps: int = 288,
    seed: int = 42,
    settings: PPOSettings = PPOSettings(),
    on_update: Callable[[Update], None] | None = None,
    checkpoint: CheckpointRun | None = None,
    resume: bool = False,
    device: str = "cpu",
    measure: Callable = nullcontext,
    normalization: NormalizationCache | None = None,
) -> tuple[TruckModel, list[Update]]:
    """같은 시각의 지급 행동을 관측하지 않고 트럭 개입률만 학습한다."""
    if env.space is not TruckModel.space:
        raise ValueError("모델 T는 트럭 전용 환경에서만 학습합니다.")
    return _train(
        env,
        TruckModel,
        steps,
        seed,
        settings,
        on_update,
        checkpoint,
        resume,
        device,
        measure,
        normalization,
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
    normalization: NormalizationCache | None = None,
) -> tuple[JointModel, list[Update]]:
    """모델 F의 전역 결정을 수집한다. 차량 노선과 실제 작업은 FieldOps가 처리한다."""
    if env.space is not JointModel.space:
        raise ValueError("모델 F는 공동 행동 환경에서만 학습합니다.")
    return _train(
        env,
        JointModel,
        steps,
        seed,
        settings,
        on_update,
        checkpoint,
        resume,
        device,
        normalization=normalization,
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
    measure: Callable = nullcontext,
    normalization: NormalizationCache | None = None,
) -> tuple[T, list[Update]]:
    if type(steps) is not int or steps < 1 or type(seed) is not int or seed < 0:
        raise ValueError("학습 단계는 양의 정수, 시드는 음이 아닌 정수여야 합니다.")
    if settings.seoul_balanced_t and (
        model_type is not TruckModel or (checkpoint and checkpoint.region != "seoul")
    ):
        raise ValueError("균등 분배는 서울 T 전용입니다.")
    parallel = settings.parallel_envs == 2
    if parallel and (
        len(env.days) < 2
        or env.fixed_mileage
        or settings.rollout_steps % (2 * env.episode_steps)
        or steps % settings.rollout_steps
    ):
        raise ValueError(
            "병렬 환경은 2일 이상, 규칙 지급, 완전한 PPO 수집 구간이 필요합니다."
        )
    device = resolve_device(device)
    if settings.amp_bf16:
        check_bf16(device)
    rng = torch.Generator().manual_seed(seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = model_type(env.layout, env.holidays, state_width=env.state_width).to(
            device
        )
    if normalization and (not checkpoint or resume):
        raise ValueError(
            "입력 판본이 있는 새 학습에만 표준화 캐시를 사용할 수 있습니다."
        )
    reports: list[Update] = []
    prefix = [] if checkpoint else None
    with measure("checkpoint_prepare"):
        spec = checkpoint.prepare(env, settings, seed, resume) if checkpoint else None
    if not resume:
        with measure("calibrate"):
            if normalization:
                normalization.prepare(
                    model, spec, lambda: _calibrate(env, model, seed, spec=spec)
                )
                if normalization.only:
                    return model.eval(), []
            else:
                _calibrate(env, model, seed, spec=spec)
                # 구판 77열도 빈 열을 진단할 수 있도록 계산과 학습 진입 검사를 분리한다.
                model.check_training_coverage(
                    tashu=bool(spec and spec["execution"].get("calendar"))
                )
        env.reset(seed=seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings.learning_rate)
    if resume:
        if checkpoint is None:
            raise ValueError("재개하려면 체크포인트 실행을 지정하세요.")
        with measure("checkpoint_restore"):
            prefix, updates = checkpoint.restore(
                spec, env, model, optimizer, rng, steps
            )
        for row in updates:
            reports.append(
                Update(
                    **{
                        **row,
                        "actions": tuple(row["actions"]),
                        "seoul": RewardTerms(**row["seoul"]),
                        "truck_work": TruckWork(**row["truck_work"]),
                        "advantages": AdvantageStats(**row["advantages"]),
                        "policy_epochs": tuple(
                            PolicyEpoch(**e) for e in row["policy_epochs"]
                        ),
                    }
                )
            )
    remaining = steps - sum(report.steps for report in reports)
    has_actions = any(sum(row.actions) for row in reports)
    with ThreadPoolExecutor(max_workers=2) if parallel else nullcontext() as executor:
        while remaining:
            count = min(settings.rollout_steps, remaining)
            if executor is not None:
                with measure("parallel_rollout"):
                    samples = _parallel_rollout(
                        env, model, rng, count, executor, measure
                    )
                remaining -= count
            else:
                samples = []
                for i in range(count):
                    with measure("collect"):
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
            with measure("ppo_update"):
                report = _update(model, optimizer, samples, next_value, settings, rng)
            reports.append(report)
            # 타슈의 자정 직후처럼 직전 실적이 부족하면 첫 행동이 나올 때까지 저장을 미룬다.
            has_actions = has_actions or any(report.actions)
            if not remaining and not has_actions:
                raise ValueError(
                    "수집한 단계에 활성 지점이 없습니다. 학습 구간을 늘리세요."
                )
            if has_actions and checkpoint is not None:
                with measure("checkpoint_save"):
                    checkpoint.save(spec, env, model, optimizer, rng, prefix, reports)
            if has_actions and on_update is not None:
                on_update(report)
            if remaining and samples[-1].boundary_value is not None:
                env.reset()
    return model.eval(), reports
