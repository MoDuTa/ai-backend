"""한 시각의 선택 가능한 대여소에만 적용하는 PPO 목적함수와 정책 변화 진단."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor


@dataclass(frozen=True)
class AdvantageStats:
    times: int
    mean: float | None
    std: float | None
    normalized_mean: float | None
    normalized_std: float | None
    warning: str | None


def normalize_advantages(raw: Tensor, valid: Tensor) -> tuple[Tensor, AdvantageStats]:
    """지점 수와 무관하게 각 결정 시각을 한 번만 센다. Critic 목표에는 적용하지 않는다."""
    x = raw[valid]
    normalized = torch.zeros_like(raw)
    if not len(x):
        return normalized, AdvantageStats(0, None, None, None, None, "no_choice")
    mean, std = x.mean(), x.std(unbiased=False)
    warning = None
    if len(x) == 1:
        warning = "single_time"
    elif std <= 1e-8:
        warning = "constant_advantage"
    y = x if warning else (x - mean) / std
    normalized[valid] = y
    return normalized, AdvantageStats(
        len(x),
        mean.item(),
        std.item(),
        y.mean().item(),
        y.std(unbiased=False).item(),
        warning,
    )


@dataclass(frozen=True)
class Surrogate:
    loss: Tensor
    outside: int
    limited: int


def clipped_surrogate(log_ratio: Tensor, advantage: Tensor, clip: float):
    ratios = log_ratio.exp()
    if not torch.isfinite(ratios).all():
        raise FloatingPointError("지점별 행동 확률비가 유한하지 않습니다.")
    bounded = ratios.clamp(1 - clip, 1 + clip)
    direct, clipped = ratios * advantage, bounded * advantage
    # 불리한 방향으로 움직인 경우 비율이 범위를 벗어나도 목적함수는 제한되지 않는다.
    return -torch.minimum(direct, clipped), ratios != bounded, clipped < direct


def surrogate(log_ratio: Tensor, advantage: Tensor, clip: float) -> Surrogate:
    loss, outside, limited = clipped_surrogate(log_ratio, advantage, clip)
    return Surrogate(loss.mean(), int(outside.sum()), int(limited.sum()))


def check_support(logs: Tensor, allowed: Tensor) -> None:
    if logs.shape != allowed.shape or not allowed.any(dim=1).all():
        raise ValueError("활성 지점의 행동 마스크가 잘못되었습니다.")
    if (
        not torch.isfinite(logs).eq(allowed).all()
        or not logs.masked_fill(allowed, -torch.inf).isneginf().all()
    ):
        raise ValueError("행동 마스크와 로그 확률의 유효 범위가 다릅니다.")


def normalized_entropy(logs: Tensor, allowed: Tensor) -> Tensor:
    """선택지가 둘 이상인 행만 받는다. 금지 열의 -inf는 곱하기 전에 제거한다."""
    finite = logs.masked_fill(~allowed, 0.0)
    return -(logs.exp() * finite).sum(dim=1) / allowed.sum(dim=1).to(logs.dtype).log()


def exact_kl(old: Tensor, new: Tensor, allowed: Tensor) -> Tensor:
    """수집 분포에서 현재 분포로의 KL. 선택하지 않은 허용 행동도 합산한다."""
    check_support(old, allowed)
    check_support(new, allowed)
    # 작은 변화량을 구분하고 금지 행동의 -inf - -inf를 피한다.
    p = old.double().exp()
    difference = old.double().masked_fill(~allowed, 0) - new.double().masked_fill(
        ~allowed, 0
    )
    return (p * difference).sum(dim=1).clamp_min(0)


@dataclass(frozen=True)
class PolicyEpoch:
    mean: float
    p95: float
    maximum: float
    truck_on: float | None
    truck_off: float | None
    by_center: dict[str, float]


def summarize_kl(
    divergences: list[Tensor],
    centers: list[Tensor],
    operating: list[bool],
    center_ids: tuple[str, ...],
) -> PolicyEpoch:
    """전체·근무별 평균은 시각별 평균을 사용한다. 꼬리와 센터별 값은 지점 표본 기준이다."""
    means = torch.stack([d.mean() for d in divergences]).cpu().numpy()
    values = torch.cat(divergences).cpu().numpy()
    indices = torch.cat(centers).cpu().numpy()
    totals = np.bincount(indices, weights=values)
    counts = np.bincount(indices)
    on = np.asarray(operating)
    return PolicyEpoch(
        float(means.mean()),
        float(np.percentile(values, 95)),
        float(values.max()),
        float(means[on].mean()) if on.any() else None,
        float(means[~on].mean()) if (~on).any() else None,
        {center_ids[i]: float(totals[i] / counts[i]) for i in np.flatnonzero(counts)},
    )
