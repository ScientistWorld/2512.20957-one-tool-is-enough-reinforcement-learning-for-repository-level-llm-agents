"""GRPO-style rollout and reward helpers for RepoNavigator."""

from __future__ import annotations

import math
from dataclasses import dataclass, field


Location = tuple[str, str]


@dataclass
class TrajectoryStep:
    action: str
    tool_success: bool | None = None
    advantage: float = 0.0


@dataclass
class Rollout:
    prediction: set[Location]
    target: set[Location]
    steps: list[TrajectoryStep] = field(default_factory=list)
    reward: float = 0.0
    advantage: float = 0.0


def dice_reward(prediction: set[Location], target: set[Location]) -> float:
    if not prediction or not target:
        return 0.0
    return 2.0 * len(prediction & target) / (len(prediction) + len(target))


def tool_success_rate(steps: list[TrajectoryStep]) -> float:
    tool_steps = [step for step in steps if step.tool_success is not None]
    if not tool_steps:
        return 0.0
    return sum(1.0 for step in tool_steps if step.tool_success) / len(tool_steps)


def trajectory_reward(rollout: Rollout) -> float:
    return dice_reward(rollout.prediction, rollout.target) + tool_success_rate(rollout.steps)


def compute_group_advantages(rollouts: list[Rollout]) -> list[Rollout]:
    if not rollouts:
        return []
    rewards = [trajectory_reward(rollout) for rollout in rollouts]
    baseline = sum(rewards) / len(rewards)
    for rollout, reward in zip(rollouts, rewards, strict=True):
        rollout.reward = reward
        rollout.advantage = reward - baseline
        for step in rollout.steps:
            step.advantage = rollout.advantage
    return rollouts


def grpo_surrogate_objective(
    new_logprobs: list[float],
    old_logprobs: list[float],
    advantages: list[float],
    kl_values: list[float] | None = None,
    beta: float = 0.0,
    clip_low: float = 0.2,
    clip_high: float = 0.8,
) -> float:
    """Compute the clipped GRPO surrogate used for lightweight validation.

    This is optimizer-agnostic: callers can use it to verify rollout accounting
    without running GPU training.
    """

    if not (len(new_logprobs) == len(old_logprobs) == len(advantages)):
        raise ValueError("logprob and advantage lists must have the same length")
    if kl_values is None:
        kl_values = [0.0] * len(advantages)
    if len(kl_values) != len(advantages):
        raise ValueError("kl_values must match advantages length")
    if not advantages:
        return 0.0

    terms = []
    for new_lp, old_lp, advantage, kl in zip(
        new_logprobs, old_logprobs, advantages, kl_values, strict=True
    ):
        ratio = math.exp(new_lp - old_lp)
        clipped = min(max(ratio, 1.0 - clip_low), 1.0 + clip_high)
        policy_term = min(ratio * advantage, clipped * advantage)
        terms.append(policy_term - beta * kl)
    return sum(terms) / len(terms)


def compute_grpo_batch(
    rollouts: list[Rollout],
    new_logprobs: list[float] | None = None,
    old_logprobs: list[float] | None = None,
    kl_values: list[float] | None = None,
    beta: float = 0.0,
) -> dict[str, float | list[Rollout]]:
    """Attach group advantages and optionally estimate the GRPO objective."""

    compute_group_advantages(rollouts)
    flat_advantages = [step.advantage for rollout in rollouts for step in rollout.steps]
    objective = 0.0
    if new_logprobs is not None or old_logprobs is not None:
        if new_logprobs is None or old_logprobs is None:
            raise ValueError("new_logprobs and old_logprobs must be supplied together")
        objective = grpo_surrogate_objective(
            new_logprobs, old_logprobs, flat_advantages, kl_values, beta=beta
        )
    return {
        "mean_reward": sum(r.reward for r in rollouts) / len(rollouts) if rollouts else 0.0,
        "objective": objective,
        "rollouts": rollouts,
    }
