from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from mouse_cat.learning.config import SelfPlayConfig
from mouse_cat.learning.models import ActorCritic


@dataclass(frozen=True, slots=True)
class RolloutTensors:
    observation: torch.Tensor
    critic_state: torch.Tensor
    action: torch.Tensor
    old_log_probability: torch.Tensor
    old_value: torch.Tensor
    advantage: torch.Tensor
    return_: torch.Tensor
    valid: torch.Tensor | None = None
    action_mask: torch.Tensor | None = None

    def flattened(self) -> "RolloutTensors":
        def flatten(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.reshape((-1, *tensor.shape[2:])) if tensor.ndim > 2 else tensor.reshape(-1)

        valid = None if self.valid is None else flatten(self.valid).bool()

        def select(tensor: torch.Tensor) -> torch.Tensor:
            values = flatten(tensor)
            return values if valid is None else values[valid]

        return RolloutTensors(
            observation=select(self.observation),
            critic_state=select(self.critic_state),
            action=select(self.action),
            old_log_probability=select(self.old_log_probability),
            old_value=select(self.old_value),
            advantage=select(self.advantage),
            return_=select(self.return_),
            valid=None,
            action_mask=(
                None if self.action_mask is None else select(self.action_mask)
            ),
        )


@dataclass(frozen=True, slots=True)
class PPOMetrics:
    policy_loss: float
    value_loss: float
    entropy: float
    approximate_kl: float
    clip_fraction: float
    epochs_completed: int


def generalized_advantage_estimate(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    last_value: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    advantages = torch.zeros_like(rewards)
    running = torch.zeros_like(last_value)
    for step in range(rewards.shape[0] - 1, -1, -1):
        next_value = last_value if step == rewards.shape[0] - 1 else values[step + 1]
        nonterminal = 1.0 - dones[step]
        delta = rewards[step] + gamma * next_value * nonterminal - values[step]
        running = delta + gamma * gae_lambda * nonterminal * running
        advantages[step] = running
    return advantages, advantages + values


def ppo_update(
    model: ActorCritic,
    optimizer: torch.optim.Optimizer,
    rollout: RolloutTensors,
    config: SelfPlayConfig,
    rng: np.random.Generator,
) -> PPOMetrics:
    data = rollout.flattened()
    if data.advantage.numel() == 0:
        raise ValueError("PPO rollout has no current-policy transitions")
    advantages = (data.advantage - data.advantage.mean()) / (
        data.advantage.std(unbiased=False) + 1e-8
    )
    sample_count = advantages.shape[0]
    metrics: list[tuple[float, float, float, float, float]] = []
    epochs_completed = 0

    for epoch in range(config.ppo_epochs):
        indices = rng.permutation(sample_count)
        epoch_kls: list[float] = []
        for start in range(0, sample_count, config.minibatch_size):
            batch_indices = torch.as_tensor(
                indices[start : start + config.minibatch_size],
                device=advantages.device,
                dtype=torch.long,
            )
            new_log_probability, entropy, new_value = model.evaluate_actions(
                data.observation[batch_indices],
                data.critic_state[batch_indices],
                data.action[batch_indices],
                binary_mask=(
                    None
                    if data.action_mask is None
                    else data.action_mask[batch_indices]
                ),
            )
            old_log_probability = data.old_log_probability[batch_indices]
            ratio = torch.exp(new_log_probability - old_log_probability)
            batch_advantage = advantages[batch_indices]
            unclipped = ratio * batch_advantage
            clipped = torch.clamp(
                ratio, 1.0 - config.clip_ratio, 1.0 + config.clip_ratio
            ) * batch_advantage
            policy_loss = -torch.minimum(unclipped, clipped).mean()

            old_value = data.old_value[batch_indices]
            returns = data.return_[batch_indices]
            value_clipped = old_value + torch.clamp(
                new_value - old_value, -config.clip_ratio, config.clip_ratio
            )
            value_loss = 0.5 * torch.maximum(
                (new_value - returns).square(),
                (value_clipped - returns).square(),
            ).mean()
            entropy_mean = entropy.mean()
            loss = (
                policy_loss
                + config.value_coefficient * value_loss
                - config.entropy_coefficient * entropy_mean
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                approximate_kl = (old_log_probability - new_log_probability).mean()
                clip_fraction = (
                    (torch.abs(ratio - 1.0) > config.clip_ratio).float().mean()
                )
            metric = (
                float(policy_loss.detach()),
                float(value_loss.detach()),
                float(entropy_mean.detach()),
                float(approximate_kl.detach()),
                float(clip_fraction.detach()),
            )
            metrics.append(metric)
            epoch_kls.append(metric[3])
        epochs_completed = epoch + 1
        if epoch_kls and float(np.mean(epoch_kls)) > config.target_kl:
            break

    means = np.mean(np.asarray(metrics), axis=0)
    return PPOMetrics(
        policy_loss=float(means[0]),
        value_loss=float(means[1]),
        entropy=float(means[2]),
        approximate_kl=float(means[3]),
        clip_fraction=float(means[4]),
        epochs_completed=epochs_completed,
    )
