from __future__ import annotations

import math

import torch
from torch import nn
from torch.distributions import Normal


def _orthogonal_init(module: nn.Module, gain: float = math.sqrt(2.0)) -> None:
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain)
        nn.init.zeros_(module.bias)


def _mlp(input_size: int, hidden_size: int, output_size: int) -> nn.Sequential:
    network = nn.Sequential(
        nn.Linear(input_size, hidden_size),
        nn.Tanh(),
        nn.Linear(hidden_size, hidden_size),
        nn.Tanh(),
        nn.Linear(hidden_size, output_size),
    )
    network.apply(_orthogonal_init)
    _orthogonal_init(network[-1], gain=0.01)
    return network


class ActorCritic(nn.Module):
    """Separate actor and centralized critic with tanh-squashed Gaussian actions."""

    def __init__(
        self,
        observation_size: int,
        critic_state_size: int,
        action_size: int,
        hidden_size: int,
        initial_log_std: float,
    ) -> None:
        super().__init__()
        self.observation_size = observation_size
        self.critic_state_size = critic_state_size
        self.action_size = action_size
        self.actor = _mlp(observation_size, hidden_size, action_size)
        self.critic = _mlp(critic_state_size, hidden_size, 1)
        # Value output should start near zero, independently of actor gain.
        _orthogonal_init(self.critic[-1], gain=1.0)
        self.log_std = nn.Parameter(torch.full((action_size,), initial_log_std))

    def distribution(self, observation: torch.Tensor) -> Normal:
        mean = self.actor(observation)
        log_std = self.log_std.clamp(-4.0, 1.0)
        return Normal(mean, log_std.exp().expand_as(mean))

    def value(self, critic_state: torch.Tensor) -> torch.Tensor:
        return self.critic(critic_state).squeeze(-1)

    def act(
        self,
        observation: torch.Tensor,
        critic_state: torch.Tensor,
        *,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        distribution = self.distribution(observation)
        pre_tanh = distribution.mean if deterministic else distribution.rsample()
        action = torch.tanh(pre_tanh)
        log_probability = self._squashed_log_probability(
            distribution, pre_tanh, action
        )
        return action, log_probability, self.value(critic_state)

    def evaluate_actions(
        self,
        observation: torch.Tensor,
        critic_state: torch.Tensor,
        action: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        safe_action = action.clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        pre_tanh = torch.atanh(safe_action)
        distribution = self.distribution(observation)
        log_probability = self._squashed_log_probability(
            distribution, pre_tanh, safe_action
        )
        sampled_entropy = -log_probability
        return log_probability, sampled_entropy, self.value(critic_state)

    @staticmethod
    def _squashed_log_probability(
        distribution: Normal,
        pre_tanh: torch.Tensor,
        action: torch.Tensor,
    ) -> torch.Tensor:
        correction = torch.log(1.0 - action.square() + 1e-6)
        return (distribution.log_prob(pre_tanh) - correction).sum(dim=-1)

