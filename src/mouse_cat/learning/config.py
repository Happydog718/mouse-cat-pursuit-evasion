from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Mapping

import yaml


@dataclass(frozen=True, slots=True)
class SelfPlayConfig:
    seed: int = 20260716
    device: str = "cuda"
    num_envs: int = 64
    action_repeat: int = 5
    rollout_steps: int = 256
    iterations: int = 100
    ppo_epochs: int = 4
    minibatch_size: int = 2048
    learning_rate: float = 3e-4
    gamma: float = 0.9995
    gae_lambda: float = 0.97
    clip_ratio: float = 0.2
    value_coefficient: float = 0.5
    entropy_coefficient: float = 0.01
    max_grad_norm: float = 0.5
    target_kl: float = 0.03
    hidden_size: int = 128
    initial_log_std: float = -0.35
    progress_reward_scale: float = 0.05
    cat_tracking_reward_scale: float = 0.50
    safe_exit_reward_scale: float = 0.0
    safe_exit_potential_samples: int = 64
    training_horizon_min: float = 72.0
    training_horizon_max: float = 120.0
    mouse_escape_reward: float = 1.0
    mouse_capture_penalty: float = 1.10
    mouse_block_penalty: float = 1.0
    cat_capture_reward: float = 1.0
    cat_escape_penalty: float = 1.0
    cat_block_reward: float = 0.0
    mouse_time_cost_rate: float = 0.0005
    historical_opponent_fraction: float = 0.0
    historical_snapshot_interval: int = 10
    historical_pool_max_size: int = 10
    curriculum_iterations: int = 70
    start_radius_min: float = 0.45
    start_radius_max: float = 0.80
    final_radius_min: float = 0.0
    final_radius_max: float = 0.90
    start_relative_angle_max: float = 0.60
    final_relative_angle_max: float = math.pi
    log_interval: int = 1
    checkpoint_interval: int = 10
    evaluation_episodes: int = 50
    evaluation_horizons: tuple[float, ...] = (48.0, 96.0, 192.0)
    evaluation_seed: int = 20760716

    def __post_init__(self) -> None:
        positive_ints = (
            "num_envs",
            "action_repeat",
            "rollout_steps",
            "iterations",
            "ppo_epochs",
            "minibatch_size",
            "hidden_size",
            "curriculum_iterations",
            "log_interval",
            "checkpoint_interval",
            "evaluation_episodes",
            "historical_snapshot_interval",
            "historical_pool_max_size",
            "safe_exit_potential_samples",
        )
        for name in positive_ints:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.evaluation_seed < 0:
            raise ValueError("evaluation_seed must be nonnegative")
        if not 0 <= self.historical_opponent_fraction < 1:
            raise ValueError("historical_opponent_fraction must lie in [0, 1)")
        bounded = {
            "gamma": self.gamma,
            "gae_lambda": self.gae_lambda,
            "clip_ratio": self.clip_ratio,
        }
        if not 0 < bounded["gamma"] <= 1:
            raise ValueError("gamma must lie in (0, 1]")
        if not 0 <= bounded["gae_lambda"] <= 1:
            raise ValueError("gae_lambda must lie in [0, 1]")
        if not 0 < bounded["clip_ratio"] < 1:
            raise ValueError("clip_ratio must lie in (0, 1)")
        for name in (
            "learning_rate",
            "value_coefficient",
            "max_grad_norm",
            "target_kl",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        for name in (
            "entropy_coefficient",
            "progress_reward_scale",
            "cat_tracking_reward_scale",
            "safe_exit_reward_scale",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(
                    "reward and entropy coefficients must be nonnegative and finite"
                )
        if not 0 < self.training_horizon_min <= self.training_horizon_max:
            raise ValueError("training horizons must satisfy 0 < min <= max")
        for name in (
            "mouse_escape_reward",
            "mouse_capture_penalty",
            "mouse_block_penalty",
            "cat_capture_reward",
            "cat_escape_penalty",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        for name in ("cat_block_reward", "mouse_time_cost_rate"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be nonnegative and finite")
        if not self.evaluation_horizons or any(
            value <= 0 for value in self.evaluation_horizons
        ):
            raise ValueError("evaluation_horizons must contain positive values")
        for minimum, maximum, label in (
            (self.start_radius_min, self.start_radius_max, "start"),
            (self.final_radius_min, self.final_radius_max, "final"),
        ):
            if not 0 <= minimum <= maximum < 1:
                raise ValueError(f"{label} curriculum radii must satisfy 0 <= min <= max < 1")
        if not 0 < self.start_relative_angle_max <= math.pi:
            raise ValueError("start_relative_angle_max must lie in (0, pi]")
        if not 0 < self.final_relative_angle_max <= math.pi + 1e-9:
            raise ValueError("final_relative_angle_max must lie in (0, pi]")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "SelfPlayConfig":
        data = dict(values)
        # Checkpoints from the hidden-horizon zero-sum build used one mirrored
        # block reward. It is irrelevant when evaluating their actors.
        data.pop("block_reward", None)
        if "evaluation_horizons" in data:
            data["evaluation_horizons"] = tuple(
                float(value) for value in data["evaluation_horizons"]
            )
        return cls(**data)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SelfPlayConfig":
        with Path(path).open("r", encoding="utf-8") as stream:
            values = yaml.safe_load(stream) or {}
        if not isinstance(values, Mapping):
            raise ValueError("self-play configuration root must be a mapping")
        return cls.from_mapping(values)
