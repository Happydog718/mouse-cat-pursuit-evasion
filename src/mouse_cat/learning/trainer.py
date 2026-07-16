from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
import random
import time

import numpy as np
import torch

from mouse_cat.core.config import GameConfig
from mouse_cat.learning.config import SelfPlayConfig
from mouse_cat.learning.models import ActorCritic
from mouse_cat.learning.ppo import (
    PPOMetrics,
    RolloutTensors,
    generalized_advantage_estimate,
    ppo_update,
)
from mouse_cat.learning.vector_env import CompletedEpisode, VectorMouseCatEnv


@dataclass(frozen=True, slots=True)
class TrainingRow:
    iteration: int
    decision_transitions: int
    curriculum_progress: float
    radius_min: float
    radius_max: float
    relative_angle_max: float
    shaping_multiplier: float
    completed_episodes: int
    mouse_win_rate: float
    capture_rate: float
    block_rate: float
    mean_terminal_time: float
    mean_mouse_return: float
    mean_cat_return: float
    mouse_policy_loss: float
    mouse_value_loss: float
    mouse_entropy: float
    mouse_kl: float
    cat_policy_loss: float
    cat_value_loss: float
    cat_entropy: float
    cat_kl: float
    elapsed_seconds: float


class SelfPlayTrainer:
    def __init__(
        self,
        game: GameConfig,
        config: SelfPlayConfig,
        output_dir: str | Path,
    ) -> None:
        self.game = game
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = self._choose_device(config.device)
        self._seed_everything(config.seed)
        self.rng = np.random.default_rng(config.seed + 99)
        self.env = VectorMouseCatEnv(game, config)
        self.mouse = ActorCritic(
            self.env.mouse_observation_size,
            self.env.critic_state_size,
            2,
            config.hidden_size,
            config.initial_log_std,
        ).to(self.device)
        self.cat = ActorCritic(
            self.env.cat_observation_size,
            self.env.critic_state_size,
            1,
            config.hidden_size,
            config.initial_log_std,
        ).to(self.device)
        self.mouse_optimizer = torch.optim.Adam(
            self.mouse.parameters(), lr=config.learning_rate, eps=1e-5
        )
        self.cat_optimizer = torch.optim.Adam(
            self.cat.parameters(), lr=config.learning_rate, eps=1e-5
        )
        self.rows: list[TrainingRow] = []

    @staticmethod
    def _choose_device(requested: str) -> torch.device:
        if requested.startswith("cuda") and not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device(requested)

    @staticmethod
    def _seed_everything(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def train(self) -> list[TrainingRow]:
        mouse_observation, cat_observation, critic_state = self.env.observations()
        started = time.perf_counter()
        total_transitions = 0

        for iteration in range(1, self.config.iterations + 1):
            curriculum_progress = min(
                iteration / self.config.curriculum_iterations, 1.0
            )
            self.env.set_curriculum(curriculum_progress)
            (
                mouse_rollout,
                cat_rollout,
                completed,
                mouse_observation,
                cat_observation,
                critic_state,
            ) = self._collect_rollout(
                mouse_observation, cat_observation, critic_state
            )
            mouse_metrics = ppo_update(
                self.mouse,
                self.mouse_optimizer,
                mouse_rollout,
                self.config,
                self.rng,
            )
            cat_metrics = ppo_update(
                self.cat,
                self.cat_optimizer,
                cat_rollout,
                self.config,
                self.rng,
            )
            total_transitions += self.config.num_envs * self.config.rollout_steps
            row = self._make_training_row(
                iteration,
                total_transitions,
                curriculum_progress,
                completed,
                mouse_metrics,
                cat_metrics,
                time.perf_counter() - started,
            )
            self.rows.append(row)
            self._write_history()
            if iteration % self.config.log_interval == 0:
                print(
                    f"iter={iteration:03d} episodes={row.completed_episodes:4d} "
                    f"mouse_win={row.mouse_win_rate:.3f} "
                    f"capture={row.capture_rate:.3f} block={row.block_rate:.3f} "
                    f"r=[{row.radius_min:.2f},{row.radius_max:.2f}] "
                    f"angle={row.relative_angle_max:.2f} "
                    f"shape={row.shaping_multiplier:.2f} "
                    f"elapsed={row.elapsed_seconds:.1f}s",
                    flush=True,
                )
            if iteration % self.config.checkpoint_interval == 0:
                self.save_checkpoint(f"iteration_{iteration:04d}.pt", iteration)

        self.save_checkpoint("final.pt", self.config.iterations)
        return self.rows

    def _collect_rollout(
        self,
        mouse_observation: np.ndarray,
        cat_observation: np.ndarray,
        critic_state: np.ndarray,
    ) -> tuple[
        RolloutTensors,
        RolloutTensors,
        list[CompletedEpisode],
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        storage: dict[str, list[torch.Tensor]] = {
            name: []
            for name in (
                "mouse_observation",
                "cat_observation",
                "critic_state",
                "mouse_action",
                "cat_action",
                "mouse_log_probability",
                "cat_log_probability",
                "mouse_value",
                "cat_value",
                "mouse_reward",
                "cat_reward",
                "done",
            )
        }
        completed: list[CompletedEpisode] = []

        for _ in range(self.config.rollout_steps):
            mouse_obs_tensor = torch.as_tensor(
                mouse_observation, device=self.device, dtype=torch.float32
            )
            cat_obs_tensor = torch.as_tensor(
                cat_observation, device=self.device, dtype=torch.float32
            )
            state_tensor = torch.as_tensor(
                critic_state, device=self.device, dtype=torch.float32
            )
            with torch.no_grad():
                mouse_action, mouse_log_probability, mouse_value = self.mouse.act(
                    mouse_obs_tensor, state_tensor
                )
                cat_action, cat_log_probability, cat_value = self.cat.act(
                    cat_obs_tensor, state_tensor
                )
            step = self.env.step(
                mouse_action.cpu().numpy(), cat_action.cpu().numpy()
            )

            storage["mouse_observation"].append(mouse_obs_tensor)
            storage["cat_observation"].append(cat_obs_tensor)
            storage["critic_state"].append(state_tensor)
            storage["mouse_action"].append(mouse_action)
            storage["cat_action"].append(cat_action)
            storage["mouse_log_probability"].append(mouse_log_probability)
            storage["cat_log_probability"].append(cat_log_probability)
            storage["mouse_value"].append(mouse_value)
            storage["cat_value"].append(cat_value)
            storage["mouse_reward"].append(
                torch.as_tensor(step.mouse_reward, device=self.device)
            )
            storage["cat_reward"].append(
                torch.as_tensor(step.cat_reward, device=self.device)
            )
            storage["done"].append(
                torch.as_tensor(step.done, device=self.device, dtype=torch.float32)
            )
            completed.extend(step.completed)
            mouse_observation = step.mouse_observation
            cat_observation = step.cat_observation
            critic_state = step.critic_state

        next_state = torch.as_tensor(
            critic_state, device=self.device, dtype=torch.float32
        )
        with torch.no_grad():
            mouse_last_value = self.mouse.value(next_state)
            cat_last_value = self.cat.value(next_state)

        tensors = {name: torch.stack(values) for name, values in storage.items()}
        mouse_advantage, mouse_return = generalized_advantage_estimate(
            tensors["mouse_reward"],
            tensors["mouse_value"],
            tensors["done"],
            mouse_last_value,
            self.config.gamma,
            self.config.gae_lambda,
        )
        cat_advantage, cat_return = generalized_advantage_estimate(
            tensors["cat_reward"],
            tensors["cat_value"],
            tensors["done"],
            cat_last_value,
            self.config.gamma,
            self.config.gae_lambda,
        )
        mouse_rollout = RolloutTensors(
            observation=tensors["mouse_observation"],
            critic_state=tensors["critic_state"],
            action=tensors["mouse_action"],
            old_log_probability=tensors["mouse_log_probability"],
            old_value=tensors["mouse_value"],
            advantage=mouse_advantage,
            return_=mouse_return,
        )
        cat_rollout = RolloutTensors(
            observation=tensors["cat_observation"],
            critic_state=tensors["critic_state"],
            action=tensors["cat_action"],
            old_log_probability=tensors["cat_log_probability"],
            old_value=tensors["cat_value"],
            advantage=cat_advantage,
            return_=cat_return,
        )
        return (
            mouse_rollout,
            cat_rollout,
            completed,
            mouse_observation,
            cat_observation,
            critic_state,
        )

    def _make_training_row(
        self,
        iteration: int,
        transitions: int,
        curriculum_progress: float,
        completed: list[CompletedEpisode],
        mouse_metrics: PPOMetrics,
        cat_metrics: PPOMetrics,
        elapsed: float,
    ) -> TrainingRow:
        count = len(completed)
        if count:
            mouse_win_rate = np.mean([item.winner == "mouse" for item in completed])
            capture_rate = np.mean([item.reason == 2 for item in completed])
            block_rate = np.mean([item.reason == 3 for item in completed])
            mean_time = np.mean([item.terminal_time for item in completed])
            mean_return = np.mean([item.shaped_mouse_return for item in completed])
            mean_cat_return = np.mean([item.shaped_cat_return for item in completed])
        else:
            mouse_win_rate = capture_rate = block_rate = mean_time = mean_return = 0.0
            mean_cat_return = 0.0
        return TrainingRow(
            iteration=iteration,
            decision_transitions=transitions,
            curriculum_progress=curriculum_progress,
            radius_min=self.env.radius_min,
            radius_max=self.env.radius_max,
            relative_angle_max=self.env.relative_angle_max,
            shaping_multiplier=self.env.shaping_multiplier,
            completed_episodes=count,
            mouse_win_rate=float(mouse_win_rate),
            capture_rate=float(capture_rate),
            block_rate=float(block_rate),
            mean_terminal_time=float(mean_time),
            mean_mouse_return=float(mean_return),
            mean_cat_return=float(mean_cat_return),
            mouse_policy_loss=mouse_metrics.policy_loss,
            mouse_value_loss=mouse_metrics.value_loss,
            mouse_entropy=mouse_metrics.entropy,
            mouse_kl=mouse_metrics.approximate_kl,
            cat_policy_loss=cat_metrics.policy_loss,
            cat_value_loss=cat_metrics.value_loss,
            cat_entropy=cat_metrics.entropy,
            cat_kl=cat_metrics.approximate_kl,
            elapsed_seconds=elapsed,
        )

    def _write_history(self) -> None:
        path = self.output_dir / "training.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            fieldnames = list(asdict(self.rows[0]))
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            for row in self.rows:
                writer.writerow(asdict(row))

    def save_checkpoint(self, filename: str, iteration: int) -> Path:
        path = self.output_dir / "checkpoints" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "iteration": iteration,
                "game_config": self.game.to_dict(),
                "self_play_config": asdict(self.config),
                "mouse_model": self.mouse.state_dict(),
                "cat_model": self.cat.state_dict(),
                "mouse_optimizer": self.mouse_optimizer.state_dict(),
                "cat_optimizer": self.cat_optimizer.state_dict(),
            },
            path,
        )
        return path
