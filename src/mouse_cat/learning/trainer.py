from __future__ import annotations

import copy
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


CURRENT_VS_CURRENT = 0
CURRENT_MOUSE_VS_HISTORY_CAT = 1
HISTORY_MOUSE_VS_CURRENT_CAT = 2


@dataclass(frozen=True, slots=True)
class TrainingRow:
    iteration: int
    decision_transitions: int
    curriculum_progress: float
    radius_min: float
    radius_max: float
    relative_angle_max: float
    shaping_multiplier: float
    history_pool_size: int
    mouse_history_opponent_fraction: float
    cat_history_opponent_fraction: float
    completed_episodes: int
    mouse_win_rate: float
    capture_rate: float
    block_rate: float
    mean_terminal_time: float
    mean_mouse_return: float
    mean_cat_return: float
    mean_terminal_stamina: float
    mean_minimum_stamina: float
    mean_exhausted_fraction: float
    mean_exhaustion_count: float
    mean_speed_cost: float
    mean_acceleration_cost: float
    mean_turning_cost: float
    mean_recovery: float
    mean_burst_use_rate: float
    mean_burst_activation_time: float
    mean_invalid_burst_requests: float
    mean_cat_normal_fraction: float
    mean_cat_burst_fraction: float
    mean_cat_weak_fraction: float
    mean_cat_cooldown_fraction: float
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
            binary_action_size=1 if game.cat_burst.enabled else 0,
        ).to(self.device)
        self.mouse_optimizer = torch.optim.Adam(
            self.mouse.parameters(), lr=config.learning_rate, eps=1e-5
        )
        self.cat_optimizer = torch.optim.Adam(
            self.cat.parameters(), lr=config.learning_rate, eps=1e-5
        )
        self.mouse_history: list[ActorCritic] = []
        self.cat_history: list[ActorCritic] = []
        self.opponent_mode = np.full(
            config.num_envs, CURRENT_VS_CURRENT, dtype=np.int8
        )
        self.mouse_history_index = np.full(config.num_envs, -1, dtype=np.int16)
        self.cat_history_index = np.full(config.num_envs, -1, dtype=np.int16)
        self.opponent_rng = np.random.default_rng(config.seed + 199)
        self.last_mouse_history_fraction = 0.0
        self.last_cat_history_fraction = 0.0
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
                    f"pool={row.history_pool_size} "
                    f"hist=[{row.mouse_history_opponent_fraction:.2f},"
                    f"{row.cat_history_opponent_fraction:.2f}] "
                    f"stam=[{row.mean_terminal_stamina:.2f},"
                    f"{row.mean_minimum_stamina:.2f}] "
                    f"exhaust={row.mean_exhausted_fraction:.2f} "
                    f"burst=[{row.mean_burst_use_rate:.2f},"
                    f"{row.mean_burst_activation_time:.2f}] "
                    f"elapsed={row.elapsed_seconds:.1f}s",
                    flush=True,
                )
            if iteration % self.config.checkpoint_interval == 0:
                self.save_checkpoint(f"iteration_{iteration:04d}.pt", iteration)
            if (
                self.config.historical_opponent_fraction > 0
                and iteration % self.config.historical_snapshot_interval == 0
            ):
                self._add_history_snapshot(iteration)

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
                "mouse_valid",
                "cat_valid",
                "mouse_history_opponent",
                "cat_history_opponent",
                "cat_action_mask",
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
                cat_action_mask = torch.as_tensor(
                    self.env.cat_action_mask(), device=self.device, dtype=torch.bool
                )
                mouse_action, mouse_log_probability, mouse_value = self.mouse.act(
                    mouse_obs_tensor, state_tensor
                )
                cat_action, cat_log_probability, cat_value = self.cat.act(
                    cat_obs_tensor, state_tensor, binary_mask=cat_action_mask
                )
                mouse_action = self._replace_with_historical_actions(
                    mouse_action,
                    mouse_obs_tensor,
                    state_tensor,
                    self.mouse_history,
                    self.mouse_history_index,
                    self.opponent_mode == HISTORY_MOUSE_VS_CURRENT_CAT,
                    None,
                )
                cat_action = self._replace_with_historical_actions(
                    cat_action,
                    cat_obs_tensor,
                    state_tensor,
                    self.cat_history,
                    self.cat_history_index,
                    self.opponent_mode == CURRENT_MOUSE_VS_HISTORY_CAT,
                    cat_action_mask,
                )
            mouse_valid = self.opponent_mode != HISTORY_MOUSE_VS_CURRENT_CAT
            cat_valid = self.opponent_mode != CURRENT_MOUSE_VS_HISTORY_CAT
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
            storage["mouse_valid"].append(
                torch.as_tensor(mouse_valid, device=self.device, dtype=torch.bool)
            )
            storage["cat_valid"].append(
                torch.as_tensor(cat_valid, device=self.device, dtype=torch.bool)
            )
            storage["mouse_history_opponent"].append(
                torch.as_tensor(
                    self.opponent_mode == CURRENT_MOUSE_VS_HISTORY_CAT,
                    device=self.device,
                    dtype=torch.bool,
                )
            )
            storage["cat_history_opponent"].append(
                torch.as_tensor(
                    self.opponent_mode == HISTORY_MOUSE_VS_CURRENT_CAT,
                    device=self.device,
                    dtype=torch.bool,
                )
            )
            storage["cat_action_mask"].append(cat_action_mask)
            completed.extend(step.completed)
            self._resample_opponents(np.flatnonzero(step.done))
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
        mouse_active = int(tensors["mouse_valid"].sum().item())
        cat_active = int(tensors["cat_valid"].sum().item())
        self.last_mouse_history_fraction = (
            float(tensors["mouse_history_opponent"].sum().item()) / mouse_active
            if mouse_active
            else 0.0
        )
        self.last_cat_history_fraction = (
            float(tensors["cat_history_opponent"].sum().item()) / cat_active
            if cat_active
            else 0.0
        )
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
            valid=tensors["mouse_valid"],
            action_mask=None,
        )
        cat_rollout = RolloutTensors(
            observation=tensors["cat_observation"],
            critic_state=tensors["critic_state"],
            action=tensors["cat_action"],
            old_log_probability=tensors["cat_log_probability"],
            old_value=tensors["cat_value"],
            advantage=cat_advantage,
            return_=cat_return,
            valid=tensors["cat_valid"],
            action_mask=(
                tensors["cat_action_mask"] if self.game.cat_burst.enabled else None
            ),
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
            terminal_stamina = np.mean(
                [item.terminal_stamina for item in completed]
            )
            minimum_stamina = np.mean(
                [item.minimum_stamina for item in completed]
            )
            exhausted_fraction = np.mean(
                [item.exhausted_fraction for item in completed]
            )
            exhaustion_count = np.mean(
                [item.exhaustion_count for item in completed]
            )
            speed_cost = np.mean([item.speed_cost for item in completed])
            acceleration_cost = np.mean(
                [item.acceleration_cost for item in completed]
            )
            turning_cost = np.mean([item.turning_cost for item in completed])
            recovery = np.mean([item.recovery for item in completed])
            burst_use_rate = np.mean([item.burst_used for item in completed])
            activation_times = [
                item.burst_activation_time
                for item in completed
                if np.isfinite(item.burst_activation_time)
            ]
            burst_activation_time = (
                np.mean(activation_times) if activation_times else float("nan")
            )
            invalid_burst_requests = np.mean(
                [item.invalid_burst_requests for item in completed]
            )
            mode_fractions = np.mean(
                [item.cat_mode_fractions for item in completed], axis=0
            )
        else:
            mouse_win_rate = capture_rate = block_rate = mean_time = mean_return = 0.0
            mean_cat_return = 0.0
            terminal_stamina = minimum_stamina = exhausted_fraction = float("nan")
            exhaustion_count = speed_cost = acceleration_cost = float("nan")
            turning_cost = recovery = float("nan")
            burst_use_rate = burst_activation_time = float("nan")
            invalid_burst_requests = float("nan")
            mode_fractions = np.full(4, float("nan"))
        return TrainingRow(
            iteration=iteration,
            decision_transitions=transitions,
            curriculum_progress=curriculum_progress,
            radius_min=self.env.radius_min,
            radius_max=self.env.radius_max,
            relative_angle_max=self.env.relative_angle_max,
            shaping_multiplier=self.env.shaping_multiplier,
            history_pool_size=len(self.mouse_history),
            mouse_history_opponent_fraction=self.last_mouse_history_fraction,
            cat_history_opponent_fraction=self.last_cat_history_fraction,
            completed_episodes=count,
            mouse_win_rate=float(mouse_win_rate),
            capture_rate=float(capture_rate),
            block_rate=float(block_rate),
            mean_terminal_time=float(mean_time),
            mean_mouse_return=float(mean_return),
            mean_cat_return=float(mean_cat_return),
            mean_terminal_stamina=float(terminal_stamina),
            mean_minimum_stamina=float(minimum_stamina),
            mean_exhausted_fraction=float(exhausted_fraction),
            mean_exhaustion_count=float(exhaustion_count),
            mean_speed_cost=float(speed_cost),
            mean_acceleration_cost=float(acceleration_cost),
            mean_turning_cost=float(turning_cost),
            mean_recovery=float(recovery),
            mean_burst_use_rate=float(burst_use_rate),
            mean_burst_activation_time=float(burst_activation_time),
            mean_invalid_burst_requests=float(invalid_burst_requests),
            mean_cat_normal_fraction=float(mode_fractions[0]),
            mean_cat_burst_fraction=float(mode_fractions[1]),
            mean_cat_weak_fraction=float(mode_fractions[2]),
            mean_cat_cooldown_fraction=float(mode_fractions[3]),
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

    def _add_history_snapshot(self, iteration: int) -> None:
        if len(self.mouse_history) >= self.config.historical_pool_max_size:
            return
        mouse = copy.deepcopy(self.mouse).eval()
        cat = copy.deepcopy(self.cat).eval()
        for model in (mouse, cat):
            for parameter in model.parameters():
                parameter.requires_grad_(False)
        self.mouse_history.append(mouse)
        self.cat_history.append(cat)
        path = self.output_dir / "opponent_pool" / f"iteration_{iteration:04d}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "iteration": iteration,
                "mouse_model": mouse.state_dict(),
                "cat_model": cat.state_dict(),
            },
            path,
        )

    def _resample_opponents(self, indices: np.ndarray) -> None:
        indices = np.asarray(indices, dtype=np.int64)
        if indices.size == 0:
            return
        fraction = self.config.historical_opponent_fraction
        if not self.mouse_history or fraction <= 0:
            self.opponent_mode[indices] = CURRENT_VS_CURRENT
            self.mouse_history_index[indices] = -1
            self.cat_history_index[indices] = -1
            return
        current_probability = (1.0 - fraction) / (1.0 + fraction)
        history_side_probability = fraction / (1.0 + fraction)
        modes = self.opponent_rng.choice(
            3,
            size=indices.size,
            p=(current_probability, history_side_probability, history_side_probability),
        )
        self.opponent_mode[indices] = modes
        self.mouse_history_index[indices] = -1
        self.cat_history_index[indices] = -1
        mouse_history = indices[modes == HISTORY_MOUSE_VS_CURRENT_CAT]
        cat_history = indices[modes == CURRENT_MOUSE_VS_HISTORY_CAT]
        if mouse_history.size:
            self.mouse_history_index[mouse_history] = self.opponent_rng.integers(
                0, len(self.mouse_history), size=mouse_history.size
            )
        if cat_history.size:
            self.cat_history_index[cat_history] = self.opponent_rng.integers(
                0, len(self.cat_history), size=cat_history.size
            )

    def _replace_with_historical_actions(
        self,
        current_action: torch.Tensor,
        observation: torch.Tensor,
        critic_state: torch.Tensor,
        history: list[ActorCritic],
        history_index: np.ndarray,
        use_history: np.ndarray,
        binary_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if not history or not np.any(use_history):
            return current_action
        output = current_action.clone()
        for snapshot_index in np.unique(history_index[use_history]):
            numpy_indices = np.flatnonzero(use_history & (history_index == snapshot_index))
            indices = torch.as_tensor(
                numpy_indices, device=self.device, dtype=torch.long
            )
            historical_action, _, _ = history[int(snapshot_index)].act(
                observation[indices],
                critic_state[indices],
                binary_mask=(None if binary_mask is None else binary_mask[indices]),
            )
            output[indices] = historical_action
        return output
