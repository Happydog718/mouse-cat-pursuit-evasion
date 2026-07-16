from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path

import numpy as np
import torch

from mouse_cat.core.config import GameConfig
from mouse_cat.env.simulator import MouseCatEnv
from mouse_cat.experiments.match import run_episode
from mouse_cat.experiments.policy_factory import make_cat_policy, make_mouse_policy
from mouse_cat.learning.checkpoint import load_checkpoint_models
from mouse_cat.learning.policies import LearnedCatPolicy, LearnedMousePolicy


@dataclass(frozen=True, slots=True)
class EvaluationRow:
    mouse_policy: str
    cat_policy: str
    episodes: int
    mouse_wins: int
    captures: int
    timeouts: int
    mouse_win_rate: float
    capture_rate: float
    timeout_rate: float
    mean_terminal_time: float


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    *,
    episodes: int,
    seed: int,
    device: str | torch.device = "cpu",
) -> tuple[list[EvaluationRow], GameConfig]:
    game, training, mouse_model, cat_model, _ = load_checkpoint_models(
        checkpoint_path, device=device
    )
    matchups = (
        ("learned", "learned"),
        ("learned", "intercept"),
        ("orbit-dash", "learned"),
        ("orbit-dash", "intercept"),
    )
    rows = [
        _evaluate_matchup(
            game,
            mouse_model,
            cat_model,
            mouse_name,
            cat_name,
            episodes,
            seed + 1000 * index,
            device,
            training.action_repeat,
        )
        for index, (mouse_name, cat_name) in enumerate(matchups)
    ]
    return rows, game


def _evaluate_matchup(
    base: GameConfig,
    mouse_model: ActorCritic,
    cat_model: ActorCritic,
    mouse_name: str,
    cat_name: str,
    episodes: int,
    seed: int,
    device: str | torch.device,
    action_repeat: int,
) -> EvaluationRow:
    rng = np.random.default_rng(seed)
    winners: list[str] = []
    reasons: list[str] = []
    terminal_times: list[float] = []

    for episode in range(episodes):
        radius = math.sqrt(float(rng.uniform(0.0, 0.9**2))) * base.radius
        mouse_angle = float(rng.uniform(-math.pi, math.pi))
        cat_angle = float(rng.uniform(-math.pi, math.pi))
        config = replace(
            base,
            initial_mouse_position=(
                radius * math.cos(mouse_angle),
                radius * math.sin(mouse_angle),
            ),
            initial_mouse_velocity=(0.0, 0.0),
            initial_cat_angle=cat_angle,
        )
        mouse_policy = (
            LearnedMousePolicy(
                mouse_model, config, device=device, action_repeat=action_repeat
            )
            if mouse_name == "learned"
            else make_mouse_policy(mouse_name, config)
        )
        cat_policy = (
            LearnedCatPolicy(
                cat_model, config, device=device, action_repeat=action_repeat
            )
            if cat_name == "learned"
            else make_cat_policy(cat_name, config)
        )
        trace = run_episode(
            MouseCatEnv(config), mouse_policy, cat_policy, seed=seed + episode
        )
        result = trace.result
        if result is None:
            raise RuntimeError("evaluation episode ended without a result")
        winners.append(result.winner)
        reasons.append(result.reason.value)
        terminal_times.append(result.terminal_time)

    mouse_wins = sum(winner == "mouse" for winner in winners)
    captures = sum(reason == "mouse_captured" for reason in reasons)
    timeouts = sum(reason == "time_limit" for reason in reasons)
    return EvaluationRow(
        mouse_policy=mouse_name,
        cat_policy=cat_name,
        episodes=episodes,
        mouse_wins=mouse_wins,
        captures=captures,
        timeouts=timeouts,
        mouse_win_rate=mouse_wins / episodes,
        capture_rate=captures / episodes,
        timeout_rate=timeouts / episodes,
        mean_terminal_time=float(np.mean(terminal_times)),
    )
