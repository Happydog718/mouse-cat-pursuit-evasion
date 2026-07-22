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
    horizon: float
    mouse_policy: str
    cat_policy: str
    episodes: int
    escapes: int
    captures: int
    blocks: int
    escape_rate: float
    capture_rate: float
    block_rate: float
    mean_escape_time: float | None
    mean_capture_time: float | None
    mean_terminal_stamina: float
    mean_minimum_stamina: float
    mean_exhausted_fraction: float
    mean_exhaustion_count: float
    mean_speed_cost: float
    mean_acceleration_cost: float
    mean_turning_cost: float
    mean_recovery: float
    burst_use_rate: float
    mean_burst_activation_time: float
    mean_invalid_burst_requests: float
    mean_cat_normal_fraction: float
    mean_cat_burst_fraction: float
    mean_cat_weak_fraction: float
    mean_cat_cooldown_fraction: float


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    *,
    episodes: int,
    seed: int,
    device: str | torch.device = "cpu",
    horizons: tuple[float, ...] | None = None,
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
    selected_horizons = horizons or training.evaluation_horizons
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
            horizon,
        )
        for horizon in selected_horizons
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
    horizon: float,
) -> EvaluationRow:
    rng = np.random.default_rng(seed)
    winners: list[str] = []
    reasons: list[str] = []
    terminal_times: list[float] = []
    terminal_stamina: list[float] = []
    minimum_stamina: list[float] = []
    exhausted_fraction: list[float] = []
    exhaustion_count: list[int] = []
    speed_cost: list[float] = []
    acceleration_cost: list[float] = []
    turning_cost: list[float] = []
    recovery: list[float] = []
    burst_used: list[bool] = []
    burst_activation_times: list[float] = []
    invalid_burst_requests: list[int] = []
    cat_mode_fractions: list[np.ndarray] = []

    for episode in range(episodes):
        radius = math.sqrt(float(rng.uniform(0.0, 0.9**2))) * base.radius
        mouse_angle = float(rng.uniform(-math.pi, math.pi))
        cat_angle = float(rng.uniform(-math.pi, math.pi))
        config = replace(
            base,
            max_time=horizon,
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
        terminal_stamina.append(trace.states[-1].mouse.stamina)
        minimum_stamina.append(
            min(state.mouse.stamina for state in trace.states)
        )
        exhausted_time = sum(
            transition.mouse_exhausted_duration
            for transition in trace.transitions
        )
        exhausted_fraction.append(
            exhausted_time / max(result.terminal_time, 1e-12)
        )
        exhaustion_count.append(
            sum(
                transition.mouse_exhaustion_event
                for transition in trace.transitions
            )
        )
        speed_cost.append(
            sum(transition.mouse_speed_cost for transition in trace.transitions)
        )
        acceleration_cost.append(
            sum(
                transition.mouse_acceleration_cost
                for transition in trace.transitions
            )
        )
        turning_cost.append(
            sum(transition.mouse_turning_cost for transition in trace.transitions)
        )
        recovery.append(
            sum(transition.mouse_recovery for transition in trace.transitions)
        )
        activations = [
            transition.state_before.time
            for transition in trace.transitions
            if transition.cat_burst_activated
        ]
        burst_used.append(bool(activations))
        if activations:
            burst_activation_times.append(activations[0])
        invalid_burst_requests.append(
            sum(
                transition.cat_invalid_burst_request
                for transition in trace.transitions
            )
        )
        mode_time = np.sum(
            [transition.cat_mode_durations for transition in trace.transitions],
            axis=0,
        )
        cat_mode_fractions.append(mode_time / max(result.terminal_time, 1e-12))

    escapes = sum(winner == "mouse" for winner in winners)
    captures = sum(reason == "mouse_captured" for reason in reasons)
    blocks = sum(reason == "time_limit" for reason in reasons)
    escape_times = [
        time for time, reason in zip(terminal_times, reasons) if reason == "mouse_escaped"
    ]
    capture_times = [
        time for time, reason in zip(terminal_times, reasons) if reason == "mouse_captured"
    ]
    return EvaluationRow(
        horizon=horizon,
        mouse_policy=mouse_name,
        cat_policy=cat_name,
        episodes=episodes,
        escapes=escapes,
        captures=captures,
        blocks=blocks,
        escape_rate=escapes / episodes,
        capture_rate=captures / episodes,
        block_rate=blocks / episodes,
        mean_escape_time=float(np.mean(escape_times)) if escape_times else None,
        mean_capture_time=float(np.mean(capture_times)) if capture_times else None,
        mean_terminal_stamina=float(np.mean(terminal_stamina)),
        mean_minimum_stamina=float(np.mean(minimum_stamina)),
        mean_exhausted_fraction=float(np.mean(exhausted_fraction)),
        mean_exhaustion_count=float(np.mean(exhaustion_count)),
        mean_speed_cost=float(np.mean(speed_cost)),
        mean_acceleration_cost=float(np.mean(acceleration_cost)),
        mean_turning_cost=float(np.mean(turning_cost)),
        mean_recovery=float(np.mean(recovery)),
        burst_use_rate=float(np.mean(burst_used)),
        mean_burst_activation_time=(
            float(np.mean(burst_activation_times))
            if burst_activation_times
            else float("nan")
        ),
        mean_invalid_burst_requests=float(np.mean(invalid_burst_requests)),
        mean_cat_normal_fraction=float(np.mean(cat_mode_fractions, axis=0)[0]),
        mean_cat_burst_fraction=float(np.mean(cat_mode_fractions, axis=0)[1]),
        mean_cat_weak_fraction=float(np.mean(cat_mode_fractions, axis=0)[2]),
        mean_cat_cooldown_fraction=float(np.mean(cat_mode_fractions, axis=0)[3]),
    )
