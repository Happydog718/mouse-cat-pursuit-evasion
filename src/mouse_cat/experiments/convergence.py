from __future__ import annotations

from dataclasses import dataclass, replace
import math

from mouse_cat.core.config import GameConfig
from mouse_cat.core.geometry import wrap_angle
from mouse_cat.env.simulator import MouseCatEnv
from mouse_cat.experiments.match import run_episode
from mouse_cat.experiments.policy_factory import make_cat_policy, make_mouse_policy
from mouse_cat.experiments.sweep import SweepConfig


@dataclass(frozen=True, slots=True)
class ConvergenceRow:
    dt: float
    winner: str
    termination_reason: str
    terminal_time: float
    terminal_angular_separation: float | None
    step_count: int
    terminal_time_error_vs_finest: float = 0.0
    terminal_separation_error_vs_finest: float | None = None


def run_convergence(base: GameConfig, sweep: SweepConfig) -> list[ConvergenceRow]:
    angle = 0.0
    radius = sweep.convergence_initial_radius
    mouse_position = (radius * math.cos(angle), radius * math.sin(angle))
    cat_angle = wrap_angle(angle + sweep.convergence_relative_angle)
    cat_angular_speed = (
        sweep.convergence_speed_ratio * sweep.mouse_speed / base.radius
    )
    raw: list[ConvergenceRow] = []

    for dt in sorted(sweep.convergence_dt, reverse=True):
        config = replace(
            base,
            dt=dt,
            mouse_max_speed=sweep.mouse_speed,
            cat_max_angular_speed=cat_angular_speed,
            initial_mouse_position=mouse_position,
            initial_mouse_velocity=(0.0, 0.0),
            initial_cat_angle=cat_angle,
        )
        env = MouseCatEnv(config)
        trace = run_episode(
            env,
            make_mouse_policy(sweep.mouse_policy, config),
            make_cat_policy(sweep.cat_policy, config),
            seed=sweep.seed,
        )
        result = trace.result
        if result is None:
            raise RuntimeError("convergence episode ended without a result")
        raw.append(
            ConvergenceRow(
                dt=dt,
                winner=result.winner,
                termination_reason=result.reason.value,
                terminal_time=result.terminal_time,
                terminal_angular_separation=result.angular_separation,
                step_count=trace.states[-1].step_count,
            )
        )

    finest = min(raw, key=lambda row: row.dt)
    return [
        replace(
            row,
            terminal_time_error_vs_finest=abs(row.terminal_time - finest.terminal_time),
            terminal_separation_error_vs_finest=(
                None
                if row.terminal_angular_separation is None
                or finest.terminal_angular_separation is None
                else abs(
                    row.terminal_angular_separation
                    - finest.terminal_angular_separation
                )
            ),
        )
        for row in raw
    ]

