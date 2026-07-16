from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, replace
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import yaml

from mouse_cat.core.config import GameConfig
from mouse_cat.core.geometry import wrap_angle
from mouse_cat.env.simulator import MouseCatEnv
from mouse_cat.experiments.match import run_episode
from mouse_cat.experiments.policy_factory import (
    CAT_POLICY_NAMES,
    MOUSE_POLICY_NAMES,
    make_cat_policy,
    make_mouse_policy,
)


@dataclass(frozen=True, slots=True)
class SweepConfig:
    mouse_policy: str = "orbit-dash"
    cat_policy: str = "intercept"
    mouse_speed: float = 0.24
    speed_ratios: tuple[float, ...] = (1.5, 2.5, 3.5, 4.5, 5.5)
    initial_radii: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6)
    relative_angles: tuple[float, ...] = (
        0.0,
        math.pi / 4.0,
        math.pi / 2.0,
        3.0 * math.pi / 4.0,
        math.pi,
    )
    repetitions: int = 3
    seed: int = 20260716
    angle_jitter: float = 0.03
    radius_jitter: float = 0.01
    convergence_dt: tuple[float, ...] = (0.04, 0.02, 0.01, 0.005)
    convergence_speed_ratio: float = 3.5
    convergence_initial_radius: float = 0.2
    convergence_relative_angle: float = math.pi / 2.0

    def __post_init__(self) -> None:
        if self.mouse_policy not in MOUSE_POLICY_NAMES:
            raise ValueError(f"unknown mouse policy {self.mouse_policy!r}")
        if self.cat_policy not in CAT_POLICY_NAMES:
            raise ValueError(f"unknown cat policy {self.cat_policy!r}")
        if not math.isfinite(self.mouse_speed) or self.mouse_speed <= 0:
            raise ValueError("mouse_speed must be positive")
        if self.repetitions <= 0:
            raise ValueError("repetitions must be positive")
        if not self.speed_ratios or any(value <= 0 for value in self.speed_ratios):
            raise ValueError("speed_ratios must contain positive values")
        if not self.initial_radii or any(value < 0 for value in self.initial_radii):
            raise ValueError("initial_radii must contain nonnegative values")
        if not self.relative_angles:
            raise ValueError("relative_angles cannot be empty")
        if self.angle_jitter < 0 or self.radius_jitter < 0:
            raise ValueError("jitter values must be nonnegative")
        if not self.convergence_dt or any(value <= 0 for value in self.convergence_dt):
            raise ValueError("convergence_dt must contain positive values")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "SweepConfig":
        data = dict(values)
        for key in (
            "speed_ratios",
            "initial_radii",
            "relative_angles",
            "convergence_dt",
        ):
            if key in data:
                data[key] = tuple(float(value) for value in data[key])
        return cls(**data)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SweepConfig":
        with Path(path).open("r", encoding="utf-8") as stream:
            values = yaml.safe_load(stream) or {}
        if not isinstance(values, Mapping):
            raise ValueError("sweep configuration root must be a mapping")
        return cls.from_mapping(values)

    @property
    def trial_count(self) -> int:
        return (
            len(self.speed_ratios)
            * len(self.initial_radii)
            * len(self.relative_angles)
            * self.repetitions
        )


@dataclass(frozen=True, slots=True)
class SweepRow:
    trial_id: int
    seed: int
    mouse_policy: str
    cat_policy: str
    mouse_speed: float
    cat_linear_speed: float
    cat_angular_speed: float
    speed_ratio: float
    nominal_initial_radius: float
    actual_initial_radius: float
    mouse_initial_angle: float
    nominal_relative_angle: float
    actual_relative_angle: float
    cat_initial_angle: float
    winner: str
    termination_reason: str
    terminal_time: float
    terminal_angular_separation: float | None
    step_count: int


@dataclass(frozen=True, slots=True)
class SweepSummaryRow:
    mouse_policy: str
    cat_policy: str
    speed_ratio: float
    initial_radius: float
    trials: int
    mouse_wins: int
    cat_wins: int
    mouse_win_rate: float
    mean_terminal_time: float
    mean_terminal_separation: float | None


def run_sweep(base: GameConfig, sweep: SweepConfig) -> list[SweepRow]:
    if max(sweep.initial_radii) + sweep.radius_jitter >= base.radius:
        raise ValueError("initial radius plus jitter must remain inside the pool")
    rng = np.random.default_rng(sweep.seed)
    rows: list[SweepRow] = []
    trial_id = 0

    for speed_ratio in sweep.speed_ratios:
        cat_linear_speed = speed_ratio * sweep.mouse_speed
        cat_angular_speed = cat_linear_speed / base.radius
        for nominal_radius in sweep.initial_radii:
            for nominal_relative_angle in sweep.relative_angles:
                for _ in range(sweep.repetitions):
                    trial_seed = int(rng.integers(0, np.iinfo(np.int32).max))
                    absolute_angle = float(rng.uniform(-math.pi, math.pi))
                    radius_offset = float(
                        rng.uniform(-sweep.radius_jitter, sweep.radius_jitter)
                    )
                    actual_radius = min(
                        max(nominal_radius + radius_offset, 0.0),
                        base.radius - 1e-6,
                    )
                    relative_offset = float(
                        rng.uniform(-sweep.angle_jitter, sweep.angle_jitter)
                    )
                    actual_relative_angle = wrap_angle(
                        nominal_relative_angle + relative_offset
                    )
                    mouse_position = (
                        actual_radius * math.cos(absolute_angle),
                        actual_radius * math.sin(absolute_angle),
                    )
                    cat_angle = wrap_angle(absolute_angle + actual_relative_angle)
                    config = replace(
                        base,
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
                        seed=trial_seed,
                    )
                    result = trace.result
                    if result is None:
                        raise RuntimeError("sweep episode ended without a result")
                    rows.append(
                        SweepRow(
                            trial_id=trial_id,
                            seed=trial_seed,
                            mouse_policy=sweep.mouse_policy,
                            cat_policy=sweep.cat_policy,
                            mouse_speed=sweep.mouse_speed,
                            cat_linear_speed=cat_linear_speed,
                            cat_angular_speed=cat_angular_speed,
                            speed_ratio=speed_ratio,
                            nominal_initial_radius=nominal_radius,
                            actual_initial_radius=actual_radius,
                            mouse_initial_angle=absolute_angle,
                            nominal_relative_angle=nominal_relative_angle,
                            actual_relative_angle=actual_relative_angle,
                            cat_initial_angle=cat_angle,
                            winner=result.winner,
                            termination_reason=result.reason.value,
                            terminal_time=result.terminal_time,
                            terminal_angular_separation=result.angular_separation,
                            step_count=trace.states[-1].step_count,
                        )
                    )
                    trial_id += 1
    return rows


def summarize_sweep(rows: Iterable[SweepRow]) -> list[SweepSummaryRow]:
    groups: dict[tuple[str, str, float, float], list[SweepRow]] = {}
    for row in rows:
        key = (
            row.mouse_policy,
            row.cat_policy,
            row.speed_ratio,
            row.nominal_initial_radius,
        )
        groups.setdefault(key, []).append(row)

    summaries: list[SweepSummaryRow] = []
    for key, group in sorted(groups.items(), key=lambda item: item[0][2:]):
        mouse_wins = sum(row.winner == "mouse" for row in group)
        separations = [
            row.terminal_angular_separation
            for row in group
            if row.terminal_angular_separation is not None
        ]
        summaries.append(
            SweepSummaryRow(
                mouse_policy=key[0],
                cat_policy=key[1],
                speed_ratio=key[2],
                initial_radius=key[3],
                trials=len(group),
                mouse_wins=mouse_wins,
                cat_wins=len(group) - mouse_wins,
                mouse_win_rate=mouse_wins / len(group),
                mean_terminal_time=float(np.mean([row.terminal_time for row in group])),
                mean_terminal_separation=(
                    float(np.mean(separations)) if separations else None
                ),
            )
        )
    return summaries


def write_dataclass_csv(rows: Iterable[object], path: str | Path) -> None:
    materialized = list(rows)
    if not materialized:
        raise ValueError("cannot write an empty CSV")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    first = asdict(materialized[0])
    with destination.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first))
        writer.writeheader()
        for row in materialized:
            writer.writerow(asdict(row))

