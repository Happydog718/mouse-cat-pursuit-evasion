from __future__ import annotations

from dataclasses import dataclass
from collections import defaultdict

import numpy as np


@dataclass(frozen=True, slots=True)
class SeedEvaluationRow:
    seed: int
    horizon: float
    mouse_policy: str
    cat_policy: str
    episodes: int
    escape_rate: float
    capture_rate: float
    block_rate: float
    mean_terminal_stamina: float = float("nan")
    mean_minimum_stamina: float = float("nan")
    mean_exhausted_fraction: float = float("nan")
    mean_exhaustion_count: float = float("nan")
    burst_use_rate: float = float("nan")
    mean_burst_activation_time: float = float("nan")
    mean_cat_burst_fraction: float = float("nan")
    mean_cat_weak_fraction: float = float("nan")


@dataclass(frozen=True, slots=True)
class AggregateEvaluationRow:
    horizon: float
    mouse_policy: str
    cat_policy: str
    seeds: int
    total_episodes: int
    mean_escape_rate: float
    std_escape_rate: float
    mean_capture_rate: float
    std_capture_rate: float
    mean_block_rate: float
    std_block_rate: float
    mean_terminal_stamina: float
    std_terminal_stamina: float
    mean_minimum_stamina: float
    std_minimum_stamina: float
    mean_exhausted_fraction: float
    std_exhausted_fraction: float
    mean_exhaustion_count: float
    std_exhaustion_count: float
    mean_burst_use_rate: float
    std_burst_use_rate: float
    mean_burst_activation_time: float
    std_burst_activation_time: float
    mean_cat_burst_fraction: float
    std_cat_burst_fraction: float
    mean_cat_weak_fraction: float
    std_cat_weak_fraction: float


def _mean_and_std(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return float("nan"), float("nan")
    ddof = 1 if finite.size > 1 else 0
    return float(np.mean(finite)), float(np.std(finite, ddof=ddof))


def summarize_seed_evaluations(
    rows: list[SeedEvaluationRow],
) -> list[AggregateEvaluationRow]:
    if not rows:
        raise ValueError("seed evaluation rows cannot be empty")
    grouped: dict[tuple[float, str, str], list[SeedEvaluationRow]] = defaultdict(list)
    for row in rows:
        grouped[(row.horizon, row.mouse_policy, row.cat_policy)].append(row)

    output: list[AggregateEvaluationRow] = []
    for (horizon, mouse_policy, cat_policy), selected in sorted(grouped.items()):
        seeds = [row.seed for row in selected]
        if len(seeds) != len(set(seeds)):
            raise ValueError(f"duplicate seed for {mouse_policy} vs {cat_policy} at {horizon}")
        escape = np.asarray([row.escape_rate for row in selected], dtype=np.float64)
        capture = np.asarray([row.capture_rate for row in selected], dtype=np.float64)
        block = np.asarray([row.block_rate for row in selected], dtype=np.float64)
        ddof = 1 if len(selected) > 1 else 0
        terminal_stamina = _mean_and_std(
            [row.mean_terminal_stamina for row in selected]
        )
        minimum_stamina = _mean_and_std(
            [row.mean_minimum_stamina for row in selected]
        )
        exhausted_fraction = _mean_and_std(
            [row.mean_exhausted_fraction for row in selected]
        )
        exhaustion_count = _mean_and_std(
            [row.mean_exhaustion_count for row in selected]
        )
        burst_use_rate = _mean_and_std([row.burst_use_rate for row in selected])
        burst_activation_time = _mean_and_std(
            [row.mean_burst_activation_time for row in selected]
        )
        cat_burst_fraction = _mean_and_std(
            [row.mean_cat_burst_fraction for row in selected]
        )
        cat_weak_fraction = _mean_and_std(
            [row.mean_cat_weak_fraction for row in selected]
        )
        output.append(
            AggregateEvaluationRow(
                horizon=horizon,
                mouse_policy=mouse_policy,
                cat_policy=cat_policy,
                seeds=len(selected),
                total_episodes=sum(row.episodes for row in selected),
                mean_escape_rate=float(np.mean(escape)),
                std_escape_rate=float(np.std(escape, ddof=ddof)),
                mean_capture_rate=float(np.mean(capture)),
                std_capture_rate=float(np.std(capture, ddof=ddof)),
                mean_block_rate=float(np.mean(block)),
                std_block_rate=float(np.std(block, ddof=ddof)),
                mean_terminal_stamina=terminal_stamina[0],
                std_terminal_stamina=terminal_stamina[1],
                mean_minimum_stamina=minimum_stamina[0],
                std_minimum_stamina=minimum_stamina[1],
                mean_exhausted_fraction=exhausted_fraction[0],
                std_exhausted_fraction=exhausted_fraction[1],
                mean_exhaustion_count=exhaustion_count[0],
                std_exhaustion_count=exhaustion_count[1],
                mean_burst_use_rate=burst_use_rate[0],
                std_burst_use_rate=burst_use_rate[1],
                mean_burst_activation_time=burst_activation_time[0],
                std_burst_activation_time=burst_activation_time[1],
                mean_cat_burst_fraction=cat_burst_fraction[0],
                std_cat_burst_fraction=cat_burst_fraction[1],
                mean_cat_weak_fraction=cat_weak_fraction[0],
                std_cat_weak_fraction=cat_weak_fraction[1],
            )
        )
    return output
