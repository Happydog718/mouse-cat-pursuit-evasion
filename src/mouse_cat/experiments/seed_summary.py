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
            )
        )
    return output
