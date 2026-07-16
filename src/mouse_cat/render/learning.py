from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mouse_cat.learning.evaluation import EvaluationRow
from mouse_cat.learning.trainer import TrainingRow


def plot_training_history(
    rows: list[TrainingRow],
    *,
    output_path: str | Path | None = None,
    show: bool = False,
) -> plt.Figure:
    if not rows:
        raise ValueError("training rows cannot be empty")
    iteration = np.array([row.iteration for row in rows])
    mouse_win = np.array([row.mouse_win_rate for row in rows])
    capture = np.array([row.capture_rate for row in rows])
    blocked = np.array([row.block_rate for row in rows])
    radius_min = np.array([row.radius_min for row in rows])
    radius_max = np.array([row.radius_max for row in rows])
    relative_angle = np.array([row.relative_angle_max / np.pi for row in rows])

    figure, (axis_outcome, axis_curriculum) = plt.subplots(1, 2, figsize=(11, 4.6))
    axis_outcome.plot(iteration, mouse_win, alpha=0.35, color="tab:blue")
    axis_outcome.plot(iteration, _moving_average(mouse_win, 7), label="mouse win rate")
    axis_outcome.plot(iteration, _moving_average(capture, 7), label="capture rate")
    axis_outcome.plot(iteration, _moving_average(blocked, 7), label="hidden-horizon block rate")
    axis_outcome.set(
        xlabel="iteration",
        ylabel="episode fraction",
        ylim=(-0.03, 1.03),
        title="Self-play outcomes (moving average)",
    )
    axis_outcome.grid(alpha=0.3)
    axis_outcome.legend()

    axis_curriculum.fill_between(
        iteration, radius_min, radius_max, alpha=0.3, label="initial radius range"
    )
    axis_curriculum.plot(iteration, radius_min, color="tab:green")
    axis_curriculum.plot(iteration, radius_max, color="tab:green")
    axis_curriculum.plot(
        iteration,
        relative_angle,
        color="tab:purple",
        label="relative-angle range / pi",
    )
    axis_curriculum.set(
        xlabel="iteration",
        ylabel="normalized radius",
        ylim=(0.0, 1.0),
        title="Curriculum",
    )
    axis_curriculum.grid(alpha=0.3)
    axis_curriculum.legend()
    figure.tight_layout()
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    return figure


def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if len(values) < window:
        return values
    left = window // 2
    right = window - 1 - left
    padded = np.pad(values, (left, right), mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def plot_horizon_evaluation(
    rows: list[EvaluationRow],
    *,
    output_path: str | Path | None = None,
    show: bool = False,
) -> plt.Figure:
    if not rows:
        raise ValueError("evaluation rows cannot be empty")
    matchups = list(dict.fromkeys((row.mouse_policy, row.cat_policy) for row in rows))
    figure, axes = plt.subplots(
        1,
        len(matchups),
        figsize=(4.0 * len(matchups), 4.1),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for axis, matchup in zip(axes[0], matchups):
        selected = sorted(
            (row for row in rows if (row.mouse_policy, row.cat_policy) == matchup),
            key=lambda row: row.horizon,
        )
        horizons = [row.horizon for row in selected]
        axis.plot(horizons, [row.escape_rate for row in selected], "o-", label="escape")
        axis.plot(horizons, [row.capture_rate for row in selected], "o-", label="capture")
        axis.plot(horizons, [row.block_rate for row in selected], "o-", label="blocked")
        axis.set(
            title=f"{matchup[0]} vs {matchup[1]}",
            xlabel="hidden evaluation horizon",
            ylim=(-0.03, 1.03),
        )
        axis.grid(alpha=0.3)
    axes[0, 0].set_ylabel("episode fraction")
    axes[0, 0].legend(loc="best")
    figure.suptitle("Outcome sensitivity to the hidden evaluation horizon")
    figure.tight_layout()
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    return figure
