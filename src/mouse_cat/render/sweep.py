from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mouse_cat.experiments.convergence import ConvergenceRow
from mouse_cat.experiments.sweep import SweepSummaryRow


def plot_win_rate_heatmap(
    summaries: list[SweepSummaryRow],
    *,
    output_path: str | Path | None = None,
    show: bool = False,
) -> plt.Figure:
    if not summaries:
        raise ValueError("summaries cannot be empty")
    ratios = sorted({row.speed_ratio for row in summaries})
    radii = sorted({row.initial_radius for row in summaries})
    ratio_index = {value: index for index, value in enumerate(ratios)}
    radius_index = {value: index for index, value in enumerate(radii)}
    matrix = np.full((len(radii), len(ratios)), np.nan)
    trial_counts = np.zeros_like(matrix, dtype=int)

    for row in summaries:
        y = radius_index[row.initial_radius]
        x = ratio_index[row.speed_ratio]
        matrix[y, x] = row.mouse_win_rate
        trial_counts[y, x] = row.trials

    figure, axis = plt.subplots(figsize=(8.2, 5.3))
    image = axis.imshow(
        matrix,
        origin="lower",
        aspect="auto",
        vmin=0.0,
        vmax=1.0,
        cmap="RdYlBu",
    )
    axis.set_xticks(range(len(ratios)), [f"{value:g}" for value in ratios])
    axis.set_yticks(range(len(radii)), [f"{value:g}" for value in radii])
    axis.set_xlabel("cat/mouse linear speed ratio")
    axis.set_ylabel("nominal initial mouse radius")
    axis.set_title(
        f"Mouse win rate: {summaries[0].mouse_policy} vs {summaries[0].cat_policy}"
    )
    for y in range(len(radii)):
        for x in range(len(ratios)):
            if np.isfinite(matrix[y, x]):
                color = "white" if matrix[y, x] < 0.25 or matrix[y, x] > 0.75 else "black"
                axis.text(
                    x,
                    y,
                    f"{matrix[y, x]:.2f}\nn={trial_counts[y, x]}",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=8,
                )
    figure.colorbar(image, ax=axis, label="mouse win rate")
    figure.tight_layout()
    _finish_figure(figure, output_path, show)
    return figure


def plot_convergence(
    rows: list[ConvergenceRow],
    *,
    output_path: str | Path | None = None,
    show: bool = False,
) -> plt.Figure:
    if not rows:
        raise ValueError("convergence rows cannot be empty")
    ordered = sorted(rows, key=lambda row: row.dt)
    dt = np.array([row.dt for row in ordered])
    terminal_time = np.array([row.terminal_time for row in ordered])
    time_error = np.maximum(
        np.array([row.terminal_time_error_vs_finest for row in ordered]), 1e-14
    )
    separation = np.array(
        [
            np.nan
            if row.terminal_angular_separation is None
            else row.terminal_angular_separation
            for row in ordered
        ]
    )

    figure, (axis_value, axis_error) = plt.subplots(1, 2, figsize=(10.5, 4.4))
    axis_value.plot(dt, terminal_time, marker="o", label="terminal time")
    axis_value.plot(dt, separation, marker="s", label="terminal separation")
    axis_value.set_xscale("log")
    axis_value.invert_xaxis()
    axis_value.set(xlabel="dt", title="Outcome values by time step")
    axis_value.grid(alpha=0.3)
    axis_value.legend()

    axis_error.loglog(dt, time_error, marker="o", label="time error vs finest")
    separation_errors = np.array(
        [
            np.nan
            if row.terminal_separation_error_vs_finest is None
            else max(row.terminal_separation_error_vs_finest, 1e-14)
            for row in ordered
        ]
    )
    axis_error.loglog(dt, separation_errors, marker="s", label="separation error vs finest")
    axis_error.invert_xaxis()
    axis_error.set(xlabel="dt", title="Absolute error")
    axis_error.grid(alpha=0.3)
    axis_error.legend()

    winner_text = ", ".join(f"dt={row.dt:g}:{row.winner}" for row in ordered)
    figure.suptitle(winner_text, fontsize=10)
    figure.tight_layout()
    _finish_figure(figure, output_path, show)
    return figure


def _finish_figure(
    figure: plt.Figure,
    output_path: str | Path | None,
    show: bool,
) -> None:
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()

