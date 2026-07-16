from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mouse_cat.core.config import GameConfig
from mouse_cat.env.records import EpisodeTrace


def plot_episode(
    trace: EpisodeTrace,
    config: GameConfig,
    *,
    output_path: str | Path | None = None,
    show: bool = False,
) -> plt.Figure:
    states = trace.states
    times = np.array([state.time for state in states])
    mouse_xy = np.array([state.mouse.position for state in states])
    mouse_speed = np.array([np.linalg.norm(state.mouse.velocity) for state in states])
    cat_angle = np.unwrap(np.array([state.cat.angle for state in states]))
    cat_omega = np.array([state.cat.angular_velocity for state in states])
    cat_xy = config.radius * np.column_stack((np.cos(cat_angle), np.sin(cat_angle)))

    figure, (axis_path, axis_state) = plt.subplots(1, 2, figsize=(11, 5))
    pool = plt.Circle((0.0, 0.0), config.radius, fill=False, color="black", linewidth=1.5)
    axis_path.add_patch(pool)
    axis_path.plot(mouse_xy[:, 0], mouse_xy[:, 1], color="tab:blue", label="mouse")
    axis_path.plot(cat_xy[:, 0], cat_xy[:, 1], color="tab:orange", label="cat")
    axis_path.scatter(*mouse_xy[0], color="tab:blue", marker="o")
    axis_path.scatter(*cat_xy[0], color="tab:orange", marker="o")
    axis_path.scatter(*mouse_xy[-1], color="tab:blue", marker="x")
    axis_path.scatter(*cat_xy[-1], color="tab:orange", marker="x")
    margin = 1.08 * config.radius
    axis_path.set(xlim=(-margin, margin), ylim=(-margin, margin), aspect="equal")
    axis_path.set_title("Trajectories")
    axis_path.legend()
    axis_path.grid(alpha=0.25)

    axis_state.plot(times, mouse_speed, label="mouse speed")
    axis_state.plot(times, np.abs(cat_omega), label="|cat angular speed|")
    axis_state.axhline(config.mouse_max_speed, color="tab:blue", linestyle=":", alpha=0.5)
    axis_state.axhline(config.cat_max_angular_speed, color="tab:orange", linestyle=":", alpha=0.5)
    axis_state.set(xlabel="time", title="Control diagnostics")
    axis_state.grid(alpha=0.25)
    axis_state.legend()

    if trace.result is not None:
        figure.suptitle(
            f"winner={trace.result.winner}, reason={trace.result.reason.value}, "
            f"t={trace.result.terminal_time:.3f}"
        )
    figure.tight_layout()
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    return figure

