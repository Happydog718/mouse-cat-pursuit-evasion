from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import torch


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mouse_cat.experiments.seed_summary import (
    AggregateEvaluationRow,
    SeedEvaluationRow,
    summarize_seed_evaluations,
)
from mouse_cat.experiments.sweep import write_dataclass_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate self-play evaluations across seeds")
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs" / "self_play_seed_validation"
    )
    return parser.parse_args()


def read_run(path: Path) -> list[SeedEvaluationRow]:
    checkpoint = torch.load(
        path / "checkpoints" / "final.pt", map_location="cpu", weights_only=False
    )
    seed = int(checkpoint["self_play_config"]["seed"])
    with (path / "evaluation.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return [
        SeedEvaluationRow(
            seed=seed,
            horizon=float(row["horizon"]),
            mouse_policy=row["mouse_policy"],
            cat_policy=row["cat_policy"],
            episodes=int(row["episodes"]),
            escape_rate=float(row["escape_rate"]),
            capture_rate=float(row["capture_rate"]),
            block_rate=float(row["block_rate"]),
            mean_terminal_stamina=float(
                row.get("mean_terminal_stamina", "nan")
            ),
            mean_minimum_stamina=float(
                row.get("mean_minimum_stamina", "nan")
            ),
            mean_exhausted_fraction=float(
                row.get("mean_exhausted_fraction", "nan")
            ),
            mean_exhaustion_count=float(
                row.get("mean_exhaustion_count", "nan")
            ),
            burst_use_rate=float(row.get("burst_use_rate", "nan")),
            mean_burst_activation_time=float(
                row.get("mean_burst_activation_time", "nan")
            ),
            mean_cat_burst_fraction=float(
                row.get("mean_cat_burst_fraction", "nan")
            ),
            mean_cat_weak_fraction=float(
                row.get("mean_cat_weak_fraction", "nan")
            ),
        )
        for row in rows
    ]


def plot_summary(rows: list[AggregateEvaluationRow], output: Path) -> None:
    matchups = list(dict.fromkeys((row.mouse_policy, row.cat_policy) for row in rows))
    figure, axes = plt.subplots(
        1, len(matchups), figsize=(4 * len(matchups), 4.2), sharex=True, sharey=True,
        squeeze=False,
    )
    fields = (
        ("mean_escape_rate", "std_escape_rate", "escape"),
        ("mean_capture_rate", "std_capture_rate", "capture"),
        ("mean_block_rate", "std_block_rate", "blocked"),
    )
    for axis, matchup in zip(axes[0], matchups):
        selected = sorted(
            (row for row in rows if (row.mouse_policy, row.cat_policy) == matchup),
            key=lambda row: row.horizon,
        )
        horizons = [row.horizon for row in selected]
        for mean_field, std_field, label in fields:
            axis.errorbar(
                horizons,
                [getattr(row, mean_field) for row in selected],
                yerr=[getattr(row, std_field) for row in selected],
                marker="o",
                capsize=3,
                label=label,
            )
        axis.set(title=f"{matchup[0]} vs {matchup[1]}", xlabel="evaluation horizon")
        axis.grid(alpha=0.3)
    axes[0, 0].set(ylabel="mean episode fraction", ylim=(-0.05, 1.05))
    axes[0, 0].legend(loc="best")
    figure.suptitle("Self-play seed validation (error bars: sample standard deviation)")
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(figure)


def plot_stamina_summary(rows: list[AggregateEvaluationRow], output: Path) -> None:
    matchups = list(dict.fromkeys((row.mouse_policy, row.cat_policy) for row in rows))
    figure, axes = plt.subplots(
        1, len(matchups), figsize=(4 * len(matchups), 4.2), sharex=True,
        sharey=True, squeeze=False,
    )
    fields = (
        ("mean_terminal_stamina", "std_terminal_stamina", "terminal stamina"),
        ("mean_minimum_stamina", "std_minimum_stamina", "minimum stamina"),
        ("mean_exhausted_fraction", "std_exhausted_fraction", "exhausted fraction"),
    )
    for axis, matchup in zip(axes[0], matchups):
        selected = sorted(
            (row for row in rows if (row.mouse_policy, row.cat_policy) == matchup),
            key=lambda row: row.horizon,
        )
        horizons = [row.horizon for row in selected]
        for mean_field, std_field, label in fields:
            axis.errorbar(
                horizons,
                [getattr(row, mean_field) for row in selected],
                yerr=[getattr(row, std_field) for row in selected],
                marker="o",
                capsize=3,
                label=label,
            )
        axis.set(title=f"{matchup[0]} vs {matchup[1]}", xlabel="evaluation horizon")
        axis.grid(alpha=0.3)
    axes[0, 0].set(ylabel="cross-seed mean", ylim=(-0.05, 1.05))
    axes[0, 0].legend(loc="best")
    figure.suptitle("Resource seed validation (error bars: sample standard deviation)")
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    individual = [row for run in args.runs for row in read_run(run)]
    aggregate = summarize_seed_evaluations(individual)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_dataclass_csv(individual, args.output_dir / "individual_evaluation.csv")
    write_dataclass_csv(aggregate, args.output_dir / "aggregate_evaluation.csv")
    plot_summary(aggregate, args.output_dir / "aggregate_evaluation.png")
    plot_stamina_summary(aggregate, args.output_dir / "aggregate_stamina.png")
    for row in aggregate:
        print(
            f"T={row.horizon:>5g} {row.mouse_policy:>10s} vs {row.cat_policy:<10s} "
            f"escape={row.mean_escape_rate:.3f}+/-{row.std_escape_rate:.3f} "
            f"capture={row.mean_capture_rate:.3f}+/-{row.std_capture_rate:.3f} "
            f"block={row.mean_block_rate:.3f}+/-{row.std_block_rate:.3f} "
            f"stamina={row.mean_terminal_stamina:.3f}"
            f"+/-{row.std_terminal_stamina:.3f} "
            f"exhaust={row.mean_exhausted_fraction:.3f}"
            f"+/-{row.std_exhausted_fraction:.3f} "
            f"burst={row.mean_burst_use_rate:.3f}"
            f"+/-{row.std_burst_use_rate:.3f}"
        )


if __name__ == "__main__":
    main()
