from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mouse_cat.core.config import GameConfig
from mouse_cat.experiments.convergence import run_convergence
from mouse_cat.experiments.sweep import (
    SweepConfig,
    run_sweep,
    summarize_sweep,
    write_dataclass_csv,
)
from mouse_cat.render.sweep import plot_convergence, plot_win_rate_heatmap


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run repeated parameter experiments")
    parser.add_argument("--base-config", type=Path, default=ROOT / "configs" / "base.yaml")
    parser.add_argument("--sweep-config", type=Path, default=ROOT / "configs" / "sweep.yaml")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "sweep")
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base = GameConfig.from_yaml(args.base_config)
    sweep = SweepConfig.from_yaml(args.sweep_config)
    output_dir = args.output_dir
    started = time.perf_counter()

    print(f"running {sweep.trial_count} sweep episodes...")
    rows = run_sweep(base, sweep)
    summaries = summarize_sweep(rows)
    convergence = run_convergence(base, sweep)

    write_dataclass_csv(rows, output_dir / "trials.csv")
    write_dataclass_csv(summaries, output_dir / "summary.csv")
    write_dataclass_csv(convergence, output_dir / "convergence.csv")
    plot_win_rate_heatmap(
        summaries, output_path=output_dir / "mouse_win_rate.png", show=args.show
    )
    plot_convergence(
        convergence, output_path=output_dir / "convergence.png", show=args.show
    )

    mouse_wins = sum(row.winner == "mouse" for row in rows)
    elapsed = time.perf_counter() - started
    consistent_winner = len({row.winner for row in convergence}) == 1
    print(f"completed: {len(rows)} episodes in {elapsed:.2f}s")
    print(f"mouse wins: {mouse_wins} ({mouse_wins / len(rows):.3f})")
    print(f"cat wins: {len(rows) - mouse_wins}")
    print(f"convergence winner consistent: {consistent_winner}")
    print(f"results: {output_dir.resolve()}")


if __name__ == "__main__":
    main()

