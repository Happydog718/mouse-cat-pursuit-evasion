from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mouse_cat.experiments.sweep import write_dataclass_csv
from mouse_cat.learning.evaluation import evaluate_checkpoint
from mouse_cat.render.learning import plot_horizon_evaluation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a self-play checkpoint")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "outputs" / "self_play" / "checkpoints" / "final.pt",
    )
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument(
        "--horizons", type=float, nargs="+", default=None,
        help="hidden evaluation horizons; checkpoint defaults are used when omitted",
    )
    parser.add_argument("--seed", type=int, default=20260716)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "self_play" / "evaluation.csv",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows, _ = evaluate_checkpoint(
        args.checkpoint,
        episodes=args.episodes,
        seed=args.seed,
        device=args.device,
        horizons=None if args.horizons is None else tuple(args.horizons),
    )
    write_dataclass_csv(rows, args.output)
    plot_horizon_evaluation(rows, output_path=args.output.with_suffix(".png"))
    for row in rows:
        print(
            f"T={row.horizon:>5g} {row.mouse_policy:>10s} vs {row.cat_policy:<10s} "
            f"escape={row.escape_rate:.3f} capture={row.capture_rate:.3f} "
            f"block={row.block_rate:.3f} "
            f"stamina=[{row.mean_terminal_stamina:.3f},"
            f"{row.mean_minimum_stamina:.3f}] "
            f"exhaust={row.mean_exhausted_fraction:.3f} "
            f"burst=[{row.burst_use_rate:.3f},"
            f"{row.mean_burst_activation_time:.3f}]"
        )
    print(f"results: {args.output.resolve()}")


if __name__ == "__main__":
    main()
