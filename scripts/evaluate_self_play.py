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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a self-play checkpoint")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "outputs" / "self_play" / "checkpoints" / "final.pt",
    )
    parser.add_argument("--episodes", type=int, default=100)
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
    )
    write_dataclass_csv(rows, args.output)
    for row in rows:
        print(
            f"{row.mouse_policy:>10s} vs {row.cat_policy:<10s} "
            f"mouse_win={row.mouse_win_rate:.3f} capture={row.capture_rate:.3f} "
            f"timeout={row.timeout_rate:.3f} mean_t={row.mean_terminal_time:.3f}"
        )
    print(f"results: {args.output.resolve()}")


if __name__ == "__main__":
    main()

