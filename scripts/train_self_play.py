from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mouse_cat.core.config import GameConfig
from mouse_cat.learning.config import SelfPlayConfig
from mouse_cat.learning.evaluation import evaluate_checkpoint
from mouse_cat.learning.trainer import SelfPlayTrainer
from mouse_cat.experiments.sweep import write_dataclass_csv
from mouse_cat.render.learning import plot_horizon_evaluation, plot_training_history


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train mouse and cat with PPO self-play")
    parser.add_argument("--base-config", type=Path, default=ROOT / "configs" / "base.yaml")
    parser.add_argument("--training-config", type=Path, default=ROOT / "configs" / "self_play.yaml")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "self_play")
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--evaluation-episodes", type=int, default=None)
    parser.add_argument(
        "--skip-evaluation",
        action="store_true",
        help="train and save checkpoints without running the scalar evaluation suite",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    game = GameConfig.from_yaml(args.base_config)
    training = SelfPlayConfig.from_yaml(args.training_config)
    overrides = {}
    for name in (
        "iterations",
        "num_envs",
        "device",
        "seed",
        "evaluation_episodes",
    ):
        value = getattr(args, name)
        if value is not None:
            overrides[name] = value
    if overrides:
        training = replace(training, **overrides)
    trainer = SelfPlayTrainer(game, training, args.output_dir)
    print(
        f"device={trainer.device} envs={training.num_envs} "
        f"iterations={training.iterations} rollout={training.rollout_steps}",
        flush=True,
    )
    rows = trainer.train()
    plot_training_history(rows, output_path=args.output_dir / "training.png")
    checkpoint = args.output_dir / "checkpoints" / "final.pt"
    if args.skip_evaluation:
        print(f"checkpoint: {checkpoint.resolve()}")
        return
    evaluation, _ = evaluate_checkpoint(
        checkpoint,
        episodes=training.evaluation_episodes,
        seed=training.evaluation_seed,
        device="cpu",
    )
    write_dataclass_csv(evaluation, args.output_dir / "evaluation.csv")
    plot_horizon_evaluation(
        evaluation, output_path=args.output_dir / "horizon_evaluation.png"
    )
    for row in evaluation:
        print(
            f"eval T={row.horizon:g} {row.mouse_policy} vs {row.cat_policy}: "
            f"escape={row.escape_rate:.3f} capture={row.capture_rate:.3f} "
            f"block={row.block_rate:.3f} "
            f"stamina=[{row.mean_terminal_stamina:.3f},"
            f"{row.mean_minimum_stamina:.3f}] "
            f"exhaust={row.mean_exhausted_fraction:.3f}",
            f"burst=[{row.burst_use_rate:.3f},"
            f"{row.mean_burst_activation_time:.3f}]",
            flush=True,
        )
    print(f"checkpoint: {checkpoint.resolve()}")


if __name__ == "__main__":
    main()
