from __future__ import annotations

import argparse
from dataclasses import replace
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mouse_cat.env.simulator import MouseCatEnv
from mouse_cat.experiments.match import run_episode
from mouse_cat.learning.checkpoint import load_checkpoint_models
from mouse_cat.learning.policies import LearnedCatPolicy, LearnedMousePolicy
from mouse_cat.render.plot import plot_episode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render one learned-vs-learned episode")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "outputs" / "self_play" / "checkpoints" / "final.pt",
    )
    parser.add_argument("--mouse-radius", type=float, default=0.25)
    parser.add_argument("--mouse-angle", type=float, default=0.0)
    parser.add_argument("--cat-angle", type=float, default=math.pi / 2.0)
    parser.add_argument("--horizon", type=float, default=96.0)
    parser.add_argument("--seed", type=int, default=20260716)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "self_play" / "learned_match.png",
    )
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    game, training, mouse_model, cat_model, iteration = load_checkpoint_models(
        args.checkpoint, device="cpu"
    )
    radius = args.mouse_radius * game.radius
    game = replace(
        game,
        max_time=args.horizon,
        initial_mouse_position=(
            radius * math.cos(args.mouse_angle),
            radius * math.sin(args.mouse_angle),
        ),
        initial_mouse_velocity=(0.0, 0.0),
        initial_cat_angle=args.cat_angle,
    )
    mouse = LearnedMousePolicy(
        mouse_model, game, action_repeat=training.action_repeat
    )
    cat = LearnedCatPolicy(cat_model, game, action_repeat=training.action_repeat)
    trace = run_episode(MouseCatEnv(game), mouse, cat, seed=args.seed)
    plot_episode(trace, game, output_path=args.output, show=args.show)
    result = trace.result
    if result is None:
        raise RuntimeError("episode ended without a result")
    print(f"checkpoint iteration: {iteration}")
    print(f"winner: {result.winner}")
    print(f"reason: {result.reason.value}")
    print(f"terminal time: {result.terminal_time:.4f}")
    print(f"plot: {args.output.resolve()}")


if __name__ == "__main__":
    main()
