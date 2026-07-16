from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mouse_cat.core.config import GameConfig
from mouse_cat.env.simulator import MouseCatEnv
from mouse_cat.experiments.match import run_episode
from mouse_cat.experiments.policy_factory import (
    CAT_POLICY_NAMES,
    MOUSE_POLICY_NAMES,
    make_cat_policy,
    make_mouse_policy,
)
from mouse_cat.render.plot import plot_episode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one mouse-and-cat episode")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "base.yaml")
    parser.add_argument("--mouse", choices=MOUSE_POLICY_NAMES, default="orbit-dash")
    parser.add_argument("--cat", choices=CAT_POLICY_NAMES, default="intercept")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "match.png")
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = GameConfig.from_yaml(args.config)
    env = MouseCatEnv(config)
    mouse_policy = make_mouse_policy(args.mouse, config)
    cat_policy = make_cat_policy(args.cat, config)
    trace = run_episode(env, mouse_policy, cat_policy, seed=args.seed)
    plot_episode(trace, config, output_path=args.output, show=args.show)
    result = trace.result
    if result is None:
        raise RuntimeError("episode ended without a result")
    separation = (
        "n/a" if result.angular_separation is None else f"{result.angular_separation:.4f} rad"
    )
    print(f"winner: {result.winner}")
    print(f"reason: {result.reason.value}")
    print(f"terminal time: {result.terminal_time:.4f}")
    print(f"terminal angular separation: {separation}")
    print(f"plot: {args.output.resolve()}")


if __name__ == "__main__":
    main()
