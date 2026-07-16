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
from mouse_cat.policies.cat import AngleFollowCatPolicy, InterceptCatPolicy
from mouse_cat.policies.mouse import OrbitDashMousePolicy, RadialMousePolicy
from mouse_cat.render.plot import plot_episode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one mouse-and-cat episode")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "base.yaml")
    parser.add_argument("--mouse", choices=("radial", "orbit-dash"), default="orbit-dash")
    parser.add_argument("--cat", choices=("angle-follow", "intercept"), default="intercept")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "match.png")
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = GameConfig.from_yaml(args.config)
    env = MouseCatEnv(config)
    mouse_policy = (
        RadialMousePolicy(config) if args.mouse == "radial" else OrbitDashMousePolicy(config)
    )
    cat_policy = (
        AngleFollowCatPolicy(config) if args.cat == "angle-follow" else InterceptCatPolicy(config)
    )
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

