from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mouse_cat.core.action import MouseAction
from mouse_cat.core.config import GameConfig
from mouse_cat.core.state import MouseState
from mouse_cat.dynamics.integrator import integrate_mouse


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a deterministic stamina smoke test")
    parser.add_argument("--config", default="configs/stamina.yaml")
    parser.add_argument("--max-time", type=float, default=120.0)
    args = parser.parse_args()
    config = GameConfig.from_yaml(args.config)
    if not config.mouse_stamina.enabled:
        raise SystemExit("the selected configuration has mouse stamina disabled")

    state = MouseState(
        config.initial_mouse_position,
        config.initial_mouse_velocity,
        config.mouse_stamina.initial_stamina,
        config.mouse_stamina.initial_stamina <= 0.0,
    )
    time = 0.0
    thrust = MouseAction((config.mouse_max_acceleration, 0.0))
    rest = MouseAction((0.0, 0.0))
    while time < args.max_time and not state.exhausted:
        state = integrate_mouse(state, thrust, config, config.dt).state
        time += config.dt
    if not state.exhausted:
        raise SystemExit(f"no exhaustion within {args.max_time:g} time units")
    exhaustion_time = time
    exhaustion_speed = float((state.velocity @ state.velocity) ** 0.5)

    while time < args.max_time and state.exhausted:
        state = integrate_mouse(state, rest, config, config.dt).state
        time += config.dt
    if state.exhausted:
        raise SystemExit(f"no restart within {args.max_time:g} time units")
    restart_speed = float((state.velocity @ state.velocity) ** 0.5)
    print(
        f"exhausted_at={exhaustion_time:.2f} "
        f"speed_at_exhaustion={exhaustion_speed:.4f}"
    )
    print(
        f"restarted_at={time:.2f} recovery_duration={time - exhaustion_time:.2f} "
        f"stamina={state.stamina:.4f} speed={restart_speed:.4f}"
    )


if __name__ == "__main__":
    main()
