from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

import numpy as np
from numpy.typing import ArrayLike, NDArray


def readonly_vec2(value: ArrayLike) -> NDArray[np.float64]:
    vector = np.array(value, dtype=np.float64, copy=True)
    if vector.shape != (2,):
        raise ValueError(f"expected a two-dimensional vector, got {vector.shape}")
    if not np.all(np.isfinite(vector)):
        raise ValueError("state vectors must contain only finite values")
    vector.setflags(write=False)
    return vector


class CatMode(str, Enum):
    NORMAL = "normal"
    BURST = "burst"
    WEAK = "weak"
    COOLDOWN = "cooldown"


@dataclass(frozen=True, slots=True)
class MouseState:
    position: NDArray[np.float64]
    velocity: NDArray[np.float64]
    stamina: float = 1.0
    exhausted: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "position", readonly_vec2(self.position))
        object.__setattr__(self, "velocity", readonly_vec2(self.velocity))
        if not math.isfinite(self.stamina) or not 0 <= self.stamina <= 1:
            raise ValueError("stamina must lie in [0, 1]")
        if not isinstance(self.exhausted, (bool, np.bool_)):
            raise ValueError("exhausted must be a boolean")
        object.__setattr__(self, "exhausted", bool(self.exhausted))


@dataclass(frozen=True, slots=True)
class CatState:
    angle: float
    angular_velocity: float = 0.0
    mode: CatMode = CatMode.NORMAL
    mode_time_remaining: float = 0.0
    burst_available: bool = False

    def __post_init__(self) -> None:
        if not all(
            math.isfinite(value)
            for value in (self.angle, self.angular_velocity, self.mode_time_remaining)
        ):
            raise ValueError("cat state values must be finite")
        if self.mode_time_remaining < 0:
            raise ValueError("mode_time_remaining must be nonnegative")
        if not isinstance(self.mode, CatMode):
            raise ValueError("mode must be a CatMode")
        if not isinstance(self.burst_available, (bool, np.bool_)):
            raise ValueError("burst_available must be a boolean")
        object.__setattr__(self, "burst_available", bool(self.burst_available))


@dataclass(frozen=True, slots=True)
class GameState:
    time: float
    step_count: int
    mouse: MouseState
    cat: CatState
    terminated: bool = False

    def __post_init__(self) -> None:
        if not math.isfinite(self.time) or self.time < 0:
            raise ValueError("game time must be finite and nonnegative")
        if self.step_count < 0:
            raise ValueError("step_count must be nonnegative")
