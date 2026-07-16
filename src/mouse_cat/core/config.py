from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any, Mapping

import yaml


@dataclass(frozen=True, slots=True)
class GameConfig:
    """All parameters required by the deterministic M1 environment."""

    radius: float = 1.0
    dt: float = 0.01
    max_time: float = 12.0
    capture_angle: float = 0.08
    mouse_max_speed: float = 0.24
    mouse_max_acceleration: float = 1.2
    cat_max_angular_speed: float = 0.85
    initial_mouse_position: tuple[float, float] = (0.0, 0.0)
    initial_mouse_velocity: tuple[float, float] = (0.0, 0.0)
    initial_cat_angle: float = 0.0

    def __post_init__(self) -> None:
        positive = {
            "radius": self.radius,
            "dt": self.dt,
            "max_time": self.max_time,
            "mouse_max_speed": self.mouse_max_speed,
            "mouse_max_acceleration": self.mouse_max_acceleration,
            "cat_max_angular_speed": self.cat_max_angular_speed,
        }
        for name, value in positive.items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")
        if not math.isfinite(self.capture_angle) or not 0 <= self.capture_angle <= math.pi:
            raise ValueError("capture_angle must lie in [0, pi]")
        if len(self.initial_mouse_position) != 2:
            raise ValueError("initial_mouse_position must contain two values")
        if len(self.initial_mouse_velocity) != 2:
            raise ValueError("initial_mouse_velocity must contain two values")
        px, py = self.initial_mouse_position
        if not all(math.isfinite(value) for value in (px, py)):
            raise ValueError("initial mouse position must be finite")
        if px * px + py * py >= self.radius * self.radius:
            raise ValueError("the mouse must start strictly inside the pool")
        vx, vy = self.initial_mouse_velocity
        if not all(math.isfinite(value) for value in (vx, vy)):
            raise ValueError("initial mouse velocity must be finite")
        if not math.isfinite(self.initial_cat_angle):
            raise ValueError("initial_cat_angle must be finite")
        if vx * vx + vy * vy > self.mouse_max_speed**2 + 1e-12:
            raise ValueError("initial mouse speed exceeds mouse_max_speed")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "GameConfig":
        data = dict(values)
        for key in ("initial_mouse_position", "initial_mouse_velocity"):
            if key in data:
                data[key] = tuple(float(value) for value in data[key])
        return cls(**data)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "GameConfig":
        with Path(path).open("r", encoding="utf-8") as stream:
            values = yaml.safe_load(stream) or {}
        if not isinstance(values, Mapping):
            raise ValueError("configuration root must be a mapping")
        return cls.from_mapping(values)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
