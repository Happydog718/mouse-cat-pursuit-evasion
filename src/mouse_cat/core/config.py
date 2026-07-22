from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any, Mapping

import yaml


@dataclass(frozen=True, slots=True)
class MouseStaminaConfig:
    """Optional energy reserve without continuously scaling actuator limits."""

    enabled: bool = False
    initial_stamina: float = 1.0
    restart_threshold: float = 0.15
    recovery_rate: float = 0.12
    speed_cost_rate: float = 0.06
    speed_cost_exponent: float = 3.0
    acceleration_cost_rate: float = 0.02
    turning_cost_rate: float = 0.04
    exhausted_drag_rate: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("mouse_stamina.enabled must be a boolean")
        bounded = {
            "initial_stamina": self.initial_stamina,
            "restart_threshold": self.restart_threshold,
        }
        for name, value in bounded.items():
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"mouse_stamina.{name} must lie in [0, 1]")
        positive = {"speed_cost_exponent": self.speed_cost_exponent}
        for name, value in positive.items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"mouse_stamina.{name} must be positive")
        nonnegative = {
            "recovery_rate": self.recovery_rate,
            "speed_cost_rate": self.speed_cost_rate,
            "acceleration_cost_rate": self.acceleration_cost_rate,
            "turning_cost_rate": self.turning_cost_rate,
            "exhausted_drag_rate": self.exhausted_drag_rate,
        }
        for name, value in nonnegative.items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"mouse_stamina.{name} must be nonnegative")


@dataclass(frozen=True, slots=True)
class CatBurstConfig:
    """Optional one-use burst followed by mandatory weakness and cooldown."""

    enabled: bool = False
    burst_speed_multiplier: float = 1.6
    burst_duration: float = 0.8
    weak_speed_multiplier: float = 0.55
    weak_duration: float = 1.6
    cooldown_duration: float = 3.0

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("cat_burst.enabled must be a boolean")
        if not math.isfinite(self.burst_speed_multiplier) or self.burst_speed_multiplier <= 1:
            raise ValueError("cat_burst.burst_speed_multiplier must exceed 1")
        if not math.isfinite(self.weak_speed_multiplier) or not 0 < self.weak_speed_multiplier < 1:
            raise ValueError("cat_burst.weak_speed_multiplier must lie in (0, 1)")
        for name, value in {
            "burst_duration": self.burst_duration,
            "weak_duration": self.weak_duration,
            "cooldown_duration": self.cooldown_duration,
        }.items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"cat_burst.{name} must be positive")


@dataclass(frozen=True, slots=True)
class GameConfig:
    """All parameters required by the deterministic game environment."""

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
    mouse_stamina: MouseStaminaConfig = MouseStaminaConfig()
    cat_burst: CatBurstConfig = CatBurstConfig()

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
        if "mouse_stamina" in data:
            stamina = data["mouse_stamina"]
            if isinstance(stamina, Mapping):
                data["mouse_stamina"] = MouseStaminaConfig(**dict(stamina))
            elif not isinstance(stamina, MouseStaminaConfig):
                raise ValueError("mouse_stamina must be a mapping")
        if "cat_burst" in data:
            burst = data["cat_burst"]
            if isinstance(burst, Mapping):
                data["cat_burst"] = CatBurstConfig(**dict(burst))
            elif not isinstance(burst, CatBurstConfig):
                raise ValueError("cat_burst must be a mapping")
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
