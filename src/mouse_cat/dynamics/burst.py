from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from mouse_cat.core.config import GameConfig
from mouse_cat.core.geometry import TAU
from mouse_cat.core.state import CatMode


MODE_TO_CODE = {
    CatMode.NORMAL: 0,
    CatMode.BURST: 1,
    CatMode.WEAK: 2,
    CatMode.COOLDOWN: 3,
}
CODE_TO_MODE = (
    CatMode.NORMAL,
    CatMode.BURST,
    CatMode.WEAK,
    CatMode.COOLDOWN,
)


@dataclass(frozen=True, slots=True)
class CatResourceStep:
    angle: np.ndarray
    angular_velocity: np.ndarray
    mode: np.ndarray
    mode_time_remaining: np.ndarray
    burst_available: np.ndarray
    angular_velocity_clipped: np.ndarray
    burst_activated: np.ndarray
    invalid_burst_request: np.ndarray
    mode_durations: np.ndarray


def cat_mode_speed_multiplier(mode: np.ndarray, config: GameConfig) -> np.ndarray:
    mode = np.asarray(mode, dtype=np.int8)
    multiplier = np.ones(mode.shape, dtype=np.float64)
    multiplier[mode == MODE_TO_CODE[CatMode.BURST]] = (
        config.cat_burst.burst_speed_multiplier
    )
    multiplier[mode == MODE_TO_CODE[CatMode.WEAK]] = (
        config.cat_burst.weak_speed_multiplier
    )
    return multiplier


def maximum_cat_angular_speed(config: GameConfig) -> float:
    multiplier = (
        config.cat_burst.burst_speed_multiplier
        if config.cat_burst.enabled
        else 1.0
    )
    return config.cat_max_angular_speed * multiplier


def advance_cat_resources(
    angle: np.ndarray,
    mode: np.ndarray,
    mode_time_remaining: np.ndarray,
    burst_available: np.ndarray,
    requested_angular_velocity: np.ndarray,
    activate_burst: np.ndarray,
    config: GameConfig,
    dt: float | np.ndarray,
) -> CatResourceStep:
    """Advance the one-use burst machine exactly across within-step transitions."""

    angle = np.asarray(angle, dtype=np.float64)
    shape = angle.shape
    current_angle = angle.copy()
    current_mode = np.broadcast_to(np.asarray(mode, dtype=np.int8), shape).copy()
    timer = np.broadcast_to(
        np.asarray(mode_time_remaining, dtype=np.float64), shape
    ).copy()
    available = np.broadcast_to(
        np.asarray(burst_available, dtype=bool), shape
    ).copy()
    requested = np.broadcast_to(
        np.asarray(requested_angular_velocity, dtype=np.float64), shape
    )
    activation_request = np.broadcast_to(
        np.asarray(activate_burst, dtype=bool), shape
    )
    remaining = np.broadcast_to(np.asarray(dt, dtype=np.float64), shape).copy()
    if np.any(remaining < 0) or not np.all(np.isfinite(remaining)):
        raise ValueError("cat integration duration must be finite and nonnegative")

    enabled = config.cat_burst.enabled
    valid_activation = (
        enabled
        & activation_request
        & available
        & (current_mode == MODE_TO_CODE[CatMode.NORMAL])
    )
    invalid_request = activation_request & ~valid_activation
    if np.any(valid_activation):
        current_mode[valid_activation] = MODE_TO_CODE[CatMode.BURST]
        timer[valid_activation] = config.cat_burst.burst_duration
        available[valid_activation] = False

    durations = np.zeros((*shape, 4), dtype=np.float64)
    final_velocity = np.zeros(shape, dtype=np.float64)
    clipped_any = np.zeros(shape, dtype=bool)

    # At most BURST -> WEAK -> COOLDOWN -> NORMAL can occur in one call.
    for _ in range(4):
        active = remaining > 1e-15
        if not np.any(active):
            break
        timed = active & (current_mode != MODE_TO_CODE[CatMode.NORMAL])
        segment = remaining.copy()
        segment[timed] = np.minimum(segment[timed], timer[timed])
        maximum = config.cat_max_angular_speed * cat_mode_speed_multiplier(
            current_mode, config
        )
        velocity = np.clip(requested, -maximum, maximum)
        clipped_any |= active & (velocity != requested)
        current_angle[active] += velocity[active] * segment[active]
        final_velocity[active] = velocity[active]
        for code in range(4):
            selected = active & (current_mode == code)
            durations[..., code][selected] += segment[selected]
        remaining[active] -= segment[active]
        timer[timed] -= segment[timed]

        expired = timed & (timer <= 1e-12)
        if np.any(expired):
            burst = expired & (current_mode == MODE_TO_CODE[CatMode.BURST])
            weak = expired & (current_mode == MODE_TO_CODE[CatMode.WEAK])
            cooldown = expired & (current_mode == MODE_TO_CODE[CatMode.COOLDOWN])
            current_mode[burst] = MODE_TO_CODE[CatMode.WEAK]
            timer[burst] = config.cat_burst.weak_duration
            current_mode[weak] = MODE_TO_CODE[CatMode.COOLDOWN]
            timer[weak] = config.cat_burst.cooldown_duration
            current_mode[cooldown] = MODE_TO_CODE[CatMode.NORMAL]
            timer[cooldown] = 0.0

    if np.any(remaining > 1e-12):
        raise RuntimeError("cat mode integrator did not consume the requested duration")
    # Mode transitions are right-continuous: if a timer expires exactly at the
    # endpoint, expose the velocity allowed by the newly entered mode.
    final_maximum = config.cat_max_angular_speed * cat_mode_speed_multiplier(
        current_mode, config
    )
    final_velocity = np.clip(requested, -final_maximum, final_maximum)
    clipped_any |= final_velocity != requested
    current_angle = (current_angle + math.pi) % TAU - math.pi
    return CatResourceStep(
        angle=current_angle,
        angular_velocity=final_velocity,
        mode=current_mode,
        mode_time_remaining=np.maximum(timer, 0.0),
        burst_available=available,
        angular_velocity_clipped=clipped_any,
        burst_activated=valid_activation,
        invalid_burst_request=invalid_request,
        mode_durations=durations,
    )
