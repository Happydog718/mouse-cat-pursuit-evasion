from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mouse_cat.core.config import GameConfig


@dataclass(frozen=True, slots=True)
class MouseResourceStep:
    velocity: np.ndarray
    active_acceleration: np.ndarray
    passive_acceleration: np.ndarray
    stamina: np.ndarray
    exhausted: np.ndarray
    velocity_clipped: np.ndarray
    speed_cost: np.ndarray
    acceleration_cost: np.ndarray
    turning_cost: np.ndarray
    recovery: np.ndarray


def _clip_vector_norm(values: np.ndarray, maximum: float) -> tuple[np.ndarray, np.ndarray]:
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    clipped = norms[..., 0] > maximum
    scales = np.minimum(1.0, maximum / np.maximum(norms, 1e-15))
    return values * scales, clipped


def advance_mouse_resources(
    velocity: np.ndarray,
    commanded_acceleration: np.ndarray,
    stamina: np.ndarray | float,
    exhausted: np.ndarray | bool,
    config: GameConfig,
    dt: np.ndarray | float,
) -> MouseResourceStep:
    """Advance velocity and stamina for one step, for one mouse or a batch."""

    velocity = np.asarray(velocity, dtype=np.float64)
    command = np.asarray(commanded_acceleration, dtype=np.float64)
    energy = np.asarray(stamina, dtype=np.float64)
    exhausted_before = np.asarray(exhausted, dtype=bool)
    step_dt = np.asarray(dt, dtype=np.float64)
    if velocity.shape != command.shape or velocity.shape[-1:] != (2,):
        raise ValueError("velocity and acceleration must have matching (..., 2) shapes")
    if energy.shape != velocity.shape[:-1] or exhausted_before.shape != energy.shape:
        raise ValueError("stamina and exhausted must match the leading motion shape")
    if step_dt.ndim > 0 and step_dt.shape != energy.shape:
        raise ValueError("dt must be scalar or match the leading motion shape")
    motion_dt = step_dt if step_dt.ndim == 0 else step_dt[..., None]

    stamina_config = config.mouse_stamina
    if not stamina_config.enabled:
        proposed = velocity + command * motion_dt
        next_velocity, velocity_clipped = _clip_vector_norm(
            proposed, config.mouse_max_speed
        )
        return MouseResourceStep(
            velocity=next_velocity,
            active_acceleration=command,
            passive_acceleration=np.zeros_like(command),
            stamina=energy.copy(),
            exhausted=exhausted_before.copy(),
            velocity_clipped=velocity_clipped,
            speed_cost=np.zeros_like(energy),
            acceleration_cost=np.zeros_like(energy),
            turning_cost=np.zeros_like(energy),
            recovery=np.zeros_like(energy),
        )

    active = np.where(exhausted_before[..., None], 0.0, command)
    drag_factor = np.exp(-stamina_config.exhausted_drag_rate * step_dt)
    if drag_factor.ndim > 0:
        drag_factor = drag_factor[..., None]
    dragged_velocity = velocity * drag_factor
    passive = np.divide(
        dragged_velocity - velocity,
        motion_dt,
        out=np.zeros_like(velocity),
        where=np.asarray(motion_dt) != 0.0,
    )
    passive = np.where(exhausted_before[..., None], passive, 0.0)
    proposed = np.where(
        exhausted_before[..., None],
        dragged_velocity,
        velocity + active * motion_dt,
    )
    next_velocity, velocity_clipped = _clip_vector_norm(
        proposed, config.mouse_max_speed
    )

    speed_ratio = np.clip(
        np.linalg.norm(next_velocity, axis=-1) / config.mouse_max_speed, 0.0, 1.0
    )
    effort = np.clip(
        np.linalg.norm(active, axis=-1) / config.mouse_max_acceleration, 0.0, 1.0
    )
    speed = np.linalg.norm(velocity, axis=-1)
    direction = np.divide(
        velocity,
        speed[..., None],
        out=np.zeros_like(velocity),
        where=speed[..., None] > 1e-12,
    )
    longitudinal = np.sum(active * direction, axis=-1)[..., None] * direction
    lateral = np.where(
        speed[..., None] > 1e-12,
        active - longitudinal,
        0.0,
    )
    lateral_effort = np.clip(
        np.linalg.norm(lateral, axis=-1) / config.mouse_max_acceleration,
        0.0,
        1.0,
    )

    speed_cost = (
        stamina_config.speed_cost_rate
        * speed_ratio**stamina_config.speed_cost_exponent
        * step_dt
    )
    acceleration_cost = (
        stamina_config.acceleration_cost_rate * effort**2 * step_dt
    )
    turning_cost = (
        stamina_config.turning_cost_rate * lateral_effort**2 * step_dt
    )
    recovery = (
        stamina_config.recovery_rate
        * (1.0 - energy)
        * (1.0 - speed_ratio) ** 2
        * (1.0 - effort) ** 2
        * step_dt
    )
    next_energy = np.clip(
        energy + recovery - speed_cost - acceleration_cost - turning_cost,
        0.0,
        1.0,
    )
    next_exhausted = exhausted_before.copy()
    next_exhausted = np.where(
        ~exhausted_before & (next_energy <= 1e-12), True, next_exhausted
    )
    next_exhausted = np.where(
        exhausted_before & (next_energy >= stamina_config.restart_threshold),
        False,
        next_exhausted,
    )
    return MouseResourceStep(
        velocity=next_velocity,
        active_acceleration=active,
        passive_acceleration=passive,
        stamina=next_energy,
        exhausted=next_exhausted,
        velocity_clipped=velocity_clipped,
        speed_cost=speed_cost,
        acceleration_cost=acceleration_cost,
        turning_cost=turning_cost,
        recovery=recovery,
    )
