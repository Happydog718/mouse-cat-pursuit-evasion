from __future__ import annotations

from dataclasses import dataclass

from numpy.typing import NDArray
import numpy as np

from mouse_cat.core.state import CatMode, CatState, MouseState, readonly_vec2


@dataclass(frozen=True, slots=True)
class ObservedMouseKinematics:
    """Opponent-visible mouse state; internal stamina is deliberately absent."""

    position: NDArray[np.float64]
    velocity: NDArray[np.float64]

    def __post_init__(self) -> None:
        object.__setattr__(self, "position", readonly_vec2(self.position))
        object.__setattr__(self, "velocity", readonly_vec2(self.velocity))


@dataclass(frozen=True, slots=True)
class ObservedCatKinematics:
    """Opponent-visible cat motion and mode, excluding internal resource timers."""

    angle: float
    angular_velocity: float
    mode: CatMode


@dataclass(frozen=True, slots=True)
class MouseObservation:
    time: float
    self_state: MouseState
    observed_cat: ObservedCatKinematics


@dataclass(frozen=True, slots=True)
class CatObservation:
    time: float
    self_state: CatState
    observed_mouse: ObservedMouseKinematics


@dataclass(frozen=True, slots=True)
class ObservationPair:
    mouse: MouseObservation
    cat: CatObservation


def full_observations(time: float, mouse: MouseState, cat: CatState) -> ObservationPair:
    # Reconstructing states creates independent, read-only NumPy buffers. This
    # prevents a policy from mutating simulator state through its observation.
    mouse_self = MouseState(
        mouse.position, mouse.velocity, mouse.stamina, mouse.exhausted
    )
    mouse_seen = ObservedMouseKinematics(mouse.position, mouse.velocity)
    cat_self = CatState(
        cat.angle,
        cat.angular_velocity,
        cat.mode,
        cat.mode_time_remaining,
        cat.burst_available,
    )
    cat_seen = ObservedCatKinematics(cat.angle, cat.angular_velocity, cat.mode)
    return ObservationPair(
        mouse=MouseObservation(time, mouse_self, cat_seen),
        cat=CatObservation(time, cat_self, mouse_seen),
    )
